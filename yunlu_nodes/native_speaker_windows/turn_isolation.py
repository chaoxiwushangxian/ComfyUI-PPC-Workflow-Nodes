"""Positive-only H3 audio read isolation for the refinement model.

Preserve the installed block producer. Recompute just the target audio
attention outputs on a compact subset through the native projection and RoPE.
This does not erase information already present in input hidden states.
"""
import hashlib
import json
import re
from collections import Counter
from functools import partial


def require(ok, reason):
    if not ok:
        raise ValueError("Turn isolation: " + reason)


def check_hash(data, field):
    body = dict(data)
    expected = body.pop(field)
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    require(hashlib.sha256(raw.encode()).hexdigest() == expected, field)
    return expected


def compile_events(plan, binding):
    require(check_hash(plan, "plan_hash") == binding["plan_hash"], "wrong plan")
    check_hash(binding, "binding_hash")
    require(binding["task"] == "ref2va" and plan["fps"] == 24, "Ref2VA 24 fps only")
    require(plan["query_route"] == binding["query_route"] == "joint_av_exp", "need joint AV")
    require("<d>" not in plan["global_prompt"], "global dialogue cannot be isolated")
    require(len(plan["events"]) == len(binding["events"]) > 1, "event count")
    layout = binding["layout_contract"]
    refs = [b-a for a,b,k in layout["segments"] if k == "ref_audio"]
    require(len(refs) in (1, 2, 3), "one to three standalone voices required")
    if len(refs) == 3:
        declared = re.findall(r"\b(S[0-9]+) speaks only in the timbre of <Audio ([0-9]+)>",
                              plan["global_prompt"])
        require(sorted(declared) == [("S1", "1"), ("S2", "2"), ("S3", "3")],
                "three distinct numbered bindings required")
    rows, owners, edge, end_key = [], {}, 0, 0
    for j,(e,t) in enumerate(zip(plan["events"],binding["events"]),1):
        require(e["event_index"] == t["event_index"] == j, "event order")
        a,b = e["start_frame"],e["end_frame_exclusive"]
        u,v = t["text_key_start"],t["text_key_end"]
        require(a == edge < b and end_key <= u < v <= binding["text_len"], "gaps or overlaps")
        line,slot = e["local_prompt"],0
        if len(refs) == 3 and "<d>" not in line:
            require(not re.search(r"<Audio [0-9]+>", line), "unspoken turn references a voice")
        if "<d>" in line or "</d>" in line:
            require(line.count("<d>") == line.count("</d>") == 1 and
                    re.search(r"<d>\[Chinese\][^<>]+</d>",line), "one utterance per turn")
            tags = re.findall(r"<Audio (\d+)>",line)
            if len(refs) == 1:
                require(tags in ([],["1"]) and "(S1)" in line, "unbound solo")
                role,slot = "S1",1
            else:
                digits = "123" if len(refs) == 3 else "12"
                match = re.findall(rf"\((S[{digits}])\)[^()<>]*<Audio ([{digits}])>",line)
                require(len(tags) == len(match) == 1, "ambiguous role")
                role,slot = match[0][0],int(match[0][1])
                require(f"{role} speaks only in the timbre of <Audio {slot}>" in plan["global_prompt"],
                        "inconsistent global voice tag")
            if len(refs) == 3:
                # Numbered inputs may start in any order. Repeated turns retain their slot.
                require(role == f"S{slot}", "wrong reference for numbered speaker")
                owners[role] = slot
            else:
                require(owners.setdefault(role,len(owners)+1) == slot, "use first-speaker reference order")
        rows.append((a,b,u,v,slot))
        edge,end_key = b,v
    require(len(owners) == len(refs) and edge == plan["frame_count"], "incomplete timeline")
    return tuple(rows),tuple(refs),binding["text_len"]


def compact(layout, spec, device):
    import torch
    events, ref_sizes, nt = spec
    seg = list(layout.segments)
    require(seg[0] == (0,nt,"text") and [k for _,_,k in seg[-2:]] == ["audio","video"],
            "unexpected packed order")
    require(all(k in ("ref_img","ref_audio") for _,_,k in seg[1:-2]) and
            all(a < b and (not j or a == seg[j-1][1]) for j,(a,b,k) in enumerate(seg)), "layout")
    refs = [(a,b) for a,b,k in seg if k == "ref_audio"]
    require(tuple(b-a for a,b in refs) == ref_sizes, "reference lengths")
    start,stop,_ = seg[-2]
    n = layout.signature[-1]
    require(stop-start == 2*n and abs(n-events[-1][1]*40/24) <= 3, "stereo duration")
    # Remove visual rows before projecting. Time indices are channel-major.
    packed = list(range(nt))
    labels = [0]*nt
    slots = [0]*nt
    for j,(_,_,u,v,_) in enumerate(events,1):
        labels[u:v] = [j]*(v-u)
    for i,(a,b) in enumerate(refs,1):
        packed.extend(range(a,b))
        labels.extend([-1]*(b-a))
        slots.extend([i]*(b-a))
    time_ids = []
    for j,(_,b,_,_,_) in enumerate(events,1):
        end = n if j == len(events) else (b*10+2)//6
        require(len(time_ids) < end <= n, "empty audio window")
        time_ids.extend([j]*(end-len(time_ids)))
    packed.extend(range(start,stop))
    turns = torch.tensor(time_ids*2,device=device)
    labels = torch.tensor(labels+time_ids*2,device=device)
    owner = torch.tensor([0]+[x[-1] for x in events],device=device)[turns]
    slots = torch.tensor(slots+[0]*(2*n),device=device)
    visible = ((labels == 0) | (labels == turns[:,None]) |
               ((owner[:,None] != 0) & (slots == owner[:,None])))
    return torch.tensor(packed,device=device),visible,start,stop


def isolate(attn, h, rope, base, routing):
    from torch.nn.functional import scaled_dot_product_attention
    idx,mask,start,stop = routing
    require(rope.ndim == 6 and rope.shape[1] == len(h) and base.shape == h.shape, "unsupported core")
    count = stop-start
    calls = []
    def read(_original,q,k,v,heads,*,skip_reshape=False,**kw):
        require(skip_reshape and kw.get("mask") is None and q.ndim == 4 and
                q.shape == k.shape == v.shape and q.shape[2] == idx.numel(), "QKV layout")
        calls.append(True)
        y = scaled_dot_product_attention(q[:,:,-count:],k,v,attn_mask=mask)
        out = q.new_zeros(q.shape)
        out[:,:,-count:] = y
        return out.transpose(1,2).flatten(2)
    local = attn(h.index_select(0,idx),rope_freqs=rope.index_select(1,idx),
                 transformer_options={"optimized_attention_override":read})
    require(len(calls)==1, "native backend ignored isolation")
    base[start:stop].copy_(local[-count:])
    return base


class PPCRefineTurnIsolation:
    DESCRIPTION = ("H3 per-turn isolation for one or two ordered references, or three "
                   "explicitly numbered voices (numbered_three_v1).")
    CATEGORY = "PPC/H3"
    RETURN_TYPES = ("MODEL","PPC_TURN_TRACE")
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"relay_model":("MODEL",),
                            "plan":("H3_T8_PROMPT_RELAY_PLAN",),"positive":("CONDITIONING",)}}

    @classmethod
    def IS_CHANGED(cls,**kwargs):
        return float("nan")

    def apply(self,model,relay_model,plan,positive):
        attachment = relay_model.get_attachment("t8_prompt_relay_v1")
        require(attachment and model is not relay_model, "separate refinement model required")
        binding = attachment["binding"]
        spec = compile_events(plan,binding)
        require(attachment["binding_hash"] == binding["binding_hash"] and positive and all(
            m["model_conds"]["t8_prompt_relay_binding_hash"].cond == binding["binding_hash"] and
            t.shape[1] == spec[2] for t,m in positive), "unpaired conditioning")
        clone = model.clone()
        patches = clone.model_options["transformer_options"].get("patches_replace",{}).get("dit",{})
        blocks = clone.get_model_object("diffusion_model").blocks
        trace = {"layers":len(blocks),"calls":Counter(),"turns":[x[-1] for x in spec[0]]}
        cache = {}
        def wrap(args, callbacks, *, index, previous):
            flags = args["transformer_options"].get("cond_or_uncond")
            if flags and all(f==1 for f in flags):
                return previous(args,callbacks)
            require(flags and all(f==0 for f in flags), "unverified conditional batch")
            layout = args["layout"]
            def original(actual):
                native = blocks[index].attn
                producer = actual.get("attention") or native
                def filtered(h,rope_freqs=None,transformer_options=None):
                    key = (tuple(layout.signature),tuple(layout.segments),h.device)
                    if key not in cache:
                        cache.clear()
                        cache[key] = compact(layout,spec,h.device)
                    base = producer(h,rope_freqs=rope_freqs,transformer_options=transformer_options)
                    out = isolate(native,h,rope_freqs,base,cache[key])
                    trace["calls"][index] += 1
                    return out
                return callbacks["original_block"]({**actual,"attention":filtered})
            before = trace["calls"][index]
            result = previous(args,{**callbacks,"original_block":original})
            require(trace["calls"][index] == before+1, "block skipped native attention")
            return result
        for i in range(len(blocks)):
            prev = patches.get(("double_block",i))
            require(callable(prev) and getattr(prev,"__name__","")=="block_patch" and
                    "make_h3_block_patch" in getattr(prev,"__qualname__",""), "expected H3 sparse producer")
            clone.set_model_patch_replace(partial(wrap,index=i,previous=prev),"dit","double_block",i)
        return clone,trace


class PPCRefineTurnReport:
    CATEGORY = "PPC/H3"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "report"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"trace":("PPC_TURN_TRACE",),"sampled_latent":("LATENT",)}}

    def report(self,trace,sampled_latent):
        counts = [trace["calls"][i] for i in range(trace["layers"])]
        require(counts and min(counts)>0 and len(set(counts))==1,"incomplete sampling trace")
        return (json.dumps(dict(layers=len(counts),passes=counts[0],turns=trace["turns"])),)
