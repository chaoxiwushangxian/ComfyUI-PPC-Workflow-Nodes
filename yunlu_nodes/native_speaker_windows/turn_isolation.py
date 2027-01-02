"""Positive-only H3 audio read isolation for the refinement model.

Preserve the installed block producer. Recompute just the target audio
attention outputs on a compact subset through the native projection and RoPE.
This does not erase information already present in input hidden states.
"""
import hashlib
import json
import re
from collections import Counter, namedtuple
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


def compile_events(plan, binding, *, numbered_pair=False):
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
    if numbered_pair and len(refs) == 2:
        declared = re.findall(r"\b(S[0-9]+) speaks only in the timbre of <Audio ([0-9]+)>",
                              plan["global_prompt"])
        require(sorted(declared) == [("S1", "1"), ("S2", "2")],
                "two distinct numbered bindings required")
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
            if len(refs) == 3 or (numbered_pair and len(refs) == 2):
                # Numbered inputs may start in any order. Repeated turns retain their slot.
                require(role == f"S{slot}", "wrong reference for numbered speaker")
                owners[role] = slot
            else:
                require(owners.setdefault(role,len(owners)+1) == slot, "use first-speaker reference order")
        rows.append((a,b,u,v,slot))
        edge,end_key = b,v
    require(len(owners) == len(refs) and edge == plan["frame_count"], "incomplete timeline")
    return tuple(rows),tuple(refs),binding["text_len"]


def compact(layout, spec, device, *, close_context=False, per_turn=False):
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
    if per_turn:
        require(close_context and len(refs) == 2, "per-turn relay needs a numbered pair")
        routes = _turn_routes(events, ref_sizes, nt, n, time_ids, device)
        return torch.tensor(packed,device=device),routes,start,stop
    turns = torch.tensor(time_ids*2,device=device)
    labels = torch.tensor(labels+time_ids*2,device=device)
    owner = torch.tensor([0]+[x[-1] for x in events],device=device)[turns]
    slots = torch.tensor(slots+[0]*(2*n),device=device)
    visible = ((labels == 0) | (labels == turns[:,None]) |
               ((owner[:,None] != 0) & (slots == owner[:,None])))
    if close_context:
        # Keep scene instructions on the visual path. A local text token
        # must not relay scene tokens back to audio on the next layer.
        # Each reference reads only its own contiguous rows, without a mask.
        text = labels[:nt]
        # A non-speaking cue may contain a scene description. Keep audio
        # self-attention in both channels, but do not read those words.
        visible[:,:nt] &= (text != 0) & (owner[:,None] != 0)
        text_mask = text[:,None] == text
        visible = (visible,text_mask,ref_sizes)
    return torch.tensor(packed,device=device),visible,start,stop


# Cached row indices only. Independent calls avoid a square attention mask.
_TurnRoutes = namedtuple("_TurnRoutes", "queries inverse groups")


def _turn_routes(events, ref_sizes, nt, n, time_ids, device):
    import torch
    # All indices refer to the compact text/reference/target-audio layout.
    shared = []
    prev = 0
    for _, _, lo, hi, _ in events:
        shared.extend(range(prev, lo))
        prev = hi
    shared.extend(range(prev, nt))
    refs = {}
    offset = nt
    order, groups = [], []

    def route(rows, keys):
        if rows:
            order.extend(rows)
            groups.append((len(rows), torch.tensor(keys, dtype=torch.long, device=device)))

    # One-way conditioning: neither global text nor an uploaded voice reads
    # the generated conversation. Reusing a voice cannot relay a past line.
    route(shared, shared)
    for slot, size in enumerate(ref_sizes, 1):
        refs[slot] = list(range(offset, offset + size))
        route(refs[slot], refs[slot])
        offset += size
    start = 0
    for j, (_, _, lo, hi, slot) in enumerate(events, 1):
        stop = start
        while stop < n and time_ids[stop] == j:
            stop += 1
        words = list(range(lo, hi))
        sound = [offset + ch*n + t for ch in (0, 1) for t in range(start, stop)]
        if slot:
            # Current text and both audio channels may interact. References
            # and shared keys are read-only to all turns.
            rows = words + sound
            route(rows, shared + refs[slot] + rows)
        else:
            # Direction text remains available to picture rows. Let target
            # audio retain common ambience instructions and its own state.
            route(words, shared + words)
            route(sound, shared + sound)
        start = stop
    require(start == n and sorted(order) == list(range(offset + 2*n)), "incomplete relay partition")
    inverse = [0]*len(order)
    for i, row in enumerate(order):
        inverse[row] = i
    return _TurnRoutes(torch.tensor(order,device=device),torch.tensor(inverse,device=device),groups)


def _turn_attention(q, k, v, routes):
    from torch.nn.functional import scaled_dot_product_attention
    require(q.shape == k.shape == v.shape and q.shape[2] == routes.queries.numel(),
            "per-turn QKV length")
    permuted = q.index_select(2, routes.queries)
    result = q.new_empty(q.shape)
    start = 0
    for count, keys in routes.groups:
        end = start + count
        result[:,:,start:end] = scaled_dot_product_attention(
            permuted[:,:,start:end], k.index_select(2,keys), v.index_select(2,keys))
        start = end
    return result.index_select(2,routes.inverse).transpose(1,2).flatten(2)


def _packed_attention(q,k,v,mask,count):
    from torch.nn.functional import scaled_dot_product_attention
    if isinstance(mask,_TurnRoutes):
        return _turn_attention(q,k,v,mask)
    context = isinstance(mask,tuple)
    if context:
        mask,text_mask,ref_sizes = mask
        nt = text_mask.shape[0]
        require(nt+sum(ref_sizes)+count == q.shape[2], "invalid context boundaries")
    y = scaled_dot_product_attention(q[:,:,-count:],k,v,attn_mask=mask)
    out = q.new_zeros(q.shape)
    out[:,:,-count:] = y
    if context:
        out[:,:,:nt] = scaled_dot_product_attention(
            q[:,:,:nt],k[:,:,:nt],v[:,:,:nt],attn_mask=text_mask)
        a = nt
        for size in ref_sizes:
            b = a + size
            out[:,:,a:b] = scaled_dot_product_attention(q[:,:,a:b],k[:,:,a:b],v[:,:,a:b])
            a = b
    return out.transpose(1,2).flatten(2)


def _wraps_bound_relay(current, expected):
    # The sparse sampler can install its override after the T8 binding.
    # Reuse only the exact, direct delegation to this bound relay.
    from types import FunctionType
    if (not isinstance(current, FunctionType) or
            current.__qualname__ != "make_attention_override.<locals>.override"):
        return False
    try:
        names = current.__code__.co_freevars
        return current.__closure__[names.index("previous")].cell_contents is expected
    except (ValueError, IndexError, TypeError):
        return False


def _relay_single_pass(attn, h, rope, options, routing, expected):
    """Reuse the native QKV tensors on the ordinary low-resolution path."""
    idx,mask,start,stop = routing
    require(rope.ndim == 6 and rope.shape[1] == len(h), "unsupported core")
    require(options.get("optimized_attention_override") is expected, "relay producer changed")
    called = []
    def read(original,q,k,v,heads,*,skip_reshape=False,**kw):
        require(skip_reshape and not kw.get("skip_output_reshape") and kw.get("mask") is None
                and q.ndim == 4 and q.shape == k.shape == v.shape and q.shape[:3] == (1,heads,len(h)),
                "relay QKV layout")
        called.append(True)
        # Preserve the installed relay and its layout, timestep and memory options.
        if "transformer_options" in kw:
            kw["transformer_options"] = dict(kw["transformer_options"],optimized_attention_override=expected)
        base = expected(original,q,k,v,heads,skip_reshape=True,**kw)
        require(base.shape == (1,len(h),heads*q.shape[-1]), "relay output layout")
        packed = [t.index_select(2,idx) for t in (q,k,v)]
        local = _packed_attention(*packed,mask,stop-start)
        base.index_copy_(1,idx,local.to(base.dtype))
        return base
    result = attn(h,rope_freqs=rope,transformer_options=dict(options,optimized_attention_override=read))
    require(len(called)==1, "native backend ignored relay isolation")
    return result


def isolate(attn, h, rope, base, routing):
    idx,mask,start,stop = routing
    require(rope.ndim == 6 and rope.shape[1] == len(h) and base.shape == h.shape, "unsupported core")
    count = stop-start
    context = isinstance(mask,tuple)
    calls = []
    def read(_original,q,k,v,heads,*,skip_reshape=False,**kw):
        require(skip_reshape and kw.get("mask") is None and q.ndim == 4 and
                q.shape == k.shape == v.shape and q.shape[2] == idx.numel(), "QKV layout")
        calls.append(True)
        return _packed_attention(q,k,v,mask,count)
    local = attn(h.index_select(0,idx),rope_freqs=rope.index_select(1,idx),
                 transformer_options={"optimized_attention_override":read})
    require(len(calls)==1, "native backend ignored isolation")
    if not context:
        base[start:stop].copy_(local[-count:])
    else:
        base.index_copy_(0,idx,local)
    return base


def _native_block(args,callbacks):
    return callbacks["original_block"](args)


class PPCRefineTurnIsolation:
    DESCRIPTION = ("H3 per-turn isolation for one or two ordered references, or three "
                   "explicitly numbered voices (numbered_three_v1). Optional refine_closed and relay_closed protect cross-layer context. "
                   "relay_turns keeps shared context and couples each spoken line only to its own audio and numbered voice.")
    CATEGORY = "PPC/H3"
    RETURN_TYPES = ("MODEL","PPC_TURN_TRACE")
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"relay_model":("MODEL",),
                            "plan":("H3_T8_PROMPT_RELAY_PLAN",),"positive":("CONDITIONING",)},
                "optional":{"context_scope":(["audio_only","refine_closed","relay_closed","relay_turns"],
                                              {"default":"audio_only"})}}

    @classmethod
    def IS_CHANGED(cls,**kwargs):
        return float("nan")

    def apply(self,model,relay_model,plan,positive,context_scope="audio_only"):
        require(context_scope in ("audio_only","refine_closed","relay_closed","relay_turns"), "invalid context scope")
        attachment = relay_model.get_attachment("t8_prompt_relay_v1")
        require(attachment and model is not relay_model, "separate refinement model required")
        binding = attachment["binding"]
        spec = compile_events(plan,binding,numbered_pair=context_scope != "audio_only")
        require(attachment["binding_hash"] == binding["binding_hash"] and positive and all(
            m["model_conds"]["t8_prompt_relay_binding_hash"].cond == binding["binding_hash"] and
            t.shape[1] == spec[2] for t,m in positive), "unpaired conditioning")
        per_turn = context_scope == "relay_turns"
        if per_turn:
            require(len(spec[1]) == 2, "per-turn relay needs a numbered pair")
        early = per_turn or context_scope == "relay_closed"
        closed = context_scope != "audio_only"
        clone = (relay_model if early else model).clone()
        if early:
            options = clone.model_options.get("transformer_options",{})
            override = options.get("optimized_attention_override")
            require(callable(override) and getattr(override,"_t8_prompt_relay_binding_hash",None)
                    == binding["binding_hash"], "expected bound relay attention producer")
        patches = clone.model_options["transformer_options"].get("patches_replace",{}).get("dit",{})
        blocks = clone.get_model_object("diffusion_model").blocks
        trace = {"layers":len(blocks),"calls":Counter(),"turns":[x[-1] for x in spec[0]]}
        if per_turn:
            trace.update(scope=context_scope, wrapped=0, producer=0)
        if early:
            trace["reused"] = 0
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
                        cache[key] = compact(layout,spec,h.device,close_context=closed,per_turn=per_turn)
                    current = transformer_options.get("optimized_attention_override") if early else None
                    direct = actual.get("attention") is None
                    wrapped = (per_turn and direct and previous is not _native_block and
                               _wraps_bound_relay(current, override))
                    if early and direct and (previous is _native_block or current is override or wrapped):
                        # Delegate the visual computation to the *installed* producer.
                        out = _relay_single_pass(native,h,rope_freqs,transformer_options,cache[key],
                                                 current if wrapped else override)
                        trace["reused"] += 1
                        if wrapped:
                            trace["wrapped"] += 1
                    else:
                        base = producer(h,rope_freqs=rope_freqs,transformer_options=transformer_options)
                        out = isolate(native,h,rope_freqs,base,cache[key])
                        if per_turn and not direct:
                            trace["producer"] += 1
                    trace["calls"][index] += 1
                    return out
                return callbacks["original_block"]({**actual,"attention":filtered})
            before = trace["calls"][index]
            result = previous(args,{**callbacks,"original_block":original})
            require(trace["calls"][index] == before+1, "block skipped native attention")
            return result
        for i in range(len(blocks)):
            prev = patches.get(("double_block",i))
            if prev is None and early:
                # Relay owns the attention override on the unpatched block.
                # Keep the original producer and its options for all visual rows.
                prev = _native_block
            require(prev is _native_block or (callable(prev) and getattr(prev,"__name__","")=="block_patch" and
                    "make_h3_block_patch" in getattr(prev,"__qualname__","")), "expected H3 sparse producer")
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
        result = dict(layers=len(counts),passes=counts[0],turns=trace["turns"])
        if trace.get("scope") == "relay_turns":
            require(0 <= trace["wrapped"] <= trace["reused"] and
                    0 <= trace["producer"] <= sum(counts)-trace["reused"], "invalid producer breakdown")
            result.update(scope=trace["scope"], wrapped=trace["wrapped"],
                          producer=trace["producer"],
                          fallback=sum(counts)-trace["reused"]-trace["producer"])
        if "reused" in trace:
            reused = trace["reused"]
            require(0 <= reused <= sum(counts), "invalid projection trace")
            result.update(reused=reused,separate=sum(counts)-reused)
        return (json.dumps(result),)
