from __future__ import annotations

"""24 fps opt-in staged reference guard. No global loop state or disk writes."""
import json
import re
from dataclasses import dataclass
import torch
from .spoken_reference_guard import probe, PPCSpokenReferenceFrameGuard


def scan(v, row, s, refs, fps):
    y, n = PPCSpokenReferenceFrameGuard().apply(
        v,
        json.dumps(row),
        s,
        fps,
        portrait_crop_only=True,
        preserve_on_ambiguity=True,
        **refs,
    )
    diff = (y != v).flatten(1).any(1).nonzero().flatten().tolist() if n else []
    return diff


def validate_join(v, left, right, text, refs, fps=24):
    # Only evaluate a potential rebound immediately preceding an authored cut.
    mid = len(v) // 2
    if (
        not 16 <= fps <= 60
        or len(v) != 2 * mid
        or mid < fps / 2
        or right.get("shot") != left.get("shot", -2) + 1
        or any(
            a.get("visual_only") is not False
            or any(
                a.get(k)
                for k in (
                    "first_frame_enabled",
                    "last_frame_enabled",
                    "continuation",
                    "carry_image",
                    "raw_passthrough",
                    "guide_enabled",
                    "check_cut_only",
                    "authored_shot_windows",
                    "internal_split_origin",
                )
            )
            for a in [left, right]
        )
    ):
        return []
    blocks = re.split(r"(?im)^\s*\[Shot\s+\d+\]", text)
    if len(blocks) <= right["shot"] + 1:
        return []
    scope = "\n".join((blocks[0], blocks[left["shot"] + 1], blocks[right["shot"] + 1]))
    if re.search(
        r"快推|急推|快速推近|特写|闪回|插画|证书|首帧|尾帧|转场|授权|montage|insert|cutaway|flash|whip pan|snap zoom|first.frame|last.frame|(?<!post-)transition|certificate|illustration|rapid push|fast push",
        scope,
        re.I,
    ):
        return []
    diff = scan(v, right, text, refs, fps)
    if (
        not diff
        or diff[-1] != mid - 1
        or diff != list(range(mid - len(diff), mid))
        or not 2 <= len(diff) <= round(0.17 * fps)
    ):
        return []
    return diff


def leader_safe(v, n):
    # Retain an ambiguous leading match if motion across the boundary
    # is far smaller than the candidate's exit to the next shot.
    mid = len(v) // 2
    d = probe(v[mid - 2 : mid + n + 2]).diff(dim=0).abs().mean((1, 2, 3))
    return float(d[1]) >= 0.12 and float(d[n + 1]) >= 0.12


def edits(a, row, text, refs, fps, prior, report):
    n = len(a)
    candidates = []
    veto = []
    for portrait in (True, False):
        try:
            b, num = PPCSpokenReferenceFrameGuard().apply(
                a,
                json.dumps(row),
                text,
                fps,
                portrait_crop_only=portrait,
                preserve_on_ambiguity=False,
                **refs,
            )
        except (ValueError, TypeError) as exc:
            report.setdefault("review", []).append(
                [
                    row["output_start"],
                    portrait,
                    type(exc).__name__,
                    "ambiguous reference",
                ]
            )
            continue
        if not num:
            continue
        mask = (a != b).flatten(1).any(1)
        changes = torch.diff(
            mask.to(torch.int8),
            prepend=mask.new_zeros(1, dtype=torch.int8),
            append=mask.new_zeros(1, dtype=torch.int8),
        )
        for i, j in zip(
            (changes == 1).nonzero().flatten().tolist(),
            (changes == -1).nonzero().flatten().tolist(),
        ):
            if (
                not portrait
                and i == 0
                and row["output_start"]
                and (
                    prior is None
                    or j + 2 > len(prior) // 2
                    or not leader_safe(prior, j)
                )
            ):
                veto.append((i, j))
                continue
            for z in (j, i - 1):
                if 0 <= z < n and torch.equal(a[z : z + 1].expand_as(b[i:j]), b[i:j]):
                    candidates.append((i, j, z, "portrait" if portrait else "still"))
                    break
    return candidates, veto


def safe(changes, report):
    spans = set()
    for i, j, z, t in changes:
        if any(k in spans for k in range(i, j)):
            report["conflicts"] += 1
            return []
        spans.update(range(i, j))
    if any(z in spans for i, j, z, t in changes):
        report["conflicts"] += 1
        return []
    return sorted(changes)


@dataclass(frozen=True)
class Pending:
    images: torch.Tensor | None
    tail: torch.Tensor
    row: dict
    record: str
    changes: list
    protected: bool
    packed_rgb: bool = False
    motion: bool = False
    scale_tail: object = None
    adaptive_motion: bool = False


@dataclass(frozen=True)
class State:
    committed: str
    pending: Pending


def check(value):
    if not value:
        raise ValueError("fragment state or clock mismatch")


def history(state):
    if isinstance(state, str):
        x = json.loads(state)
        check(x == {"records": [], "paths": []})
        return state, state
    x = json.loads(state.committed)
    if state.pending.images is None:
        check(
            len(x["records"])
            == len(x["paths"])
            == json.loads(state.pending.record)["segment_index"] + 1
        )
        return state.committed, state.committed
    rec = json.loads(state.pending.record)
    check(len(x["records"]) == len(x["paths"]) == rec["segment_index"])
    rec["output_start"] = sum(x["retained_count"] for x in x["records"])
    x["records"].append(rec)
    x["ambience_previous"] = rec["ambience_context_plan"]["current"]
    return state.committed, json.dumps(x)


def possible(a):
    # At 24fps a seam correction covers at most 4 frames. Both available
    # portrait branches require a jump (> .115 or > .16) at its leading edge.
    if len(a) < 12:
        return False
    sm = (
        torch.nn.functional.interpolate(
            a[-5:, :, :, :3].permute(0, 3, 1, 2), size=(28, 16), mode="area"
        )
        .mean(1)
        .float()
        .cpu()
    )
    return bool((sm.diff(dim=0).abs().mean((1, 2)) > 0.110).any())


def retain_exact(images):
    src = images.detach()
    if src.device.type == "cpu" and src.dtype == torch.float32:
        # Never quantize an inexact source. Verify small chunks before retaining bytes.
        packed = None
        for i in range(0, len(src), 2):
            block = src[i:i+2]
            part = block.mul(255).round().to(torch.uint8)
            restored = part.float().div_(255)
            if not torch.equal(restored.contiguous().view(torch.int32), block.contiguous().view(torch.int32)):
                break
            if packed is None:
                packed = torch.empty(src.shape, dtype=torch.uint8)
            packed[i:i+2].copy_(part)
        else:
            if packed is not None:
                return packed, True
        del packed
    return src.to("cpu", copy=True), False


def render(p, extra, report):
    chosen = safe(p.changes + extra, report)
    source = p.images.float().div_(255) if p.packed_rgb else p.images
    if not chosen:
        return source
    y = source if p.packed_rgb else source.clone()
    for a, b, z, tag in chosen:
        if tag=="silent_tail":
            try:
                from .spare import stretch
                candidate=stretch(source[-64:].flip(0),b-a)
                if candidate is not None:
                    recovered,stats=candidate
                    y[-len(recovered):]=recovered.flip(0)
                    report['free_motion']=stats
                    report['fixed'].append([p.row['segment_index'],b-len(recovered),b,z,'free_motion'])
                else:report['silent_review']='unsafe motion'
            except Exception as exc:
                report['silent_review']=type(exc).__name__
            continue
        if tag=="seam" and report.get("exact_reference_tail") and p.motion:
            n=b-a
            block=source[-(4*n+1):].flip(0)
            if not torch.equal(block[n:n+1].expand_as(block[n:]),block[n:]):
                try:
                    recovered,method=cross.fill(block,n)
                    if recovered is None and isinstance(method,list):
                        recovered,method=cross.fill(block,n,3)
                except Exception as exc:
                    recovered,method=None,type(exc).__name__
                if recovered is None:
                    report["reference_tail_review"]=True
                else:
                    y[-len(recovered):]=recovered.flip(0)
                    report["fixed"].append([p.row["segment_index"],b-len(recovered),b,z,"tail_"+method])
                continue
        if p.motion and tag=="hand_opening" and len(chosen)==1 and a==0 and b==z:
            from .motion import prefix
            import time
            start=time.perf_counter()
            frames,metrics=prefix(source,b)
            if frames is None and p.adaptive_motion and not p.protected:
                from .adaptive_motion import recover, cv2
                try:
                    frames,metrics=recover(source,b,metrics)
                except (RuntimeError, ValueError, ArithmeticError, MemoryError, cv2.error) as exc:
                    report["adaptive_skipped"] = type(exc).__name__
            report["motion"]=[p.row["segment_index"],metrics,time.perf_counter()-start]
            if frames is not None:
                y[:len(frames)]=frames
                report["fixed"].append([p.row["segment_index"],0,len(frames),z,"retimed"])
                continue
        y[a:b] = p.images[z].float().div_(255) if p.packed_rgb else source[z]
        report["fixed"].append([p.row["segment_index"], a, b, z, tag])
    return y


class PPCFragmentClock:
    CATEGORY = "PPC/Shot isolation"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"state": ("*",)}}

    def run(self, state):
        return history(state)


class PPCFragmentStage(PPCFragmentClock):
    RETURN_TYPES = ("IMAGE", "STRING", "PPC_PENDING_FRAME_BATCH", "STRING", "IMAGE")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "total": ("INT", {"forceInput": True}),
                "state": ("*",),
                "images": ("IMAGE",),
                "record": ("STRING", {"forceInput": True}),
                "segment_json": ("STRING", {"forceInput": True}),
                "authored_shot": ("STRING", {"forceInput": True}),
                "insert": ("BOOLEAN", {"forceInput": True}),
            },
            "optional": {**{f"ref_{i}": ("IMAGE",) for i in range(1, 10)}, "hand_opening": ("BOOLEAN", {"default":False}),
                         "motion": ("BOOLEAN", {"default": False}), "middle": ("BOOLEAN", {"default": False}), "rebound": ("BOOLEAN", {"default": False}), "overlay": ("BOOLEAN", {"default": False}),
                         "unattended_edge": ("BOOLEAN", {"default": False}), "adaptive_motion": ("BOOLEAN", {"default": False})},
        }

    def block(self):
        from comfy_execution.graph import ExecutionBlocker

        return ExecutionBlocker(None)

    def run(
        self, state, images, record, segment_json, authored_shot, insert, total, hand_opening=False, motion=False, middle=False, rebound=False, overlay=False, unattended_edge=False, adaptive_motion=False, **refs
    ):
        report = {"fixed": [], "conflicts": 0, "veto": []}
        row = json.loads(segment_json)
        rec = json.loads(record)
        history_json = json.loads(history(state)[1])
        k = sum(x["retained_count"] for x in history_json["records"])
        n = len(images)
        check(
            n > 0
            and rec["decoded_count"] == rec["retained_count"] == rec["keep_count"] == n
        )
        check(
            rec["segment_index"] == row["segment_index"] == len(history_json["records"])
        )
        check(rec.get("output_start", k) == k)
        clock_shift = row.get("output_start") != k or row.get("keep_count") != n
        row.update(output_start=k, original_reference_slots=True)
        protected = (
            clock_shift
            or insert
            or row.get("visual_only") is not False
            or any(
                row.get(f)
                for f in (
                    "carry_image",
                    "guide_enabled",
                    "continuation",
                    "first_frame_enabled",
                    "last_frame_enabled",
                    "authored_shot_windows",
                    "internal_split_origin",
                    "raw_passthrough",
                    "check_cut_only",
                    "boundary_image_inherit",
                )
            )
        )
        a = images.detach()
        if a.shape[1:3] != (304, 168):
            h, w = a.shape[1:3]
            size = (min(304, h), min(168, w)) if h >= w else (min(168, h), min(304, w))
            # Keep the original aspect ratio, including square and widescreen.
            scale = min(size[0] / h, size[1] / w)
            size = tuple(max(1, round(x * scale)) for x in (h, w))
            a = torch.nn.functional.interpolate(
                a.movedim(-1, 1), size=size, mode="area"
            ).movedim(1, -1)
        a = a.cpu()
        seam = None
        from .spare import eligible
        free = bool(protected and refs and middle is True and motion is True and eligible(row,authored_shot,insert,clock_shift))
        if isinstance(state, State):
            p = state.pending
            extra = []
            if (
                len(p.tail) == 12
                and n >= 12
                and p.tail.shape[1:] == a.shape[1:]
                and not protected
                and not p.protected
            ):
                seam = torch.cat([p.tail, a[:12]])
                result = None
                if motion and hand_opening and middle and p.images is not None:
                    try:
                        result = recover(p,images,a,row,authored_shot,seam)
                    except Exception as exc:
                        report['split_error']=type(exc).__name__
                if result is not None:
                    p,images,a,pair_info=result
                    report['split']=pair_info
                    seam=None
                    hit=[]
                else:
                    hit = validate_join(seam, p.row, row, authored_shot, refs, 24)
                if (not hit and seam is not None and motion and middle and p.motion
                        and p.images is not None and not p.changes):
                    try:
                        from .ending import ending
                        hit=ending(seam,p.row,row,authored_shot,refs)
                        if (not hit and hand_opening is True and len(a)>=24
                                and (seam[12:18].diff(dim=0).abs().mean((1,2,3))>.16).any()
                                and (seam[6:12].diff(dim=0).abs().mean((1,2,3))>.18).any()):
                            from .hand_opening import detect
                            lead=detect(a,row,authored_shot,seam)
                            if lead:
                                clean=torch.cat((seam[:12],a[lead:lead+12]))
                                hit=ending(clean,p.row,row,authored_shot,refs,face_prefix=True,native=p.images.shape[1:3])
                                if hit:report["dual_boundary"]=lead
                        if hit:
                            from .ending import speech_risk, visible_role
                            if visible_role(authored_shot,p.row.get("shot")) or speech_risk(p.images, len(hit), p.packed_rgb):
                                report['tail_speech_review']=len(hit)
                                report.pop('dual_boundary',None)
                                hit=[]
                            else:
                                report['exact_reference_tail']=len(hit)
                    except Exception as exc:
                        hit=[]
                        report.pop("dual_boundary",None)
                        report['tail_skipped']=type(exc).__name__
                if hit and p.images is None:
                    report["late_candidate_preserved"] = True
                    hit = []
                if hit:
                    end = len(p.images)
                    extra = [(end - len(hit), end, end - len(hit) - 1, "seam")]
            if (free and p.protected and p.motion and p.images is not None and not p.changes
                    and len(p.tail)==12 and len(a)>=12 and p.tail.shape[1:]==a.shape[1:]):
                try:
                    from .ending import ending, speech_risk
                    candidate=ending(torch.cat([p.tail,a[:12]]),p.row,row,authored_shot,refs,
                                     silent=True,native=p.images.shape[1:3])
                    if candidate and not speech_risk(p.images,len(candidate),p.packed_rgb):
                        end=len(p.images)
                        report['silent_exact_tail']=len(candidate)
                        extra=[(end-len(candidate),end,end-len(candidate)-1,'silent_tail')]
                except Exception as exc:
                    report['silent_review']=type(exc).__name__
            output = render(p, extra, report) if p.images is not None else self.block()
            prev = p.record
        else:
            output = self.block()
            prev = ""
        changes = []
        if not protected:
            changes, report["veto"] = edits(
                a, row, authored_shot, refs, 24, seam, report
            )
        if (hand_opening is True and not protected and seam is not None
                and not changes and not report["veto"] and (not extra or report.get("dual_boundary"))
                and not p.changes and row.get("shot") == p.row.get("shot", -2) + 1):
            try:
                from .hand_opening import detect
                leading = detect(a, row, authored_shot, seam)
                if leading:
                    changes.append((0, leading, leading, "hand_opening"))
            except Exception as exc:
                report["hand_opening_skipped"] = type(exc).__name__
        check(0 <= rec["segment_index"] < total)
        tail = None
        if rebound is True and not protected and not changes and not report["veto"] and not row.get("authored_insert_enabled"):
            try:
                from .rebound import route
                prior = p.scale_tail if seam is not None and not extra and not p.changes and p.scale_tail is not None else None
                images, tail = route(images, a, row, authored_shot, prior, report,motion=motion)
            except Exception as exc:
                report["rebound_skipped"] = type(exc).__name__
        if middle is True and "rebound" not in report and not insert and not clock_shift and not changes and not report["veto"]:
            from .middle import screen
            images = screen(images, a, row, authored_shot, report)
            if (isinstance(state, State) and not extra and not p.changes
                    and type(p.row.get("shot")) is int and type(row.get("shot")) is int
                    and row.get("shot") == p.row.get("shot", -2) + 1
                    and not any(report.get(k) for k in ("split","late_candidate_preserved","review","middle","fixed","conflicts"))
                    and row.get("visual_only") is True):
                from .static_echo import prior_echo
                updated = prior_echo(images, a, p.tail, row, authored_shot, report)
                if updated is not images:
                    _, start, stop, source, _ = report["fixed"][-1]
                    a = a.clone()
                    a[start:stop] = a[source].clone()
                    images = updated
        if overlay is True and not protected and not changes and not report["veto"] and not any(key in report for key in ("middle","rebound","late_candidate_preserved","review")):
            try:
                from .overlay import screen as local_screen
                images=local_screen(images,a,row,authored_shot,refs,report)
            except Exception as exc:
                report["overlay_skipped"]=type(exc).__name__
        if (overlay is True and not protected and not insert and not clock_shift and not changes
                and not report["veto"] and not report["fixed"] and report.get("middle")
                and all(v.get("action")=="review" for v in report["middle"])
                and not any(k in report for k in ("rebound","late_candidate_preserved","review","overlay"))):
            try:
                from .overlay import screen as probe
                shadow={"fixed":[],"probe_only":True}
                proposed=probe(images,a,row,authored_shot,refs,shadow)
                if shadow.get("overlay"):
                    item=dict(shadow["overlay"],action="review",concurrent=True)
                    item.pop("pixels",None)
                    start,end=item["start"],item["end"]
                    isolated=all(end+2<=v["start"] or v["end"]+2<=start for v in report["middle"])
                    if (isolated and len(shadow["fixed"])==1 and proposed is not images
                        and shadow["overlay"].get("source")=="detail_inverse"
                        and shadow["overlay"].get("action")=="replace"):
                        images=proposed
                        item=dict(shadow["overlay"],concurrent=True)
                        report["fixed"].extend(shadow["fixed"])
                    report["overlay"]=item
            except Exception as exc:
                report["overlay_skipped"]=type(exc).__name__
        wait = (not protected or free) and rec["segment_index"] + 1 < total and possible(a)
        # Own the pending buffer. A batch slice can reference an entire parent allocation.
        retained, packed = retain_exact(images) if wait else (None, False)
        pending = Pending(retained, a[-12:].clone(), row, record, changes, protected, packed, motion, tail if not report.get("middle") and not report.get("overlay") else None, adaptive_motion is True)
        if wait:
            current = self.block()
        else:
            current = render(
                Pending(images, None, row, record, changes, protected, False, motion, adaptive_motion=adaptive_motion is True), [], report
            )
        if (unattended_edge is True and not wait and not protected and not changes
                and not report["veto"] and not report["fixed"] and not report["conflicts"]
                and not any((motion, middle, rebound, overlay))):
            try:
                from .edgeguard import apply_batch
                current, reason, indices = apply_batch(current, authored_shot, row, total)
                report["unattended_edge"] = [reason, indices]
            except (ImportError, ValueError, TypeError, RuntimeError, KeyError) as exc:
                report["unattended_skip"] = type(exc).__name__
        report["wait"] = wait
        return output, prev, pending, json.dumps(report), current


class PPCPreviousState(PPCFragmentClock):
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": ("*",),
                "committed": ("STRING", {"forceInput": True, "lazy": True}),
            }
        }

    def check_lazy_status(self, state, committed=None):
        return (
            ["committed"]
            if isinstance(state, State)
            and state.pending.images is not None
            and committed is None
            else []
        )

    def run(self, state, committed=None):
        if isinstance(state, State) and state.pending.images is not None:
            check(committed is not None)
            return (committed,)
        return (history(state)[0],)


class PPCFragmentCommit(PPCFragmentClock):
    RETURN_TYPES = ("PPC_FRAGMENT_STATE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "previous": ("STRING", {"forceInput": True}),
                "pending": ("PPC_PENDING_FRAME_BATCH",),
                "committed": ("STRING", {"forceInput": True, "lazy": True}),
            }
        }

    def check_lazy_status(self, previous, pending, committed=None):
        return ["committed"] if pending.images is None and committed is None else []

    def run(self, previous, pending, committed=None):
        new = State(previous if pending.images is not None else committed, pending)
        history(new)
        return (new,)


class PPCFragmentFlush(PPCFragmentClock):
    RETURN_TYPES = ("STRING",)

    def run(self, state):
        check(isinstance(state, State) and state.pending.images is None)
        return (history(state)[0],)


NODE_CLASS_MAPPINGS = {
    c.__name__: c
    for c in (
        PPCFragmentClock,
        PPCFragmentStage,
        PPCPreviousState,
        PPCFragmentCommit,
        PPCFragmentFlush,
    )
}

from dataclasses import replace
from . import split_boundary as cross
def recover(p,images,a,row,script,boundary):
 if p.changes or not p.motion or p.images is None or not cross.permitted(p.row,row,script):return
 counts=cross.split(boundary)
 if not counts:return
 l,h=counts
 prev=p.images[-(4*l+1):].flip(0)
 if p.packed_rgb:prev=prev.float().div_(255)
 left,ml=cross.fill(prev,l)
 if left is None:return
 right,mr=cross.fill(images,h)
 if right is None:return
 left=left.flip(0)
 x=p.images.clone()
 if p.packed_rgb:left=left.mul(255).round().byte()
 x[-4*l:]=left
 y=images.clone()
 y[:4*h]=right
 preview=torch.nn.functional.interpolate(right.movedim(-1,1),size=a.shape[1:3],mode='area').movedim(1,-1).cpu()
 aa=a.clone()
 aa[:4*h]=preview
 return replace(p,images=x,scale_tail=None),y,aa,[l,h,ml,mr]
