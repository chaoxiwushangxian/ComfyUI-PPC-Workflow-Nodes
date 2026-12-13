"""Check one decoded shot against actual reference images before segment encoding."""
import json
import logging
import re
import torch
import torch.nn.functional as F

from .decoded_speech_clock import decoded_speech_clock, quiet_frame_region

# This node is for spoken shots. The existing visual-only path owns silent shots.
# Explicit editorial directions are resolved from the user's shot, before prompt augmentation.
SLOT = re.compile(r"(?:<Picture\s*|\bPicture\s+|(?:图片|参考图|图)\s*)(\d+)", re.I)
FRAME = re.compile(r"首帧|尾帧|定格画面|作为.{0,6}(?:场景|镜头)|当作.{0,6}(?:场景|镜头)|(?:first|last|key)[ -]?frame|as (?:the |a )?(?:shot|scene)", re.I)
SHOW = re.compile(r"(?:展示|显示|呈现|插入|切至|切到)(?:这张|该|那张)?(?:原图|照片|图\s*\d+)|(?:display|show|insert|cut to|hold) (?:the |a )?(?:source|original|reference) (?:picture|photo|image)", re.I)
PHOTO = re.compile(r"参考图|照片|原图|reference (?:picture|photo|image)|source (?:photo|image)|<Picture\s*\d+>", re.I)
NEGATIVE = re.compile(r"不要|禁止|不得|不可|不能|do not|must not|never|without",re.I)


OPENING = re.compile(r"首帧|first[ -]?frame", re.I)
ENDING = re.compile(r"尾帧|last[ -]?frame", re.I)
ORIGINAL_INSERT = re.compile(
    r"^\s*<Picture\s+(\d+)>\s+(?:is|remains) the (?:sole|only) (?:image )?source,\s*"
    r"(?:shown|displayed) as (?:the (?:complete|full) original (?:[\w-]+ ){0,3}(?:page|image|photo|picture)"
    r"|a same-source local enlargement only)\b", re.I)


def edge_clauses(line):
    """Keep each numbered reference with its own boundary in a combined direction."""
    if NEGATIVE.search(line) or not (OPENING.search(line) and ENDING.search(line) and len(set(SLOT.findall(line))) > 1):
        return [line]
    clauses = re.split(r"[,，、]|以及|并且|并将|而将|和|\band\b", line, flags=re.I)
    mapped = [clause for clause in clauses if OPENING.search(clause) or ENDING.search(clause)]
    if (len(mapped) < 2
        or any(not SLOT.search(clause) or (OPENING.search(clause) and ENDING.search(clause))
               for clause in mapped)
        or any(SLOT.search(clause) for clause in clauses if clause not in mapped)):
        raise ValueError("Specify each reference picture and its first or last frame in a separate clause")
    return mapped


def permitted_slots(source, seg):
    source = re.sub(r"<d>.*?</d>", "", source, flags=re.I|re.S)
    permits = {"shot": set(), "opening": set(), "ending": set()}
    for flag, edge, key in (("first_frame_enabled","opening","first_frame_slot"),("last_frame_enabled","ending","last_frame_slot")):
        if seg.get(flag) is True:
            permits[edge].add(seg.get(key) or 0)
    parts = list(re.finditer(r"(?im)^\s*\[Shot\s+(\d+)\]",source))
    if parts:
        n = seg.get("shot")
        if not isinstance(n,int):
            raise ValueError("Cannot resolve authored shot index")
        i = next((i for i,m in enumerate(parts) if int(m[1])==n+1), None)
        if i is None:
            raise ValueError("Missing authored shot for reference permission")
        section = source[parts[i].end():parts[i+1].start() if i+1<len(parts) else len(source)]
        # The project-wide brief can explicitly request a reference photo throughout.
        header = source[:parts[0].start()]
        global_rules = [line for line in header.splitlines() if re.search(r"全片|每一镜|每个镜头|every shot|throughout",line,re.I)]
        source = section + "\n" + "\n".join(global_rules)
    sentences = re.split(r"[。！？;；\n]|(?<=[.!?])\s+", source)
    for line in (clause for sentence in sentences for clause in edge_clauses(sentence)):
        insert = ORIGINAL_INSERT.match(line)
        if insert and not NEGATIVE.search(re.sub(r"\bwithout redrawing\b", "", line[insert.end():], flags=re.I)):
            permits["shot"].add(int(insert[1]))
        if NEGATIVE.search(line):
            continue
        if SHOW.search(line) or (FRAME.search(line) and (SLOT.search(line) or PHOTO.search(line))):
            numbers = SLOT.findall(line)
            slots = set(map(int,numbers)) or {0}
            first = OPENING.search(line)
            last = ENDING.search(line)
            if first:
                permits["opening"].update(slots)
            if last:
                permits["ending"].update(slots)
            if not first and not last:
                permits["shot"].update(slots)
    return permits

def probe(images):
    return F.interpolate(images.permute(0,3,1,2)[:, :3],size=(48,32),mode="area").float().cpu()


def thumbnails(reference, aspect):
    x = reference[:1]
    h,w = x.shape[1:3]
    refs = [probe(x)]
    if w / h > aspect:
        width = max(1,round(h*aspect))
        left = (w-width)//2
        refs.append(probe(x[:,:,left:left+width]))
    else:
        height = max(1,round(w/aspect))
        top = (h-height)//2
        refs.append(probe(x[:,top:top+height]))
    # The renderer can partially crop before resizing to its output aspect.
    if w / h > aspect:
        edge=(w-width)//4
        mid=x[:,:,edge:w-edge]
    else:
        edge=(h-height)//4
        mid=x[:,edge:h-edge]
    if edge:
        refs.append(probe(mid))
    return torch.cat(refs)



def isolated_reference_insert(images, small, hits, fps, source, seg, allowed):
    """An isolated, unrequested static source photo between two clear cuts."""
    if (not 16 <= fps <= 60 or any(allowed.values())
            or any(seg.get(k) for k in ('first_frame_enabled','last_frame_enabled',
                'continuation','raw_passthrough','guide_enabled','authored_shot_windows',
                'internal_split_origin','visual_only','check_cut_only'))):
        return images,0
    text=re.sub(r'<d>.*?</d>', '',source,flags=re.S|re.I)
    if re.search(r'(?i)flash[- ]?(?:frame|back|cut)|montage|freeze[- ]?frame|snap zoom|whip pan|slide[- ]?show|cutaway|insert (?:shot|the)|illustration|certificate|闪回|快闪|定格|插画|证书|插入原图|展示照片',text):
        return images,0
    bad=torch.where(hits)[0].tolist()
    if not 1<=len(bad)<=round(fps*.17) or bad[-1]-bad[0]+1!=len(bad):
        return images,0
    start,end=bad[0],bad[-1]+1
    if start<1 or end+3>len(images):
        return images,0
    delta=small.diff(dim=0).abs().mean((1,2,3))
    # Near a chunk boundary little left context is available. Require both
    # stronger cuts and a stable multi-frame photo, never an isolated single.
    if start<3 and (end-start<2 or float(delta[start:end-1].max())>.012):
        return images,0
    prev=float(delta[max(start-3,0):start-1].max()) if start>1 else 0.
    if (min(float(delta[start-1]),float(delta[end-1])) < (.26 if start<3 else .18)
        or max(prev,float(delta[end:end+2].max()))>.065
        or (end-start>1 and float(delta[start:end-1].max())>.035)):
        return images,0
    fixed=images.clone()
    fixed[start:end]=images[end:end+1]
    return fixed,end-start

def matched_frames(frames, refs, strict=False):
    hits = torch.zeros(len(frames),dtype=torch.bool)
    for index,ref in enumerate(refs):
        # Uniform backgrounds cannot establish identity of a photograph.
        detail = ref-ref.mean(dim=(1,2),keepdim=True)
        if float(detail.square().mean()) < .004:
            continue
        centered = frames-frames.mean(dim=(2,3),keepdim=True)
        corr = (centered*detail).mean(dim=(1,2,3))/(centered.square().mean(dim=(1,2,3))*detail.square().mean()).clamp_min(1e-12).sqrt()
        mae=(frames-ref).abs().mean(dim=(1,2,3))
        if strict or index==2:
            hits |= (mae < .06) & (corr > .94)
        else:
            hits |= (mae < .08) & (corr > .78)
    return hits


class PPCSpokenReferenceFrameGuard:
    CATEGORY="PPC/Shot isolation"
    FUNCTION="apply"
    RETURN_TYPES=("IMAGE","INT")
    RETURN_NAMES=("images","replaced_frames")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"segment_json":("STRING",{"forceInput":True}),
                "authored_shot":("STRING",{"forceInput":True}),"fps":("FLOAT",{"default":24.0})},
                "optional":{**{f"ref_{i}":("IMAGE",) for i in range(1,10)},
                            "preserve_on_ambiguity":("BOOLEAN",{"default":False}),
                            "decoded_audio":("AUDIO",),
                            "decoded_vad":("STRING",{"forceInput":True}),
                            "portrait_crop_only":("BOOLEAN",{"default":False})}}

    def apply(self, images, segment_json, authored_shot, fps, preserve_on_ambiguity=False,
              decoded_audio=None, decoded_vad="", portrait_crop_only=False, **references):
        try:
            if portrait_crop_only:
                from .portrait_crop import check_portrait
                if decoded_audio is not None:
                    return images, 0
                return check_portrait(images, json.loads(segment_json), authored_shot, fps,
                                      references, permitted_slots)
            if decoded_audio is not None:
                return self.check_group(images, json.loads(segment_json), authored_shot, fps,
                                        decoded_audio, decoded_vad, references)
            return self.check_images(images, segment_json, authored_shot, fps, **references)
        except (ValueError, TypeError) as error:
            if not preserve_on_ambiguity:
                raise
            logging.getLogger(__name__).warning("Reference frame guard left the shot intact: %s", type(error).__name__)
            return images, 0

    def check_group(self, images, group, source, fps, audio, vad, references):
        if (not isinstance(group, dict) or group.get("submitted_authored_cut_group") is not True
                or group.get("keep_start") != 0 or not source.strip()
                or any(group.get(key) for key in ("guide_enabled", "continuation"))):
            return images, 0
        cuts = group.get("local_cut_frames")
        windows = group.get("authored_shot_windows")
        keep_count = group.get("keep_count")
        if (not isinstance(cuts, list) or not isinstance(windows, list) or len(cuts) < 2
                or cuts[0] != 0 or len(windows) != len(cuts) or type(keep_count) is not int
                or keep_count > len(images) or any(type(cut) is not int for cut in cuts)):
            return images, 0
        stops = cuts[1:] + [keep_count]
        if not all(isinstance(window, dict) and start < end and window.get("start") == start
                   and window.get("end") == end and isinstance(window.get("metadata"), dict)
                   for window, start, end in zip(windows, cuts, stops)):
            return images, 0
        timing = decoded_speech_clock(audio, vad, len(images), fps)
        if timing is None:
            return images, 0
        waveform, rate, intervals = timing
        # A compiled group uses raw_passthrough to preserve its prompt. A native
        # shot marked raw_passthrough still owns its own frame boundaries.
        # These ports carry the original upload slots, independent of the H3 route.
        original_slots = {f"route_slot_{slot}": slot for slot in range(1, 10)}
        authored_inserts = group.get("authored_insert_windows", [])
        if not isinstance(authored_inserts, list) or any(
                not isinstance(insert, dict) or type(insert.get("shot")) is not int for insert in authored_inserts):
            return images, 0
        inserts = {insert["shot"] for insert in authored_inserts}
        result, repaired = images, 0
        for window, start, end in zip(windows, cuts, stops):
            shot = window["metadata"]
            if (shot.get("shot") in inserts or any(shot.get(key) for key in (
                    "first_frame_enabled", "last_frame_enabled", "guide_enabled", "continuation", "raw_passthrough"))):
                continue
            # At an internal cut, require independent visual evidence that the prefix
            # starts at exactly this frame. A guessed cut could overwrite the previous shot.
            if start and float(probe(images[start-1:start+1]).diff(dim=0).abs().mean()) < .13:
                continue
            local = [(max(left, start) - start, min(right, end) - start)
                     for left, right in intervals if left < end and right > start]
            if not local:
                continue
            shot = dict(shot, **original_slots, locked_speech_windows={
                "clock": "decoded_video_frames", "intervals": local})
            _, count = self.check_cut(images[start:end], shot, source, fps, references)
            if not count:
                continue
            quiet_start, quiet_end = max(0, start - 2), start + count + 3
            if (quiet_end > end or any(left < quiet_end and right > quiet_start for left, right in intervals)
                    or not quiet_frame_region(waveform, rate, fps, quiet_start, quiet_end)):
                continue
            if result is images:
                result = images.clone()
            result[start:start+count] = images[start+count:start+count+1]
            repaired += count
        return result, repaired

    def check_images(self, images, segment_json, authored_shot, fps, **references):
        seg=json.loads(segment_json)
        if not isinstance(seg, dict):
            raise ValueError("Expected shot metadata as a JSON object")
        if seg.get("check_cut_only") is True:
            return self.check_cut(images, seg, authored_shot, fps, references)
        if seg.get("visual_only") is True or not (seg.get("speaker_units") or seg.get("text")):
            return images,0
        if not authored_shot.strip():
            raise ValueError("The original shot directions are required for photographic reference checking")
        if seg.get("original_reference_slots") is True and (
                any(seg.get(k) for k in ('guide_enabled','raw_passthrough','authored_shot_windows','continuation','internal_split_origin'))
                or re.search(r'(?i)flash[- ]?(?:frame|back|cut)|montage|freeze[- ]?frame|snap zoom|whip pan|slide[- ]?show|illustration|certificate|闪回|快闪|定格|插画|证书|插入原图|展示照片',authored_shot)):
            return images,0
        allowed = permitted_slots(authored_shot,seg)
        refs=[]
        for port,r in references.items():
            local_slot=int(port.split("_")[1])
            slot=local_slot if seg.get("original_reference_slots") is True else seg.get(f"route_slot_{local_slot}",seg.get(f"slot_{local_slot}",local_slot))
            if {0,slot} & allowed["shot"]:
                continue
            if isinstance(r,torch.Tensor) and r.ndim==4 and r.numel()>0:
                refs.append((slot,r))
        if not refs or len(images)<2:
            return images,0
        small=torch.cat([probe(images[i:i+16]) for i in range(0,len(images),16)])
        hits=torch.zeros(len(small),dtype=torch.bool)
        leading=[]
        isolated=[]
        for slot,ref in refs:
            current=matched_frames(small,thumbnails(ref,images.shape[2]/images.shape[1]))
            # A licensed opening photograph does not license its return later in the shot.
            for edge, indices in (("opening",range(len(current))),("ending",range(len(current)-1,-1,-1))):
                if not ({0,slot} & allowed[edge]):
                    continue
                for index in indices:
                    if not current[index]:
                        break
                    current[index]=False
            if (seg.get("original_reference_slots") is True and not current[0]
                    and 1 <= int(current.sum()) <= round(fps*.17)):
                # Recheck a single short interior run against that same reference.
                # Other references may legitimately resemble the subject later.
                strong=matched_frames(small[current],thumbnails(ref,images.shape[2]/images.shape[1]),strict=True)
                if bool(strong.all()):
                    isolated.append(current)
            if seg.get("original_reference_slots") is True and current[0]:
                leading.append(current)
            hits |= current
        # A later match to a different product image must not veto a unique leader.
        if len(leading)==1 and not any(allowed.values()) and not any(seg.get(k) for k in (
                'guide_enabled','raw_passthrough','authored_shot_windows','continuation','internal_split_origin')):
            first=leading[0]
            if (not first[round(fps*.25):].any() and len(first)>round(fps*.25)
                    and torch.equal(first[:round(fps*.25)],hits[:round(fps*.25)])
                    and not re.search(r'(?i)flash[- ]?(?:frame|back|cut)|montage|freeze[- ]?frame|snap zoom|illustration|certificate|闪回|快闪|定格|插画|证书',authored_shot)):
                hits=first
        if not hits.any():
            return images,0
        bad=torch.where(hits)[0].tolist()
        if bad[0]>0 and seg.get("original_reference_slots") is True:
            if len(isolated)!=1:
                return images,0
            return isolated_reference_insert(images,small,isolated[0],fps,authored_shot,seg,allowed)
        # A short static photographic leader followed by a definite cut can be replaced in place.
        # A match in the body, at the end, or during continuous motion requires a new render.
        n=len(bad)
        if (bad!=list(range(n)) or n>round(fps*.25) or n+2>=len(images)
            or float((small[n]-small[n-1]).abs().mean())<.12
            or (n>1 and float((small[1:n]-small[:n-1]).abs().mean(dim=(1,2,3)).max())>.04)):
            raise ValueError("Source photograph match outside a short static shot opening; review authored shot or regenerate")
        # Only the suspect image slots change; subsequent mouth positions stay at their original times.
        return torch.cat((images[n:n+1].expand(n,-1,-1,-1),images[n:])),n

    def check_cut(self, images, seg, authored_shot, fps, references):
        """Only touch confirmed static frames wholly before a locked dialogue interval."""
        if seg.get("visual_only") is True or not (seg.get("speaker_units") or seg.get("text")):
            return images, 0
        if not 8 <= fps <= 120:
            return images, 0
        timing = seg.get("locked_speech_windows")
        if not isinstance(timing, dict) or timing.get("clock") != "decoded_video_frames":
            return images, 0
        spans = timing.get("intervals")
        if not isinstance(spans,list) or not spans:
            return images, 0
        if any(not isinstance(span,(list,tuple)) or len(span)!=2
               or any(type(n) is not int for n in span) or not 0<=span[0]<span[1]<=len(images)
               for span in spans):
            return images, 0
        limit = min(round(fps*.25), min(start for start,_ in spans)-1, len(images)-3)
        if limit < 1 or not authored_shot.strip():
            return images, 0
        allowed = permitted_slots(authored_shot, seg)
        small = probe(images[:limit+3])
        hits = torch.zeros(len(small), dtype=torch.bool)
        for port, ref in references.items():
            local = int(port.split("_")[1])
            slot = seg.get(f"route_slot_{local}", seg.get(f"slot_{local}", local))
            if {0,slot} & (allowed["shot"] | allowed["opening"] | allowed["ending"]):
                continue
            if isinstance(ref,torch.Tensor) and ref.ndim==4 and ref.numel()>0:
                hits |= matched_frames(small, thumbnails(ref,images.shape[2]/images.shape[1]))
        n = int(hits.sum().item())
        if not 0<n<=limit or not hits[:n].all() or hits[n:].any():
            return images, 0
        delta = (small[1:] - small[:-1]).abs().mean(dim=(1,2,3))
        if delta[n-1] < .12 or (n>1 and delta[:n-1].max() > .04):
            return images, 0
        fixed = images.clone()
        fixed[:n] = images[n:n+1]
        return fixed,n


NODE_CLASS_MAPPINGS={"PPCSpokenReferenceFrameGuard":PPCSpokenReferenceFrameGuard}
