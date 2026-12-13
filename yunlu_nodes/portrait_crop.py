"""Opt-in correction for brief unrequested portrait crop changes within one spoken shot."""
import re
import torch
import torch.nn.functional as F


def _scales(frames, reference):
    # Compare a low-resolution image pyramid only at already detected discontinuities.
    y,x=torch.meshgrid(torch.arange(21),torch.arange(16),indexing="ij")
    grid=torch.stack(((x+.5)/8-1,(y+.5)/14-1),dim=-1)
    ref=reference[:1,:,:,:3].permute(0,3,1,2).mean(1,keepdim=True).float().cpu()
    ref=F.interpolate(ref,size=(256,144),mode='area')
    params=torch.cartesian_prod(torch.arange(1.,4.11,.1),torch.arange(-.32,.43,.04),torch.arange(-.54,.17,.035))
    best=torch.full((len(frames),),1.)
    scales=torch.zeros(len(frames))
    for p in params.split(512):
        points=grid[None]/p[:,None,None,:1]+p[:,None,None,1:]
        crops=F.grid_sample(ref.expand(len(p),-1,-1,-1),points,align_corners=False,padding_mode='border')[:,0]
        loss=(frames[:,None,:21]-crops).abs().mean((-1,-2))
        err,idx=loss.min(1)
        scales=torch.where(err<best,p[idx,0],scales)
        best=best.minimum(err)
    return [(float(a),float(b)*255) for a,b in zip(scales,best)]


def repair(images,reference,body,fps):
    if (not isinstance(images,torch.Tensor) or images.ndim!=4 or images.shape[-1]<3
        or not 16<=fps<=60 or len(images)<fps or not isinstance(reference,torch.Tensor)
        or reference.ndim!=4 or len(reference)!=1 or reference.shape[-1]<3
        or abs(reference.shape[2]/reference.shape[1]-images.shape[2]/images.shape[1])>.05
        or not re.search(r'\bmedium-close framing\b',body,re.I)
        or not re.search(r'framing stays stable|pushes in slowly to above the chest',body,re.I)
        or re.search(r'flash|insert|montage|cutaway|zoom|whip pan|close on|close-up|extreme|certificate|illustration|freeze.frame|插画|证书|闪回|特写|急推|定格',body,re.I)):
        return images,0
    small=torch.cat([F.interpolate(b[...,:3].permute(0,3,1,2),size=(28,16),mode='area').mean(1).float().cpu() for b in images.split(16)])
    if (not torch.isfinite(small).all() or not torch.isfinite(reference).all()
        or reference[0,::8,::8,:3].float().std().item()<.06):
        return images,0
    jumps=(small.diff(dim=0).abs().mean((1,2))>.115).nonzero().flatten().tolist()
    if not jumps or len(jumps)>8:return images,0
    limit=round(.17*fps)
    groups=[]
    for i in jumps:
        if not groups or i+1-groups[-1][-1]>limit:groups.append([])
        groups[-1].append(i+1)
    fixes=[]
    for group in groups:
        a,b=group[0],group[-1]
        if a<=limit:a=0
        if len(images)-b<=limit:b=len(images)
        if not 1<=b-a<=limit:continue
        sides=([a-1] if a else [])+([b] if b<len(images) else [])
        inner=list(range(a,b))
        hits=_scales(small[inner+sides],reference)
        middle=hits[:len(inner)]
        if (max(e for _,e in middle)>28 or min(e for _,e in middle)>22
            or max(s for s,_ in middle)<2.45):continue
        if min(s for s,_ in middle)<2.35 and not (
            len(inner)>=3 and all(t>s+.35 for (s,_),(t,_) in zip(middle,middle[1:]))):continue
        good=[(e,i) for i,(s,e) in zip(sides,hits[len(inner):]) if s<1.65 and e<19]
        if len(good)!=len(sides):continue
        if len(sides)==2 and (small[a-1]-small[b]).abs().mean()>.1:continue
        fixes.append((a,b,min(good)[1]))
    if not fixes:return images,0
    fixed=images.clone()
    for a,b,i in fixes:fixed[a:b]=images[i:i+1]
    return fixed,sum(b-a for a,b,_ in fixes)


def previous_portrait_prefix(images, fps, previous, current, refs, current_slot):
    """Only remove a stale portrait crop at an explicit cut to a wide view."""
    protected = (r"flash|insert|montage|cutaway|zoom|whip pan|close on|close-up|"
                 r"extreme|certificate|illustration|freeze.frame|first.frame|"
                 r"hold on|split.screen|transition|match cut|dissolve|crossfade|"
                 r"插画|证书|特写|急推|快推|推近|定格|首帧|尾帧|转场|叠化|\bpush[- ]in\b|last.frame")
    if (not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] < 3
            or min(images.shape[1:3]) < 32 or not 16 <= fps <= 60 or len(images) < 8
            or not re.search(r"\bmedium[- ]close framing\b", previous, re.I)
            or not re.search(r"\b(?:a )?cut (?:back )?to\b", current, re.I)
            or not re.search(r"\b(?:begins?|opens?|starts?) (?:from behind|(?:in|with|on) (?:a )?wide (?:shot|view|framing))\b", current, re.I)
            or re.search(protected, previous + "\n" + current, re.I)
            or re.search(r"\b(?:medium[- ]close|portrait|start on (?:his|her) face|do not cut|no cut)\b", current, re.I)):
        return 0
    slots = set(re.findall(r"<Picture\s+([1-9])>", previous, re.I))
    if len(slots) != 1 or current_slot in slots:
        return 0
    ref, target = (refs.get("ref_" + slot) for slot in (slots.pop(), current_slot))
    for pic in (ref, target):
        if (not isinstance(pic, torch.Tensor) or pic.ndim != 4 or pic.shape[0] != 1
                or pic.shape[-1] < 3 or min(pic.shape[1:3]) < 32
                or not torch.isfinite(pic).all() or pic[0, ::8, ::8, :3].float().std().item() < .06):
            return 0
    if abs(ref.shape[2]/ref.shape[1] - images.shape[2]/images.shape[1]) > .05:
        return 0
    limit = round(.13 * fps)
    probe = F.interpolate(images[:limit+5, ..., :3].permute(0, 3, 1, 2),
                          size=(28, 16), mode="area").mean(1).float().cpu()
    if not torch.isfinite(probe).all():
        return 0
    delta = probe.diff(dim=0).abs().mean((1, 2))
    jumps = (delta > .16).nonzero().flatten()
    if len(jumps) != 1:
        return 0
    k = int(jumps[0]) + 1
    if not 1 <= k <= limit or (k>1 and delta[:k-1].max() > .025) or delta[k:k+3].max() > .055:
        return 0
    prior = _scales(probe[:k+2], ref)
    if any(scale < 2.5 or err > 19 for scale, err in prior[:k]):
        return 0
    if k == 1 and (prior[0][1] > 17.5 or delta[0] < .20):
        return 0
    if min(err for _, err in prior[k:]) < 28:
        return 0
    # An ambiguous match to the requested subject must remain untouched.
    match = _scales(probe[:k], target)
    return k if all(b[1] > a[1] + 10 for a, b in zip(prior, match)) else 0


def check_portrait(images, seg, source, fps, references, permissions):
    if (not isinstance(seg,dict) or seg.get('visual_only') is not False
        or not (seg.get('speaker_units') or seg.get('text'))
        or any(seg.get(k) for k in ('first_frame_enabled','last_frame_enabled','authored_shot_windows',
                                    'check_cut_only','continuation','raw_passthrough','internal_split_origin'))
        or type(seg.get('shot')) is not int or seg['shot']<0):
        return images,0
    parts=re.split(r'(?im)^\s*\[Shot\s+(\d+)\]',source)
    blocks=[parts[i+1] for i in range(1,len(parts),2) if int(parts[i])==seg['shot']+1]
    if len(blocks)!=1 or any(permissions(source,seg).values()):return images,0
    body=re.sub(r'<d>.*?</d>','',blocks[0],flags=re.I|re.S)
    slots=set(re.findall(r'<Picture\s+([1-9])>',body,re.I))
    if len(slots)!=1 or re.search(r'flash frame|montage|freeze.frame|snap zoom|whip pan|闪回|快闪|急推|定格|插画|证书',parts[0],re.I):
        return images,0
    current_slot = slots.pop()
    order = [int(n) for n in parts[1::2]]
    if seg['shot'] > 0 and order == list(range(1, len(order)+1)):
        prev = [parts[i+1] for i in range(1,len(parts),2) if int(parts[i]) == seg['shot']]
        if len(prev) == 1 and not any(permissions(source, dict(seg, shot=seg['shot']-1)).values()):
            before = re.sub(r'<d>.*?</d>', '', prev[0], flags=re.I|re.S)
            # Single-frame and in-shot edits require explicit, unambiguous
            # identity metadata and both original image slots in this segment.
            identities=seg.get('identity_subjects')
            roles=seg.get('subject_roles')
            original=seg.get('original_slots')
            previous_slots=set(re.findall(r'<Picture\s+([1-9])>',before,re.I))
            identified=(isinstance(identities,list) and len(identities)==1
                and identities==seg.get('declared_subjects') and isinstance(roles,dict)
                and roles.get(str(identities[0]))=='person' and isinstance(original,list)
                and len(previous_slots)==1 and int(next(iter(previous_slots))) in original
                and int(current_slot) in original)
            n = previous_portrait_prefix(images, fps, before, body, references, current_slot) if len(images)>=fps else 0
            if n>=2 or (n==1 and identified):
                return torch.cat((images[n:n+1].expand(n,-1,-1,-1),images[n:])), n
            # A brief return to the previous portrait requires two edges,
            # similar surrounding frames and an independently confirmed crop.
            if (identified and len(images) >= fps and images.ndim == 4 and
                not re.search(r'insert|cutaway|flash|transition|zoom|\bpush[- ]in\b|certificate|illustration|首帧|尾帧|证书|插画|快推|推近|闪回|切回|转场', body, re.I)):
                small=F.interpolate(images[..., :3].permute(0,3,1,2),size=(28,16),mode="area").mean(1).float().cpu()
                d=small.diff(dim=0).abs().mean((1,2))
                edges=(d>.16).nonzero().flatten().tolist()
                if len(edges)==2:
                    a,b=[i+1 for i in edges]
                    if (a>=4 and b+5<=len(images) and 1<=b-a<=round(.13*fps)
                        and (small[a-1]-small[b]).abs().mean()<.06
                        and d[a-4:a-1].max()<.055 and d[b:b+3].max()<.055):
                        # Reuse the same ref matching and authored-cut exclusions.
                        n=previous_portrait_prefix(images[a:],fps,before,body,references,current_slot)
                        if n==b-a:
                            out=images.clone()
                            for j in range(a,b):
                                out[j]=images[a-1 if j-a<b-j-1 else b]
                            return out,n
    return repair(images,references.get('ref_'+current_slot),body,fps)
