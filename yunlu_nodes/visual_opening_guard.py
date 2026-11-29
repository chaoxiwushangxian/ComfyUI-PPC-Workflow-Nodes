"""Fixed ComfyUI node for an unintended short still at the head of a visual-only segment."""
import json
import re
import torch
import torch.nn.functional as F

DIRECTED_CHANGE = re.compile(r"\b(?:jump cut|hard cut|cut to|smash cut|flashback|flash frame|strobe|montage|fade[- ]?in|crossfade|freeze[- ]?frame|timelapse)\b|闪白|闪黑|闪回|快切|硬切到|蒙太奇|淡入|渐亮|定格|首帧锁定", re.I)

def silent_single_take(segment):
    if not isinstance(segment,dict) or segment.get("visual_only") is not True:
        return False
    if not all(k in segment for k in ("speaker_units","text","source_blocks","guide_enabled","continuation")):
        return False
    if any(segment.get(k) for k in ("speaker_units","text","source_blocks","guide_enabled","continuation","raw_passthrough","first_frame_enabled")):
        return False
    if not segment.get("original_slots"):
        return False
    prompt=segment.get("prompt","")
    if not isinstance(prompt,str) or not prompt or re.search(r"<d\b",prompt,re.I):
        return False
    # The global brief may describe cuts in other shots. Only inspect the active shot.
    shots=re.split(r"\[Shot\s+\d+\]",prompt,flags=re.I)
    if len(shots)!=2:
        return False
    body=re.split(r"overall_soundscape:|Follow the chosen total duration",shots[-1],maxsplit=1,flags=re.I)[0]
    return bool(body.strip()) and not DIRECTED_CHANGE.search(body) and len(re.findall(r"\bBeat\s+\d+",body,re.I))<=1

def prefix_length(images, segment, fps):
    if not silent_single_take(segment) or len(images)<12 or not 8<=fps<=120:
        return 0
    limit=min(round(fps*0.25),len(images)//4)
    following=max(3,round(fps/6))
    # Copy only the tiny probe to CPU. Full-resolution frames stay on their source device.
    small=F.interpolate(images[:limit+following+1].permute(0,3,1,2),size=(48,48),mode="area").detach().cpu().float()
    delta=(small[1:]-small[:-1]).abs().mean(dim=(1,2,3))
    for k in range(1,limit+1):
        jump=delta[k-1].item()
        if jump<0.13 or (k>1 and delta[:k-1].max().item()>0.035):
            continue
        if delta[k:k+following].max().item()>min(0.08,jump/3):
            continue
        before,after=small[k-1],small[k]
        # Reject fades, exposure changes and camera flashes preserving spatial structure.
        x=before-before.mean(dim=(1,2),keepdim=True)
        y=after-after.mean(dim=(1,2),keepdim=True)
        if min(x.square().mean().item(),y.square().mean().item())<0.002:
            continue
        similarity=(x*y).sum()/(x.norm()*y.norm()).clamp_min(1e-8)
        if similarity.item()>0.83:
            continue
        return k
    return 0

class PPCVisualOnlyOpeningGuard:
    CATEGORY="PPC/Shot isolation"
    FUNCTION="apply"
    RETURN_TYPES=("IMAGE","INT")
    RETURN_NAMES=("images","removed_prefix_frames")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"segment_json":("STRING",{"forceInput":True}),"fps":("FLOAT",{"default":24.0,"min":8.0,"max":120.0})}}
    def apply(self,images,segment_json,fps):
        try:
            segment=json.loads(segment_json)
        except (ValueError,TypeError):
            return images,0
        k=prefix_length(images,segment,fps)
        if not k:return images,0
        # Retime valid visual frames within this one shot. Sound and shot boundary are untouched.
        indices=torch.linspace(k,len(images)-1,len(images),device="cpu").round().long()
        return images.cpu().index_select(0,indices),k

NODE_CLASS_MAPPINGS={"PPCVisualOnlyOpeningGuard":PPCVisualOnlyOpeningGuard}
