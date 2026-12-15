"""Find a verified stretch away from a fast exit. Only for already-confirmed tail contamination."""
import re
import numpy as np
import torch
from .motion import pair,mae

def unlinked(text,shot):
    from .ending import visible_role
    from .middle import LOCK,lock_scope
    if visible_role(text,shot) or re.search(r'(?i)</?d>|<Audio |<Video |伴奏|音乐|节拍|旁白|人声|水声|声音同步|拍手|啪|(?:sound|audio) effects?|sound of|music|voice|narration|ambience|ambiance|rustle|trickle|dialogue|timing|synchron|不静音|不允许无声|not silent|not mute|not completely silent|no silent footage|never silent|do not mute|不要无声|并非无声|不完全无声|水流声|脚步声|声响|碰杯|音轨|rhythm|chime|foley|splash|sfx|noise|soundtrack|whisper|audible',text):return False
    seq=re.split(r'(?im)^\s*\[Shot\s+\d+\]',re.sub(r'(?is)<d>[^<>]*</d>','',text))
    body=seq[shot+1]
    context=lock_scope(seq[0]+'\n'+body)
    # Require explicit permission to treat time as free. Default is unchanged.
    if LOCK.search(context) or re.search(r'(?i)\b(?:tap|taps|clink|beat|beats|sync|timed|impact|exactly|speaker|lips?|hits?|click|knock|pause|seconds?|fps|frames?|foley|cue|drop|snap|while|simultaneous|as she|as he)\b|落地|轻响|同步|口型|口播|敲击|卡点|碰撞|拟音|同时|停顿|秒|帧|音效|开口|说话',context):return False
    return bool(re.search(r'(?i)\b(?:hands only|object only|product only|no people)\b|只拍双手|仅拍商品|无人出镜',body) and
                re.search(r'(?i)\b(?:silent footage|no audio|mute video|no sound)\b|完全无声|不含任何声音|全程无声',body))

def stretch(v,n):
    import cv2
    if n not in (2,3,4) or len(v)<5*n+1:return None
    # v in reverse order. Only original, uncontaminated frames enter the search.
    original=v[n:min(64,len(v))].detach().cpu().float()
    if not torch.isfinite(original).all() or original.min()<0 or original.max()>1:return None
    src=original.mul(255).round().byte().numpy()
    d=np.array([mae(a,b)for a,b in zip(src,src[1:])])
    width=2*n
    choices=[]
    for k in range(1,len(d)-width):
        steps=d[k:k+width]
        if d[:k+width+1].max()>30 or min(steps)<.6 or max(steps)>10 or max(steps)>2.75*np.median(steps):continue
        choices.append((np.mean(steps)+.08*k,k))
    tested={}
    for _,k in sorted(choices)[:3]:
        fragment=src[k:k+width+1]
        ok=True
        for j in range(k+1,k+width):
            if j not in tested:
                a,x,b=src[j-1:j+2]
                y=pair(a,b)(.5)
                size=max(10,round(min(x.shape[:2])*.05))
                peak=cv2.blur(cv2.absdiff(y,x).max(2).astype('f'),(size,size)).max()
                tested[j]=peak<85 and mae(y,x)<min(11,.99*min(d[j-1],d[j]))
            if not tested[j]:ok=False;break
        if not ok:continue
        out=[]
        for j in range(3*n):
            i,r=divmod(2*j,3)
            a,b=fragment[i:i+2]
            out.append(a if not r else pair(a,b)(r/3))
        steps=[mae(a,b) for a,b in zip(out,out[1:]+[fragment[-1]])]
        ref=np.median(d[k:k+width])
        if min(steps)<.15*ref or max(steps)>1.7*ref:continue
        result=torch.cat((v[n:n+k],torch.from_numpy(np.stack(out)).to(v).div_(255)))
        return result,dict(offset=k,interpolated=2*n,shift=n,tests=width-1)
    return None


def eligible(row,text,insert,clock_shift):
    from .middle import PROTECTED
    if clock_shift or insert or row.get('visual_only') is not True or row.get('text')!='':return False
    if row.get('source_blocks')!=[] or row.get('speaker_units')!=[]:return False
    if any(row.get(k) for k in PROTECTED):return False
    if any(row.get(k) is not None for k in ('authored_start','authored_end')):return False
    if not isinstance(text,str) or len(text)>24000:return False
    if re.search(r'(?i)overall_soundscape:',text):
        tail=re.split(r'(?i)overall_soundscape:',text,1)[1].strip()
        if not re.fullmatch(r'(?i)(?:no audio|no sound|silence|silent|完全无声|静音)[.!。！]?',tail):return False
    return unlinked(text,row.get('shot'))
