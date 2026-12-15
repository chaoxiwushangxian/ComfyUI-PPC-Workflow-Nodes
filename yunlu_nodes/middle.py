"""24 fps decoded-shot QA. Positions are zero based, intervals half open."""
import re
import torch
import numpy as np
from .hand_opening import boxes
LOCK = re.compile(r'(?i)首帧|尾帧|关键帧|闪回|快切|闪白|闪黑|快闪|定格|插画|证书|授权|插入|展示照片|转场|叠化|淡出|淡入|渐隐|渐显|空白帧|推近|甩镜|变焦|蒙太奇|灯光闪|频闪|字幕卡|海报|录屏|屏幕|镜子|反射|画中画|分屏|包装人像|(?:first|last|key|opening|closing|final|end)[- ]?frame|flash|freeze|montage|whip|zoom|rapid push|push[- ]?in|pull[- ]?back|strobe|flicker|cutaway|transition|dissolve|fade|time[- ]?lapse|poster|certificate|illustration|portrait|snapshot|screen|mirror|reflection|picture.in.picture|insert|photograph|blackout|title card|smash cut|blink|jump[- ]?cut|cut to|before.and.after|graphic overlay')
PROTECTED=('carry_image','first_frame_enabled','last_frame_enabled','continuation','guide_enabled','raw_passthrough','authored_shot_windows','check_cut_only','boundary_image_inherit','internal_split_origin','authored_insert_enabled','locked_speech_windows','authored_start','authored_end')

def lock_scope(scope):
    # Only erase unambiguous negative clauses for the lock test, never the source.
    scope=re.sub(r'(?i)\bno transition effects(?=\s*(?:[.;\n]|$))','',scope)
    scope=re.sub(r'(?i)\bscreen in (?:that|the reference) image (?:is|are) not used(?=\s*(?:[.;\n]|$))','',scope)
    return scope
def tabletop(body):
    return (re.search(r'(?i)\b(?:tabletop|table top|worktop|countertop)\b',body)
        and re.search(r'(?i)\bboth hands\b',body)
        and re.search(r'(?i)\b(?:cuffs?|wrists?) at the (?:upper|lower|left|right) edge of the frame\b',body)
        and not re.search(r'(?i)\b(?:faces?|heads?|eyes?|mouths?|lips?|portrait|smiles?|looking|presenter|audience|background actors?|picture frame)\b|人脸|头部|嘴|口型|微笑|眼睛|演员',body))

def eligible(row,script,*,exact_static=False):
    if not isinstance(row,dict) or any(row.get(k) for k in PROTECTED):return False
    if any(row.get(k) is not None for k in ('authored_start','authored_end')):return False
    if type(row.get('visual_only'))!=bool or (row['visual_only'] and (row.get('text') or row.get('speaker_units'))):return False
    if not row['visual_only'] and not row.get('text'):return False
    if list((row.get('subject_roles') or {}).values()).count('person')>1:return False
    s=re.sub(r'(?is)<d>[^<>]*</d>','',script)
    if re.search(r'</?d>',s,re.I):return False
    seq=re.split(r'(?im)^\s*\[Shot\s+(\d+)\]\s*',s)
    k=row.get('shot')
    if type(k)!=int or not 0<=k<len(seq)//2 or [int(i)for i in seq[1::2]]!=list(range(1,len(seq)//2+1)):return False
    body=seq[2*k+2].strip()
    scope='\n'.join([seq[0],body,seq[2*k] if k else '',seq[2*k+4] if 2*k+4<len(seq) else ''])
    if re.search(r'(?i)\b(?:blink|fast cut|rapid cut|intercut|black frame|white frame|scene change|photographs?|flashlight|intentional|guest|crowd|person enters|passerby|passersby|background people|face printed|label with a face)\b|刻意|故意|白帧|黑帧|纯黑|纯白|穿插|人物入画|人像|背景人物|路人|突然出现',scope):return False
    if exact_static:
        if re.search(r'(?i)\b(?:subtitles?|captions?|titles?|intertitles?|ticker|overlay|watermark|inset|split[- ]screen|stop[- ]motion|cut to|alternating|timecode|loop|advertising card)\b|字幕|标题|定帧|叠字|贴纸|水印|分屏|循环|卡点|跳切|闪现',scope):return False
        if re.search(r'(?i)\b(?:actor|presenter|speaker|man|woman|child|mouth|lips|dancer|host|customer|model|waves?|turns?|enters?|reappears?)\b|演员|主播|主持|顾客|模特|嘴唇|张嘴|入镜|回头|转身|手伸入',body):return False
        scope=re.sub(r'(?i)\boff[- ]screen(?=\s+(?:voiceover|voice-over|narrator|narration)\b)','',scope)
        if re.search(r'(?i)\b(?:flashback|replay|recap|interleave|match cut|split view|return to|alternat\w*|dolly|tracking|moving camera|handheld)\b|回放|回闪|回到|交替|切回|穿插|运镜|跟拍',scope):return False
    if LOCK.search(lock_scope(scope)) or re.search(r'(?i)脸入画|人物出镜|人脸出现|看向镜头|对镜口播|模特入场|抬头|face (?:appears|enters|visible|in frame)|on[- ]camera|talking head|looks? at|lip sync|presenter appears|begins? with|starts? with|cut back|pan to|tilt up|reveal',body):return False
    if exact_static and re.search(r'(?i)\bclose[- ]?up\b|近景|特写',body):
        if (re.search(r'(?i)\bsame angle\b|同一角度',body)
            and re.search(r'(?i)\bno (?:people|persons|humans)\b|无人出镜',seq[0])):return True
    if not re.search(r'(?i)fixed camera|static camera|locked[- ]off|固定镜头|固定机位',body):return False
    if not re.search(r'(?i)close[- ]?up|macro shot|特写|近景',body):return False
    if tabletop(body):return True
    return bool(re.search(r'(?i)hands only|only (?:the |her |his )?(?:hands|product)|no (?:face|people|persons?|human)|face (?:stays |remains )?out of frame|只拍双手|仅拍手部|不露脸|无人出镜|人物不入画|仅展示产品',body))
def small(x):
    if x.ndim!=4 or x.shape[-1]!=3 or min(x.shape[1:3])<48 or not x.is_floating_point():return None
    if max(x.shape[1:3])>304:
        x=torch.nn.functional.interpolate(x.movedim(-1,1),scale_factor=304/max(x.shape[1:3]),mode='area').movedim(1,-1)
    x=x.detach().cpu().float()
    if not torch.isfinite(x).all() or x.min()<0 or x.max()>1:return None
    return x
def inspect(images,row,script,fps=24):
    x=small(images)
    if x is None or not 12<=fps<=60 or len(x)<12:return []
    # Generate findings first. Only a brief, verified interruption within one stable shot is editable.
    v=x[:,::3,::3,:]
    diff=v.diff(dim=0).abs().mean((1,2,3)).numpy()
    # Detect near-uniform frames even when their luma matches the scene.
    texture=v.std(dim=(1,2)).amax(1).numpy()
    flat=texture<.008
    sudden=(flat[1:]!=flat[:-1]) & (np.maximum(texture[1:],texture[:-1])>.060)
    cuts=[0]+(np.where((diff>.145)|sudden)[0]+1).tolist()+[len(x)]
    out=[]
    for a,b in zip(cuts,cuts[1:]):
        n=b-a
        if n>round(fps*.26):continue
        loc='head' if not a else 'tail' if b==len(x) else 'middle'
        before=v[max(0,a-3):a];after=v[b:b+3]
        patch=v[a:b]
        span=float(patch.std())
        kind='black' if patch.max()<.035 else 'white' if patch.min()>.965 else 'flat' if span<.018 or flat[a:b].all() else 'jump'
        result=dict(start=a,end=b,where=loc,reason=kind,action='review')
        out.append(result)
        if len(before)<3 or len(after)<3 or fps!=24 or n>4 or not eligible(row,script):continue
        if a<5 or b+5>len(x) or len(x)!=row.get('keep_count'):continue
        speed=max(diff[a-5:a-1].max(),diff[b:b+4].max())
        gap=float((before[-1]-after[0]).abs().mean())
        span_gap=float((before.mean(0)-after.mean(0)).abs().mean())
        if speed>.046 or gap>.05 or span_gap>.065:
            if kind!='jump' or not tabletop(body_for(row,script)) or n>4:continue
            if speed>.09 or gap>min(.105,2.8*speed) or span_gap>.115:continue
            if min(diff[a-1],diff[b-1])<max(.23,3*speed):continue
            result['bridge_required']=True
        if n>1 and diff[a:b-1].max()>.04:continue
        if kind=='jump' and n>=1:
            try:r=boxes(x[a-2:b+2].numpy())
            except Exception:continue
            if len(r)!=n+4 or any(r[:2]+r[-2:]) or not all(len(i)==1 for i in r[2:-2]):continue
            z=np.array([p[0] for p in r[2:-2]])
            if np.ptp(z,axis=0).max()>.20*z[0,2]:continue
            result['reason']='transient_face'
        elif kind not in ('black','white') or n>2:continue
        result['action']='replace'
    # A burst of multiple insertions may be an intentional montage.
    if len(out)>1 or len(cuts)>4:
        for r in out:r['action']='review'
    return out


def stable(images,preview,row,script,report):
    if not eligible(row,script):return images
    findings=inspect(preview,row,script)
    if not findings:return images
    report["middle"]=findings
    if len(findings)!=1 or findings[0]['action']!='replace':return images
    issue=findings[0]
    a,b=issue['start'],issue['end']
    if issue['reason']=='transient_face' and tabletop(body_for(row,script)):
        try:blocked=region_change(preview,a,b)
        except Exception:blocked=True
        if blocked:
            issue.update(action='review',region_change=True)
            return images
    if unsafe_motion(preview,a,b):
        ok=False
        if issue['reason']=='transient_face' and tabletop(body_for(row,script)):
            try:ok=aligned(preview,a,b)
            except Exception:ok=False
        if ok:issue.update(bridge_required=True,aligned=True)
        else:
            issue.update(action='review',occlusion=True)
            return images
    left=float((preview[a-1]-preview[a-2]).abs().mean())
    right=float((preview[b]-preview[b+1]).abs().mean())
    if max(left,right)>2*max(min(left,right),.5/255):
        issue.update(action='review',speed_change=True)
        return images
    # Local motion may be substantial despite low full-frame mean.
    delta=(preview[a-1].float()-preview[b].float()).abs().amax(-1)
    moving=(delta>.14).float().mean()>.02 or torch.nn.functional.avg_pool2d(delta[None,None],16,8).max()>.30
    moving=moving or issue.get('bridge_required',False)
    if moving:
        try:
            from .bridge import bridge
            fill,quality=bridge(images,a,b)
        except (ImportError,ValueError,RuntimeError) as error:
            fill,quality=None,type(error).__name__
        issue.update(motion=True,quality=quality)
        if fill is None:
            issue.update(action='review')
            return images
    # Preserve every original timestamp and all valid pixels outside the interruption.
    out=images.clone()
    if moving:out[a:b]=fill
    else:
        for i in range(a,b):
            out[i]=torch.lerp(images[a-1],images[b],(i-a+1)/(b-a+1))
    report['fixed'].append([row['segment_index'],a,b,b,issue['reason']])
    return out


def unsafe_motion(v,a,b):
    # A bright tool over a textured object can disappear even if global MAE is low.
    diff=(v[a-1].float()-v[b].float()).abs().amax(-1)
    return float((diff>.31).float().mean())>.07 or float(torch.nn.functional.avg_pool2d(diff[None,None],12,4).max())>.46
def screen(images,preview,row,script,report):
    result=stable(images,preview,row,script,report)
    findings=report.get("middle",[])
    if result is not images or len(findings)!=1:return result
    # Respect safety vetoes from the first reconstruction attempt.
    check=findings[0]
    if any(check.get(key) for key in ('region_change','occlusion','speed_change')):return images
    quality=check.get('quality')
    if isinstance(quality,dict) and quality.get('reject'):return images
    issue=findings[0]
    a,b=issue["start"],issue["end"]
    if issue["where"]!="middle" or issue["reason"] not in ("jump","transient_face") or len(preview)!=row.get("keep_count"):return images
    # Retain burst and montage protection even if only one insertion was short.
    v=preview[:,::3,::3,:]
    cuts=(v.diff(dim=0).abs().mean((1,2,3))>.145).nonzero().flatten().tolist()
    if cuts!=[a-1,b-1]:return images
    if issue['reason']=='transient_face' and tabletop(body_for(row,script)):
        try:blocked=region_change(preview,a,b)
        except Exception:blocked=True
        if blocked:
            issue.update(action='review',region_change=True)
            return images
    if unsafe_motion(preview,a,b):
        ok=False
        if issue['reason']=='transient_face' and tabletop(body_for(row,script)):
            try:ok=aligned(preview,a,b)
            except Exception:ok=False
        if ok:issue.update(bridge_required=True,aligned=True)
        else:
            issue.update(action='review',occlusion=True)
            return images
    try:
        from .extend import align
        fill,status=align(images,preview,a,b)
    except Exception as exc:
        issue["aligned"]=type(exc).__name__
        return images
    issue["aligned"]=status
    if fill is None:return images
    out=images.clone()
    out[a:b]=fill
    issue.update(action='replace',reason='aligned_face')
    report['fixed'].append([row['segment_index'],a,b,b,'aligned_face'])
    return out

def body_for(row,script):
    s=re.sub(r'(?is)<d>[^<>]*</d>','',script)
    return re.split(r'(?im)^\s*\[Shot\s+\d+\]\s*',s)[1+row['shot']]

def aligned(v,a,b):
    import cv2
    u=v[[a-1,b]].detach().float().cpu().mul(255).round().byte().numpy()
    h,w=u.shape[1:3]
    if min(h,w)<64 or max(h,w)>304:return False
    grid=np.indices((h,w),dtype='f')[::-1].transpose(1,2,0).copy()
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in u]
    flow=[dis.calc(gray[k],gray[1-k],None) for k in (0,1)]
    def warp(im,f):return cv2.remap(im,grid+f,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    for k,f in enumerate(flow):
        err=cv2.absdiff(u[k],warp(u[1-k],f)).max(-1).astype('f')
        cycle=np.linalg.norm(f+warp(flow[1-k],f),axis=2)
        if not np.isfinite(cycle).all():return False
        # Reject localized disocclusion even if the global error is low.
        if err.mean()>11 or cv2.blur(err,(12,12)).max()>64:return False
        bad=((err>50)&(cycle>2)).astype('f')
        if cv2.blur(bad,(12,12)).max()>.35:return False
    return True


def region_change(v,a,b):
    import cv2
    u=v[[a-1,b]].detach().float().cpu().mul(255).round().byte().numpy()
    # A patch with little texture appearing/disappearing without a nearby match.
    for i in (0,1):
        f=u[i];other=u[1-i]
        k=np.ones((9,9),np.uint8)
        lo=cv2.erode(f,k)
        hi=cv2.dilate(f,k)
        flat=(hi-lo).max(2)<6
        if not np.any(flat):continue
        delta=cv2.absdiff(f,other).max(2).astype('f')
        possible=flat & (cv2.blur(delta,(9,9))>38)
        if not np.any(possible):continue
        # Flat background revealed by a moving hand can also satisfy this.
        # Check whether a compact island has disappeared on the other side.
        count,labels,stats,_=cv2.connectedComponentsWithStats(flat.astype('uint8'),8)
        for j in np.unique(labels[possible]):
            x,y,w,h,area=stats[j]
            if area>=4 and max(w,h)<=max(32,min(f.shape[:2])//4) and min(w,h)>=2 and area>.35*w*h:
                pad=max(10,4*(b-a))
                roi=other[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
                color=np.median(f[labels==j],axis=0)
                near=(np.abs(roi.astype('f')-color).max(2)<14).astype('f')
                if cv2.blur(near,(7,7)).max()<.78:return True
    return False
