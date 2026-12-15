import re
import torch
from .spoken_reference_guard import permitted_slots,matched_frames,probe
from .middle import LOCK,lock_scope,PROTECTED

def ending(v,left,right,text,refs,*,face_prefix=False,native=None,silent=False):
    """24fps, opt-in, full reference image between two otherwise stable shots."""
    if len(v)!=24 or not refs or not isinstance(text,str) or len(text)>64000:return []
    raw=re.sub(r'<d>[^<>]*</d>','',text,flags=re.I)
    if re.search(r'</?d>',raw,re.I):return []
    parts=re.split(r'(?im)^\s*\[Shot\s+(\d+)\]',raw)
    if [int(x) for x in parts[1::2]]!=list(range(1,len(parts)//2+1)):return []
    j=left.get('shot')
    if type(j)!=int or j<0 or right.get('shot')!=j+1 or j+1>=len(parts)//2:return []
    if not parts[2*j+2].strip() or not parts[2*j+4].strip():return []
    for row in (left,right):
        if silent:
            from .spare import eligible
            if not eligible(row,text,False,False):return []
        elif row.get('visual_only') is not False or not row.get('text') or any(row.get(k) for k in PROTECTED):return []
        if any(row.get(k) is not None for k in ('authored_start','authored_end')):return []
        if any(permitted_slots(text,row).values()):return []
    if face_prefix:
        # A direct cut into a new hand detail does not authorize a reference still
        # in the outgoing shot. All other locked subjects and effects remain.
        i=2*j+4
        parts[i]=re.sub(r'(?im)^[ \t]*jump[- ]cut to (?=(?:a |the )?(?:separately prepared |new )?(?:[a-z-]+ ){0,3}(?:surface|counter|table|hands|basin|bowl|worktop|sink)\b)', '',parts[i],count=1)
        parts[i]=re.sub(r'(?i)\bno before-and-after (?:[a-z-]+ ){0,3}comparison (?:appears|is shown)\.', '',parts[i])
    body=lock_scope('\n'.join((parts[0],parts[2*j+2],parts[2*j+4])))
    if LOCK.search(body) or re.search(r'(?i)授权|关键|切回|照片|原图|展示图|插图|展示页|海报|封面|片尾|片头|快推|上摇|瞬间|卡片|图卡|定帧|切至|切到|字幕页|叠加|渐变|photo|hold on|still (?:image|picture)|display|show (?:the )?<?picture|title|frame grab|end card|opening card|logo card|diploma|artwork|fast (?:pan|push)|quick push|急推|特写|intentional|scene change|jump cut',body):return []
    requested_image=r'(?i)(?:show|retain|keep|preserve|hold|match|reproduce|end (?:on|with)|return to|use|recreate|include|finish on|as in|exactly like|identical to|unchanged|full[- ]screen)[^.\n]{0,72}(?:reference|picture|image|still|packshot|card|slide|asset)|(?:reference|image|picture|still|packshot|asset)[^.\n]{0,60}(?:unmodified|unaltered|unchanged|exactly|as is|appear|shown|remains|on screen)|(?:保留|停留|复现|展示|显示|使用|复刻|还原|保持|照搬|结束于|对照|切换|呈现|回到|最后|全屏|结束时)[^。\n]{0,38}(?:图|素材|画面|卡片)|(?:图|素材)[^。\n]{0,32}(?:原样|不变|停留|展示|出现|收尾|直接使用)'
    if silent:
        body=re.sub(r'(?im)^(<Picture [1-9]>:[^\n.]{0,48})\bappearance reference\b',r'\1visual reference',body)
    if re.search(requested_image,body):return []
    if not torch.isfinite(v).all() or v.min()<0 or v.max()>1:return []
    d=v.diff(dim=0).abs().mean((1,2,3))
    edges=(d>.18).nonzero().flatten().tolist()
    if len(edges)!=2 or edges[1]!=11:return []
    a=edges[0]+1
    if not 8<=a<=10 or d[a:11].max()>.018:return []
    motion=float(d[a-5:a-1].max())
    if motion>.09 or d[12:16].max()>.095:return []
    if float((v[a-1]-v[12]).abs().mean())<.12:return []
    whole=probe(v)
    hits=0
    for ref in refs.values():
        if not isinstance(ref,torch.Tensor) or ref.ndim!=4 or len(ref)!=1 or ref.shape[-1]!=3:continue
        stretch=abs(ref.shape[1]/ref.shape[2]-v.shape[1]/v.shape[2])>.04
        pixels=ref.detach()
        if motion>.045 or stretch:
            if min(pixels.shape[1:3])<min(v.shape[1:3]):continue
            if stretch:
                if not face_prefix or native is None or max(native)>4096:continue
                if (whole[a:12]-probe(pixels)).abs().mean()>.04:continue
                pixels=torch.nn.functional.interpolate(pixels.movedim(-1,1),size=native,mode='area').movedim(1,-1)
            pixels=torch.nn.functional.interpolate(pixels.movedim(-1,1),size=v.shape[1:3],mode='area').movedim(1,-1).cpu()
            if (pixels-v[a:12]).abs().mean()>.006:continue
        thumb=probe(pixels).cpu()
        if not torch.isfinite(thumb).all():continue
        match=matched_frames(whole,[thumb[0]],strict=True).nonzero().flatten().tolist()
        if match==list(range(a,12)) and (whole[a:12]-thumb).abs().mean()<(.006 if motion>.045 else .026):hits+=1
    return list(range(a,12)) if hits==1 else []






def speech_risk(images,n,packed):
    from .hand_opening import boxes
    frames=images[-(4*n+1):-n]
    if len(frames)!=3*n+1:return True
    frames=frames.float()
    if packed:frames=frames/255
    h,w=frames.shape[1:3]
    scale=min(304/max(h,w),1)
    preview=torch.nn.functional.interpolate(frames.movedim(-1,1),size=(round(h*scale),round(w*scale)),mode='area').movedim(1,-1)
    found=boxes(preview.detach().cpu().numpy())
    if len(found)!=len(frames):return True
    if any(abs(x-u)+abs(y-v)+abs(w-s)<.55*max(w,s)
               for a,b in zip(found,found[1:]) for x,y,w in a for u,v,s in b):return True
    try:
        return peripheral_risk(preview.detach().cpu().numpy())
    except Exception:
        return True

def peripheral_risk(frames):
    """Extra veto for the tail retime only. Never used to select frames for removal."""
    import cv2
    import numpy as np
    from pathlib import Path
    if len(frames)<2 or not np.isfinite(frames).all():return True
    gray=[cv2.cvtColor(np.uint8(x*255+.5),cv2.COLOR_RGB2GRAY) for x in (frames[0],frames[len(frames)//2],frames[-1])]
    side=max(20,round(.20*min(gray[0].shape)))
    for kind in ('frontalface_default','profileface'):
        xml=Path(cv2.data.haarcascades,'haarcascade_'+kind+'.xml')
        store=cv2.FileStorage(xml.read_text('utf8'),cv2.FILE_STORAGE_READ|cv2.FILE_STORAGE_MEMORY)
        detector=cv2.CascadeClassifier()
        if not detector.read(store.getFirstTopLevelNode()):return True
        store.release()
        for flip in range(2 if kind=='profileface' else 1):
            prev=[]
            for frame in gray:
                v=cv2.flip(frame,1) if flip else frame
                now=[(int(x),int(y),int(w)) for x,y,w,h in detector.detectMultiScale(v,1.10,7,minSize=(side,side))]
                if any(abs(x-u)+abs(y-v)+abs(w-s)<.55*max(w,s)
                       for x,y,w in now for u,v,s in prev):return True
                prev=now
    return False



def visible_role(text, shot):
    """Do not retime an explicitly visible speaker. Ignore words spoken in dialogue."""
    clean=re.sub(r'(?is)<d>[^<>]*</d>','',text)
    seq=re.split(r'(?im)^\s*\[Shot\s+(\d+)\]',clean)
    if re.search(r'(?i)</?d>',clean) or type(shot)!=int or not 0<=shot<len(seq)//2:return True
    if [int(x) for x in seq[1::2]]!=list(range(1,len(seq)//2+1)):return True
    body=seq[2*shot+2]
    # Only scope a spoken-role veto to the outgoing shot. Never infer lip motion
    # from product faces, dialogue contents or the next shot's narrator.
    speaking=re.search(r'(?i)\b(?:speaks?|says?|talks?|asks?|replies|answers?|speaking|talking|singing|sings?)\b|开口|口播|说话|回答|对白|说[道出]',body)
    framed=re.search(
        r'(?i)\b(?:from (?:the )?(?:knees?|hips?|waist|chest|shoulders?|neck) up|'
        r'(?:waist|chest|shoulders?|knees?)[ -]up|head[ -]and[ -]shoulders|'
        r'(?:full|upper)[ -]body (?:shot|view) of (?:the )?(?:woman|man|speaker|host|presenter|person|<Subject \d+>)|'
        r'(?:her|his|their|the (?:host|speaker|presenter).s) (?:face|mouth|lips?|jaw|chin)\b|'
        r'(?:half|partly|partially)[ -]visible (?:face|mouth|lips?)\b|(?:face|mouth|lips?) (?:is |are )?(?:partially |partly |half )?(?:cropped|obscured|visible))'
        r'|人物半身|人物全身|胸部以上|上半身入镜|半张脸|侧脸|侧颜|嘴部特写|人物正面|露出下巴',body)
    if speaking and framed:
        absent=re.search(r'(?i)\b(?:her|his|their) face (?:is |remains )?(?:not in the frame|out of frame)|不露脸|仅双手入镜',body)
        if not absent or not re.search(r'(?i)hands? (?:only|fill the frame)|只拍手|仅双手入镜',body):return True
    return bool(re.search(
        r'(?i)\b(?:lip[- ]?sync(?:ed|ing)?|talking head|visible speaker|on[- ]camera (?:speaker|dialogue|host|presenter)|'
        r'(?:speaks?|talks?|addresses|looks?) (?:directly )?(?:to |at |into )?(?:the )?(?:camera|lens)|'
        r'(?:mouth|lips?) (?:moves?|open|opens|moving)|(?:face|mouth|lips?) (?:remains? |is |are )?visible|'
        r'(?:close[- ]?up|profile|side view) of (?:his |her |the )?face)\b|对镜口播|对着镜头说|出镜口播|正脸出镜|嘴型同步|口型同步|口唇同步|开口说|直视镜头',body))
