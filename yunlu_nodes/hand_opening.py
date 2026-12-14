"""Detect a short, unrequested presenter at a spoken hand-detail boundary."""
import re
from pathlib import Path

def scope(row,source):
    if row.get('visual_only') is not False or not row.get('text') or not row.get('output_start'):return False
    if any(row.get(k) for k in ('carry_image','first_frame_enabled','last_frame_enabled','continuation','guide_enabled','raw_passthrough','authored_shot_windows','check_cut_only','boundary_image_inherit','internal_split_origin')):return False
    if list((row.get('subject_roles') or {}).values()).count('person')!=1:return False
    raw=re.sub(r'(?is)<d>.*?</d>','',source)
    raw=re.sub(r"(?i)\bno transition effects\b(?=\s*[.,;])","",raw)
    parts=re.split(r'(?im)^\s*\[Shot\s+(\d+)\]\s*',raw)
    k=row.get('shot')
    if type(k)!=int or not 0<k<len(parts)//2 or [int(t)for t in parts[1::2]]!=list(range(1,len(parts)//2+1)):return False
    body=parts[2*k+2].strip()
    header=body.splitlines()[0] if body else ''
    if not (re.match(r'(?i)(?:extreme )?close[- ]?up\b|(?:近景|特写)',header)
            and re.search(r'(?i)\b(?:both hands|hands only|two hands|fingers|palms)\b|双手|手部',header)
            and re.search(r'(?i)fixed camera|locked[- ]off|static camera|固定机位|固定镜头',body)):return False
    if re.search(r'(?i)\b(?:flash\w*|portrait|montage|insert|snap zoom|whip pan|zoom|push[- ]?in|pull[- ]?back|cutaway|transition|dissolve|fade|certificate|illustration|freeze|strobe|first frame|last frame|opening frame|photo(?:graph)?|poster|screen recording|mirror|split screen)\b|首帧|尾帧|插画|证书|快闪|闪回|转场|照片|海报|画中画|推近|定格|授权|播放器',parts[0]+'\n'+parts[2*k]+'\n'+body):return False
    if re.search(r"(?i)\b(?:on[- ]camera|eyes|lips|headshot|selfie|talking head|smiles?|looks? (?:at|into)|lip[- ]sync|face of (?:the )?(?:woman|man|person|presenter)|(?:her|his|their|human|presenter.s|woman.s|man.s) face|face (?:appears|visible|in frame)|begins? with|starts? with)\b|露脸|正脸|面部|脸部|对镜|嘴型|口型|出镜",body):return False
    return True

def boxes(frames):
    import cv2
    import numpy as np
    xml=Path(cv2.data.haarcascades,'haarcascade_frontalface_default.xml')
    store=cv2.FileStorage(xml.read_text('utf8'),cv2.FILE_STORAGE_READ|cv2.FILE_STORAGE_MEMORY)
    detector=cv2.CascadeClassifier()
    if not detector.read(store.getFirstTopLevelNode()):return []
    out=[]
    for frame in frames:
        img=cv2.cvtColor(np.uint8(frame*255+.5),cv2.COLOR_RGB2GRAY)
        h,w=img.shape
        bw=min(h,w)
        out.append([(int(x),int(y),int(a)) for x,y,a,b in detector.detectMultiScale(img,1.08,6,minSize=(int(.19*bw),)*2)
                    if .22*w<x+a/2<.78*w and .12*h<y+b/2<.55*h and .20*bw<a<.60*bw])
    return out

def detect(a,row,text,prior):
    if prior is None or len(a)<24 or len(prior)!=24 or not scope(row,text):return 0
    import torch
    frames=prior[11:22,:,:,:3]
    if not torch.isfinite(frames).all() or frames.min()<0 or frames.max()>1:return 0
    diff=frames.diff(dim=0).abs().mean((1,2,3)).tolist()
    peaks=[i for i,d in enumerate(diff) if d>.16]
    if len(peaks)!=2 or peaks[0]!=0 or peaks[1] not in (2,3,4):return 0
    n=peaks[1]
    if max(diff[1:n])>.042 or max(diff[n+1:])>.10:return 0
    if not torch.equal(a[:10,:,:,:3],frames[1:]):return 0
    rects=boxes(frames.numpy())
    if len(rects)!=11 or rects[0] or any(rects[n+1:]) or any(len(r)!=1 for r in rects[1:n+1]):return 0
    x,y,size=rects[1][0]
    if any(max(abs(i-x),abs(j-y),abs(s-size))>.22*size for [(i,j,s)] in rects[2:n+1]):return 0
    return n
