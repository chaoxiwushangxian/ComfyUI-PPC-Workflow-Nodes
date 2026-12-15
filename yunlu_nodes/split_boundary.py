import re,torch,numpy as np
from .hand_opening import scope,boxes
from .motion import mae,pair
from .middle import LOCK,PROTECTED,lock_scope
def permitted(l,r,s):
 if r.get('shot')!=l.get('shot',-2)+1 or not scope(r,s):return False
 for row in (l,r):
  if row.get('visual_only') is not False or not row.get('text') or any(row.get(k) for k in PROTECTED):return False
  if any(row.get(k)!=None for k in ('authored_start','authored_end')):return False
  if list((row.get('subject_roles') or {}).values()).count('person')!=1:return False
 seq=re.split(r'(?im)^\s*\[Shot\s+\d+\]',re.sub(r'(?is)<d>[^<>]*</d>','',s))
 if len(seq)<=r['shot']+1:return False
 prev=seq[r['shot']]
 context=lock_scope('\n'.join((seq[0],prev,seq[r['shot']+1])))
 if LOCK.search(context) or re.search(r'(?i)人物入画|抬头|切回|背景人物|路人|故意|快速|穿插|guest|crowd|intercut|intentional|cut back|presenter appears|camera pans|eyes|headshot|talking head|lip sync|looks at|person enters|face enters|turns to camera|passerby|face (?:appears|becomes visible|is visible|returns)|reveal|cut to|shows? (?:her|his|their) face|tilt up|portrait|面部|脸部|露脸|人像|转头|转身|对镜|剪入|闪现',context):return False
 return bool(re.search(r'(?i)close[- ]?up|特写|近景',prev) and re.search(r'(?i)fixed camera|locked[- ]off|固定机位',prev) and re.search(r'(?i)hands only|face is not in the frame|face remains out of frame|只拍双手|不露脸',prev))
def split(x):
 if len(x)!=24 or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:return
 diff=x.diff(dim=0).abs().mean((1,2,3)).numpy()
 cuts=np.flatnonzero(diff>.16)+1
 if len(cuts)!=2:return
 a,b=map(int,cuts)
 if not 8<=a<12<b<=16 or b-a>5 or max(diff[a:b-1])>.042:return
 if max(diff[a-5:a-1])>.1 or max(diff[b:b+4])>.1:return
 if (x[a-1]-x[b]).abs().mean()<.115:return
 faces=boxes(x[a-3:b+3].numpy())
 if len(faces)!=b-a+6 or any(faces[:3]+faces[-3:]) or not all(len(v)==1 for v in faces[3:-3]):return
 z=np.array([v[0] for v in faces[3:-3]])
 if np.ptp(z,axis=0).max()>.20*z[0,2]:return
 return (12-a,b-12)
def fill(v,n,factor=4):
 if factor not in (3,4):return None,"factor"
 import cv2
 if len(v)<factor*n+1:return None,'short'
 src=v[n:factor*n+1].detach().cpu().float().mul(255).round().byte().numpy()
 d=[mae(x,y) for x,y in zip(src,src[1:])]
 if min(d)<.4 or max(d)>30 or max(d)>3*np.median(d):return None,'cut'
 scores=[]
 for j in {1,len(src)-2}:
  a,x,b=src[j-1:j+2]
  errors=[]
  for pred in (cv2.addWeighted(a,.5,b,.5,0),pair(a,b)(.5)):
   patch=cv2.absdiff(pred,x).max(2).astype('f')
   size=max(10,round(min(x.shape[:2])*.05))
   peak=float(cv2.blur(patch,(size,size)).max())
   errors.append(mae(pred,x) if peak<85 else 999)
  scores.append([*errors,min(mae(a,x),mae(x,b))])
 method=min(range(2),key=lambda i:max(e[i]/e[2] for e in scores))
 if any(e[method]>min(11,.99*e[2])for e in scores):return None,scores
 out=[]
 for i in range(factor*n):
  k,q=divmod(i*(factor-1),factor)
  a,b=src[k:k+2]
  out.append(a if not q else pair(a,b)(q/factor) if method else cv2.addWeighted(a,1-q/factor,b,q/factor,0))
 steps=[mae(a,b)for a,b in zip(out,out[1:]+[src[-1]])]
 if min(steps)<.15*np.median(d) or max(steps)>1.7*np.median(d):return None,'step'
 return torch.from_numpy(np.stack(out)).to(v).div_(255),('linear','flow')[method]
