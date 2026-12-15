import cv2, numpy as np, math, torch, re
from pathlib import Path

def geom(a,b):
 a,b=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in (a,b)]
 sift=cv2.SIFT_create(nfeatures=700,contrastThreshold=.015)
 q,x=sift.detectAndCompute(a,None);r,y=sift.detectAndCompute(b,None)
 if min(len(q),len(r))<6:return {}
 pairs=cv2.BFMatcher().knnMatch(x,y,k=2)
 hits=[i for i,j in pairs if i.distance<.79*j.distance]
 if len(hits)<5:return {}
 u,v=[np.float32(t) for t in ([q[h.queryIdx].pt for h in hits],[r[h.trainIdx].pt for h in hits])]
 m,ok=cv2.estimateAffinePartial2D(u,v,method=cv2.RANSAC,ransacReprojThreshold=3)
 if m is None:return {}
 ok=ok.ravel().astype(bool);scale=np.linalg.norm(m[0,:2])
 warp=cv2.warpAffine(a,m,(a.shape[1],a.shape[0]))
 mask=cv2.warpAffine(np.ones_like(a),m,(a.shape[1],a.shape[0]))==1
 if mask.sum()<a.size*.08 or warp[mask].std()<2 or b[mask].std()<2:return {}
 return dict(zoom=round(float(scale),3),angle=round(math.degrees(math.atan2(m[1,0],m[0,0])),1),inliers=int(ok.sum()),fraction=round(ok.mean(),3),corr=round(np.corrcoef(warp[mask],b[mask])[0,1],3),coverage=round(mask.mean(),3))
def face(x):
 y=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
 fs=cv2.FileStorage(Path(cv2.data.haarcascades+'haarcascade_frontalface_default.xml').read_text('utf8'),cv2.FILE_STORAGE_READ|cv2.FILE_STORAGE_MEMORY)
 ff=cv2.CascadeClassifier()
 if not ff.read(fs.getFirstTopLevelNode()):return []
 boxes=ff.detectMultiScale(y,1.08,6,minSize=(40,40))
 return [list(map(int,b))for b in boxes]

def evaluate(frames,body,*,fps=24,protected=False,seam=None,next_body=""):
 if protected or fps!=24 or len(frames)<24 or not body:return []
 if seam is not None and (not next_body or not re.search(r"(?i)cut to|切到",next_body)):return []
 if re.search(r'(?i)zoom|snap|whip|rapid|sudden|smash|montage|flash|cutaway|insert|freeze|portrait|certificate|illustration|first.frame|last.frame|extreme|jump.cut|close.up|首帧|尾帧|闪回|转场|快切|特写|甩镜|急推|快速|定格|插画|证书',body):return []
 if not re.search(r'(?i)fixed camera|locked.off|framing stays stable|pushes in slowly|slow push|固定机位|缓慢推近',body):return []
 d=np.array([np.abs(cv2.resize(a,(48,72),interpolation=cv2.INTER_AREA).astype(float)-cv2.resize(b,(48,72),interpolation=cv2.INTER_AREA)).mean()/255 for a,b in zip(frames,frames[1:])])
 jumps=(np.where(d>.115)[0]+1).tolist()
 if not jumps or len(jumps)>6:return []
 result=[]
 for a in jumps:
  if a<6 or max(d[a-6:a-1])>.05:continue
  b=next((k for k in jumps if k>a),len(frames))
  if not 2<=b-a<=4 or max(d[a:b-1])>.035:continue
  if b<len(frames) and (len(frames)-b<5 or max(d[b:b+4])>.05):continue
  pair=geom(frames[a-1],frames[a])
  def ok(t):return t and t['inliers']>=10 and t['fraction']>=.18 and abs(t['angle'])<5 and t['corr']>.8 and 1.75<t['zoom']<4
  if not ok(pair):continue
  last=geom(frames[a-1],frames[b-1])
  if not last or last['inliers']<10 or last['corr']<.80 or abs(last['angle'])>=5 or abs(last['zoom']/pair['zoom']-1)>.08:continue
  if seam is not None:
   if a!=seam or b+5>len(frames):continue
   if not face(frames[a-1]):continue
   if geom(frames[a-1],frames[b]).get('corr',0)>.65:continue
  elif b<len(frames):
   back=geom(frames[a-1],frames[b])
   if not back or back['corr']<.9 or not .94<back['zoom']<1.06 or back['inliers']<20:continue
  result.append((a,b,pair))
 return result


def normalize(t):
 h,w=t.shape[1:3]
 ratio=min(608/max(h,w),336/min(h,w),1)
 wh=round(w*ratio),round(h*ratio)
 return np.stack([cv2.resize(x,wh,interpolation=cv2.INTER_AREA) for x in t[...,:3].detach().mul(255).round().clamp(0,255).byte().cpu().numpy()])
def route(images,a,row,script,prior,report,motion=False):
 if len(a)<24 or row.get("fps",24)!=24 or row.get("raw_passthrough"):return images,None
 shot=row.get("shot")
 if type(shot)!=int or shot<0:return images,None
 blocks=re.split(r"(?im)^\s*\[Shot\s+(\d+)\]",script)
 if list(map(int,blocks[1::2]))!=list(range(1,1+len(blocks)//2)) or shot>=len(blocks)//2:return images,None
 body=re.sub(r"(?is)<d>.*?</d>","",blocks[2*shot+2])
 if re.search(r"(?i)zoom|snap|whip|rapid|sudden|montage|flash|insert|freeze|certificate|illustration|first.frame|last.frame|fast push|punch.in|smash|abrupt|quick push|extreme|jump.cut|close.?up|cutaway|dissolve|fade|(?<!post-)transition|快推|骤然|突然放大|授权|指定开场|保留开头|do not cut|no cut to|首帧|尾帧|闪回|转场|快切|特写|甩镜|急推|快速|定格|插画|证书|不要切到|不切到",blocks[0]+" "+body):return images,None
 tail=None
 if re.search(r'(?i)fixed camera|locked.off|framing stays stable|pushes in slowly|slow push|固定机位|缓慢推近',body):
  tail=(shot,body,normalize(images[-12:]))
 if prior is None or prior[0]+1!=shot or not re.search(r'(?i)^\s*(?:a\s+)?(?:cut to|切到)',body):return images,tail
 if float(a[:6].diff(dim=0).abs().mean((1,2,3)).max())<.09:return images,tail
 x=np.concatenate([prior[2],normalize(images[:12])])
 hits=evaluate(x,prior[1],seam=12,next_body=body)
 if len(hits)!=1:return images,tail
 _,b,proof=hits[0]
 k=b-12
 sample=images[k:k+12]
 d=sample.float().diff(dim=0).abs().mean((1,2,3))
 if float(d.max())>.05 or float(d.min())<.0001:return images,tail
 if motion:
  from .smooth import smooth
  result=smooth(sample,k)
  if result is not None:
   frames,index,metrics=result
   out=images.clone()
   out[:len(index)]=frames
   report["rebound"]={"count":k,"source":index,"zoom":float(proof["zoom"]),"motion":metrics}
   return out,tail
 idx=torch.linspace(k,k+11,12+k,device=images.device).round().long()
 out=images.clone()
 out[:12+k]=images.index_select(0,idx)
 report["rebound"]={"count":k,"source":idx.tolist(),"zoom":float(proof["zoom"])}
 return out,tail
