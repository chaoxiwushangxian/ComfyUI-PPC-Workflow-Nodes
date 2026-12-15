import numpy as np
import cv2,torch
def pair(a,b):
 h,w=a.shape[:2]
 def gray(x):return cv2.resize(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(w//2,h//2),interpolation=cv2.INTER_AREA)
 x,y=gray(a),gray(b)
 dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
 f=dis.calc(x,y,None);g=dis.calc(y,x,None)
 grid=np.indices((h,w),dtype='f')[::-1].transpose(1,2,0).copy()
 def warp(im,flow):return cv2.remap(im,flow,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
 def side(v,u):
  d=cv2.resize(v,(w,h))*2
  inv=cv2.resize(u,(w,h))*2
  confidence=1/(1+np.square(d+warp(inv,grid+d)).sum(2))
  return d,confidence
 p,c=side(f,g);q,e=side(g,f)
 def sample(t):
  m=grid-t*p;n=grid-(1-t)*q
  m=grid-t*warp(p,m);n=grid-(1-t)*warp(q,n)
  l=warp(c,m)*(1-t);r=warp(e,n)*t
  weight=(l/(l+r+1e-10))[:,:,None]
  return np.rint(warp(a,m)*weight+warp(b,n)*(1-weight)).astype(np.uint8)
 return sample
def mae(a,b):return float(cv2.absdiff(a,b).mean())
def local_error(predicted, actual):
 # A small disocclusion can be hidden by low whole-frame error.
 size=max(4, min(predicted.shape[:2]) // 28)
 delta=cv2.absdiff(predicted,actual).astype(np.float32).mean(2)
 return float(cv2.blur(delta,(size,size)).max())

def prefix(images,n):
 if n not in (2,3,4) or len(images)<24 or images.shape[-1]!=3:return None,'scope'
 # Recover the original timeline by frame 4n, no frame beyond this point is touched.
 v=images[n:4*n+1].detach().cpu().float()
 if not torch.isfinite(v).all() or v.min()<0 or v.max()>1:return None,'range'
 v=v.mul(255).round().byte().numpy()
 delta=[mae(a,b) for a,b in zip(v,v[1:])]
 if min(delta)<1 or max(delta)>30 or max(delta)>3*np.median(delta):return None,'static_or_cut'
 errors=[]
 for j in (1,len(v)-2):
  a,b,c=v[j-1:j+2]
  est=pair(a,c)(.5)
  err=mae(est,b)
  baseline=min(mae(a,b),mae(c,b),mae(cv2.addWeighted(a,.5,c,.5,0),b))
  peak=local_error(est,b)
  if peak>96:return None,dict(local_error=peak)
  errors.append([err,baseline])
  if err>baseline*.96 or err>12:return None,errors
 out=[]
 for i in range(4*n):
  k,r=divmod(i*3,4)
  out.append(v[k] if not r else pair(v[k],v[k+1])(r/4))
 steps=[mae(a,b) for a,b in zip(out,out[1:]+[v[-1]])]
 if min(steps)<.2*np.median(delta) or max(steps)>1.6*np.median(delta):return None,'motion'
 return torch.from_numpy(np.stack(out)).to(images).div_(255),errors
