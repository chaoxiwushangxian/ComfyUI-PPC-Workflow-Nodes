import numpy as np,torch
from .motion import pair,mae

def _channel_peak(delta):
    """Keep the exact uint8 channel maximum before the float32 box filter."""
    if delta.ndim == 3 and delta.shape[2] == 3:
        import cv2
        red, green, blue = cv2.split(delta)
        return cv2.max(cv2.max(red, green), blue).astype('f')
    return delta.max(axis=2).astype('f')


def bridge(frames,a,b):
 n=b-a
 if not 1<=n<=4 or a<n+2 or b+n+2>len(frames):return None,'range'
 def u(x):return x.detach().cpu().float().mul(255).round().byte().numpy()
 errors=[];ref=[]
 for start in (a-n-2,b):
  block=u(frames[start:start+n+2])
  sample=pair(block[0],block[-1])
  vals=[]
  for i,x in enumerate(block[1:-1],1):
   est=sample(i/(n+1))
   hold=min(mae(x,block[0]),mae(x,block[-1]))
   error=mae(est,x)
   vals.append([error,hold])
   if min(x.shape[:2])>=256:
    import cv2
    size=max(16,round(min(x.shape[:2])*.05))
    local=_channel_peak(cv2.absdiff(est,x))
    peak=float(cv2.blur(local,(size,size)).max())
    if peak>88:return None,dict(reject='local_distortion',peak=peak)
   if error>9 or error>max(1.,hold*.98):return None,vals
  ref.extend(mae(x,y) for x,y in zip(block,block[1:]))
  errors.append(vals)
 start,end=u(frames[a-1]),u(frames[b])
 sample=pair(start,end)
 fill=[sample(i/(n+1))for i in range(1,n+1)]
 dist=[mae(x,y)for x,y in zip([start]+fill,fill+[end])]
 if max(dist)>max(2.,1.8*max(ref)) or min(dist)<.08*np.median(ref):return None,'steps'
 return torch.from_numpy(np.stack(fill)).to(frames).div_(255),errors
