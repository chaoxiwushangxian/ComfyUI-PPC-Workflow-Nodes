import itertools,torch,numpy as np,cv2
from .motion import mae,pair
def smooth(source,k):
 if k not in (2,3,4) or len(source)!=12 or source.shape[-1]!=3:return None
 f=source.detach().float().cpu()
 if not torch.isfinite(f).all() or f.min()<0 or f.max()>1:return None
 v=f.mul(255).round().byte().numpy()
 d=np.array([mae(a,b) for a,b in zip(v,v[1:])])
 if d.min()<.6 or d.max()>16 or d.max()>2.6*np.median(d):return None
 def score(s):
  if any(max(d[j-1],d[j])>1.75*min(d[j-1],d[j]) for j in s):return 1e6
  pos=np.array(s)+1+np.arange(k)
  if min(np.diff(pos))<3 or np.max(abs(pos-np.arange(1,k+1)*(11+k)/(1+k)))>2:return 1e6
  t=np.ones(len(d),int);t[list(s)]=2
  speed=np.repeat(d/t,t)
  return np.std(speed)+.25*np.std(np.diff(speed))
 choices=min(itertools.combinations(range(1,10),k),key=score)
 if score(choices)>=1e6:return None
 out=[];idx=[];proof=[]
 for j in range(12):
  out.append(source[j]);idx.append(k+j)
  if j not in choices:continue
  a,b,c=v[j-1:j+2]
  pred=pair(a,c)(.5)
  err=mae(pred,b);base=min(d[j-1],d[j])
  local=float(cv2.blur(cv2.absdiff(pred,b).astype('f').mean(2),(12,12)).max())
  if err>.96*base or local>48:return None
  pred=pair(b,c)(.5)
  steps=[mae(pred,x) for x in (b,c)]
  if min(steps)<.30*d[j] or max(steps)>.78*d[j]:return None
  out.append(torch.from_numpy(pred).to(source).div_(255));idx.append(k+j+.5)
  proof.append([j,float(err),float(base),local,steps])
 return torch.stack(out),idx,proof
