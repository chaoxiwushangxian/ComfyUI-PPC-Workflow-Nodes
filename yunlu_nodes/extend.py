import torch,numpy as np,cv2
from .motion import pair,mae
from .hand_opening import boxes
def u8(x):return x.detach().cpu().float().mul(255).round().byte().numpy()
def synth(block,n):
 return [pair(block[0],block[-1])(0.5)] if n==1 else samples(pair(block[0],block[-1]),n)
def samples(sample,n):return [sample(j/(n+1)) for j in range(1,n+1)]
def align(images,preview,a,b):
 n=b-a
 if not (1<=n<=4 and a>=n+3 and b+n+3<=len(preview)):return None,'scope'
 block=preview[a-2:b+2]
 found=boxes(block.numpy())
 if len(found)!=n+4 or any(found[:2]+found[-2:]) or not all(len(p)==1 for p in found[2:-2]):return None,'face'
 faces=np.array([p[0] for p in found[2:-2]])
 if np.ptp(faces,axis=0).max()>.2*faces[0,2]:return None,'face shift'
 if n>1 and preview[a:b].diff(dim=0).abs().mean((1,2,3)).max()>.04:return None,'insert motion'
 left,right=u8(preview[a-n-2:a]),u8(preview[b:b+n+2])
 dist=[mae(i,j) for k in (left,right)for i,j in zip(k,k[1:])]
 edge=mae(left[-1],right[0])
 # Require continuous appearance after two-way optical alignment.
 if max(dist)>30 or edge>min(48.,max(5.,(n+1)*np.median(dist)*1.9)):return None,'change'
 if max(dist)>max(1.8,4*min(dist)):return None,'rate'
 scores=[]
 for block in [left,right]:
  estimates=synth(block,n)
  err=np.mean([mae(x,y)for x,y in zip(estimates,block[1:-1])])
  baseline=np.mean([min(mae(x,block[0]),mae(x,block[-1])) for x in block[1:-1]])
  if err>10 or err>max(1.1,baseline*.9):return None,'holdout'
  scores.append(round(float(err),2))
 mid=synth([left[-1],right[0]],n)
 gaps=[mae(i,j)for i,j in zip([left[-1]]+mid,mid+[right[0]])]
 if max(gaps)>1.85*max(dist) or min(gaps)<.15*np.median(dist):return None,'trajectory'
 # The predicted center must still agree with both aligned boundaries.
 center=mid[n//2]
 y,x=np.mgrid[0:center.shape[0],0:center.shape[1]].astype('float32')
 togray=lambda rgb:cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
 for side in [left[-1],right[0]]:
  flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(togray(center),togray(side),None)
  aligned=cv2.remap(side,x+flow[:,:,0],y+flow[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
  residual=cv2.absdiff(center,aligned).max(axis=2)
  if residual.mean()>12 or np.mean(residual>50)>.05:return None,'occlusion'
 if images.shape[1:3]!=preview.shape[1:3]:
  mid=synth([u8(images[a-1]),u8(images[b])],n)
 return torch.from_numpy(np.stack(mid)).to(images).div_(255),scores
