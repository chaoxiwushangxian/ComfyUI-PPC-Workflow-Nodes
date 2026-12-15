"""Short opaque reference intrusions with mutually consistent trajectories."""
import torch
import cv2
import numpy as np

def reconstruct(images,ref,a,b,box):
    l,t,r,d=box
    w,h=r-l,d-t
    if min(h,w)<32 or w*h>600000 or a<3 or b+3>len(images) or not 1<=b-a<=3:return
    if images.shape[-1]!=3 or not images.is_floating_point() or ref.shape[-1]!=3:return
    x=images[a-3:b+3,t:d,l:r].detach().float().cpu().numpy()
    q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(h,w),mode='area')[0].movedim(0,-1).cpu().numpy()
    if not np.isfinite(x).all() or not np.isfinite(q).all() or x.min()<0 or x.max()>1 or q.min()<0 or q.max()>1:return
    for obs in x[3:-3]:
        loss=np.abs(obs-q).mean(2)
        if loss.mean()>.019 or cv2.blur(loss,(8,8)).max()>.062:return
        if max(loss[0].mean(),loss[-1].mean(),loss[:,0].mean(),loss[:,-1].mean())>.027:return
    left,right=x[2],x[-3]
    if min(np.abs(z-q).mean() for z in (left,right))<.115:return
    if np.abs(left-right).mean()>.052:return
    for u,v in [(0,1),(1,2),(-3,-2),(-2,-1)]:
        if np.abs(x[u]-x[v]).mean()>.035:return
    yy,xx=np.mgrid[:h,:w].astype('f')
    def warp(m,f):
        return cv2.remap(m,xx+f[:,:,0],yy+f[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    def flow(m,n):
        return cv2.calcOpticalFlowFarneback(cv2.cvtColor(m,cv2.COLOR_RGB2GRAY)*255,cv2.cvtColor(n,cv2.COLOR_RGB2GRAY)*255,None,.5,3,15,4,5,1.2,0)
    f,g=flow(left,right),flow(right,left)
    for m,n,v,z,prev in [(left,right,f,g,x[1]),(right,left,g,f,x[-2])]:
        if not np.isfinite(v).all() or np.abs(v).max()>min(12,.09*min(h,w)):return
        drift=np.linalg.norm(v+warp(z,v),axis=2)
        if np.quantile(drift,.99)>.85 or cv2.blur(drift,(8,8)).max()>1.3:return
        for pred in (warp(n,v),warp(prev,-v/(b-a+1))):
            e=np.abs(m-pred).mean(2)
            if e.mean()>.022 or cv2.blur(e,(8,8)).max()>.085:return
    seq=[]
    for i in range(1,b-a+1):
        u=i/(b-a+1)
        one=warp(left,-u*f)
        two=warp(right,-(1-u)*g)
        e=np.abs(one-two).mean(2)
        if e.mean()>.022 or cv2.blur(e,(8,8)).max()>.082:return
        seq.append((1-u)*one+u*two)
    return torch.from_numpy(np.stack(seq)).to(images)
