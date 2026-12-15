import cv2,numpy as np
def maximum(x):
    r,g,b=cv2.split(x)
    return cv2.max(cv2.max(r,g),b)
def peaks(m):
    # A hard rectangular overlay has a simultaneous edge across many scanlines.
    strength=np.minimum(m,55).astype('f')
    edge=np.diff(strength,axis=0,prepend=np.zeros_like(strength[:1]),append=np.zeros_like(strength[:1]))
    rise=(edge>8).sum(1)-(edge<-8).sum(1)
    score=edge.sum(1)
    u=np.argmax(rise);v=np.argmin(rise)
    t=np.argmax(score);b=np.argmin(score)
    return [(int(a),int(z)) for a,z in dict.fromkeys([(u,v),(t,b)]) if z-a>=20 and rise[a]>=8 and rise[z]<=-8]
def boundaries(delta):
    h,w=delta.shape
    x=peaks(delta.T)
    if not x:return []
    y=peaks(delta)
    out=[]
    for l,r in x:
        for t,b in y:
            if not .026<=((r-l)*(b-t))/(w*h)<=.55:continue
            block=delta[t:b,l:r]
            if np.mean(block>10)<.40:continue
            out.append((l,t,r-l,b-t))
    return out
import torch
def transparent(z,a,b,base,refs):
    # Moving pixels are not a valid background estimate. Only use stable anchors.
    stable=maximum(cv2.absdiff(z[a-1],z[b]))<10
    if stable.mean()<.3:return
    h,w=stable.shape
    for name,ref in refs.items():
        if not name.startswith('ref_') or not torch.is_tensor(ref) or ref.ndim!=4 or len(ref)!=1 or min(ref.shape[1:3])<24 or ref.shape[-1]!=3:continue
        r=torch.nn.functional.interpolate(ref.detach().permute(0,3,1,2).float(),size=(h,w),mode='area')[0].permute(1,2,0).cpu().numpy()*255
        if not np.isfinite(r).all() or r.std((0,1)).mean()<20:continue
        diff=r-base
        use=stable&((diff**2).sum(2)>3100)
        if use.mean()<.23:continue
        diff=diff[use]
        delta=z[a:b, use].astype('f')-base[use]
        alpha=np.median((delta*diff).sum(2)/(diff**2).sum(1),axis=1)
        if alpha.min()<.25 or alpha.max()>.69 or np.ptp(alpha)>.035:continue
        err=np.abs(delta-alpha[:,None,None]*diff).mean(2)
        if (err>10).mean()>.08 or err.mean()>4.8:continue
        return name,float(alpha.mean()),'anchors'
