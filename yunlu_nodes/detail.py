"""Recover a compressed translucent rectangle only with independent colour and detail evidence."""
import numpy as np
import torch
import cv2

def band(v):
    g=cv2.cvtColor(v,cv2.COLOR_RGB2GRAY)
    return g-cv2.GaussianBlur(g,(0,0),2)

def invert_patch(images,ref,a,b,box,estimate,*,verified_edges=False):
    l,t,r,d=box
    h,w=d-t,r-l
    if min(h,w)<192 or h*w>600000 or not .26<estimate<.69:return
    if min(a,len(images)-b)<2 or not 1<=b-a<=3 or min(l,t,images.shape[2]-r,images.shape[1]-d)<4:return
    if images.dtype!=torch.float32 or images.shape[-1]!=3 or ref.ndim!=4 or len(ref)!=1 or ref.shape[-1]!=3:return
    z=images[a-2:b+2,t:d,l:r].detach().cpu().numpy()
    q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(h,w),mode='area')[0].movedim(0,-1).cpu().numpy()
    for v in (q,z):
        if not np.isfinite(v).all() or v.min()<0 or v.max()>1:return
    bg=(z[1]+z[-2])*.5
    diff=q-bg
    contrast=(diff*diff).sum(2)
    stable=(abs(z[1]-z[-2]).mean(2)<.04)&(contrast>.048)
    if stable.mean()<.10:return
    target=band(q)
    target[:3]=target[-3:]=0
    target[:,:3]=target[:,-3:]=0
    if target.std()<(.017 if verified_edges else .028):return
    prior=(band(z[1])+band(z[-2]))*.5
    energy=(target*target).sum()
    for prev in (z[0],z[1],z[-2],z[-1]):
        if abs((band(prev)*target).sum())>.08*energy:return
    def tiles(x):
        return x[:h//4*4,:w//4*4].reshape(4,h//4,4,w//4).sum((1,3))
    local=tiles(target*target)
    usable=local>.1*local.mean()
    if usable.sum()<12:return
    result=[];alphas=[]
    for frame in z[2:-2]:
        ratios=((frame-bg)[stable]*diff[stable]).sum(1)/contrast[stable]
        alpha=float(np.median(ratios))
        if not .26<alpha<.69 or abs(alpha-estimate)>.035 or (abs(ratios-alpha)<.08).mean()<.48:return
        # Luma structure alone also matches a recoloured reference.
        residual=(frame-bg-alpha*diff)[stable]
        chroma=residual-residual.mean(1,keepdims=True)
        if np.median(np.ptp(chroma,axis=1))>.089*alpha:return
        colours=q[stable]
        for c,k in [(0,1),(1,2),(0,2)]:
            use=abs(colours[:,c]-colours[:,k])>.055
            if use.mean()>.1 and np.median(abs(residual[use,c]-residual[use,k]))>.09*alpha:return
        texture=band(frame)-(1-alpha)*prior
        peak=cv2.matchTemplate(texture,target[7:-7,7:-7],cv2.TM_CCORR_NORMED)
        if verified_edges:
            if peak[7,7]<.43 or peak[7,7]-np.partition(peak.ravel(),-2)[-2]<.025:return
        elif peak[7,7]<.59 or peak[7,7]-np.partition(peak.ravel(),-2)[-2]<.09:return
        slope=(texture*target).sum()/energy
        if not alpha-.065<slope<alpha+.02:return
        slopes=tiles(texture*target)[usable]/local[usable]
        if verified_edges:
            if np.max(abs(slopes-alpha))>.14 or np.median(abs(slopes-alpha))>.068:return
        elif np.max(abs(slopes-alpha))>.105:return
        y=(frame-alpha*q)/(1-alpha)
        clipped=y.clip(0,1)
        if abs(y-clipped).mean()>.002 or (abs(y-clipped)>.09).mean()>.005:return
        if abs((band(clipped)*target).sum()/energy)>.15:return
        # Stabilize chroma noise amplified by inversion. Preserve measured luma edges.
        lum=cv2.cvtColor(clipped,cv2.COLOR_RGB2GRAY)
        filtered=cv2.bilateralFilter(lum,7,.022/(1-alpha),1.8)
        chroma=clipped-lum[:,:,None]
        smooth=cv2.GaussianBlur(chroma,(9,9),1.6)
        clean=filtered[:,:,None]+smooth
        # Use neighbouring colours only where both motion and reconstruction error are small.
        change=abs(z[1]-z[-2]).mean(2)
        err=abs(clean-bg).mean(2)
        weight=.85*np.clip(1-cv2.blur(change,(5,5))/.044,0,1)*np.clip(1-err/.10,0,1)
        clean+=weight[:,:,None]*(bg-clean)
        result.append(clean.clip(0,1))
        alphas.append(alpha)
    if max(alphas)-min(alphas)>.023:return
    return torch.from_numpy(np.stack(result)).to(images),alphas


def locate_native(images,a,b,box):
    l,t,r,d=box
    H,W=images.shape[1:3]
    if min(r-l,d-t)<192 or (r-l)*(d-t)>600000 or min(l,t,W-r,H-d)<16:return
    if not 1<=b-a<=3 or min(a,len(images)-b)<2:return
    if images.dtype!=torch.float32 or images.shape[-1]!=3:return
    points=[]
    for v,lo,hi,start,end in ((images,t,d,l,r),(images.transpose(1,2),l,r,t,d)):
        for loc in (lo,hi):
            patch=v[a-1:b+1,loc-13:loc+13,start+16:end-16].detach().cpu().numpy()
            if not np.isfinite(patch).all() or patch.min()<0 or patch.max()>1:return
            waves=np.diff(patch,axis=1)
            f=waves[1]-waves[0]
            g=waves[-2]-waves[-1]
            profile=np.minimum(abs(f),abs(g)).mean((1,2))
            peak=int(profile.argmax())
            if profile[peak]<.033 or profile[peak]<2.5*np.partition(profile,-2)[-2]:return
            if (f[peak]*g[peak]).mean()<.52*np.sqrt((f[peak]**2).mean()*(g[peak]**2).mean()):return
            if any(int(abs(w-waves[0]).mean((1,2)).argmax())!=peak for w in waves[1:-1]):return
            points.append(loc+peak-12)
    return points[2],points[0],points[3],points[1]


def search(images,a,b,refs):
    H,W=images.shape[1:3]
    if min(H,W)<448 or H*W>2200000 or not 1<=b-a<=3 or not 2<=min(a,len(images)-b)<=4:return
    coords=[]
    for v in (images,images.transpose(1,2)):
        z=v[a-1:b+1,:,::4].detach().float().cpu().numpy()
        f=np.diff(z[1]-z[0],axis=0)
        g=np.diff(z[-2]-z[-1],axis=0)
        val=np.minimum(abs(f),abs(g)).mean((1,2))
        j,k=sorted(map(int,val.argsort()[-2:]))
        if k-j<192 or min(val[j],val[k])<.015:return
        coords.extend([j+1,k+1])
    t,d,l,r=coords
    box=locate_native(images,a,b,(l,t,r,d))
    if box is None:return
    l,t,r,d=box
    z=images[a-1:b+1,t:d:3,l:r:3].detach().float().cpu().numpy()
    bg=(z[0]+z[-1])*.5
    stable=abs(z[0]-z[-1]).mean(2)<.04
    if stable.mean()<.14:return
    matches=[]
    for name,ref in refs.items():
        if not name.startswith('ref_') or not torch.is_tensor(ref) or ref.ndim!=4 or len(ref)!=1 or ref.shape[-1]!=3 or min(ref.shape[1:3])<32:continue
        target=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(d-t,r-l),mode='area')[0].movedim(0,-1)[::3,::3].cpu().numpy()
        diff=target-bg
        use=stable&((diff**2).sum(2)>.05)
        if use.mean()<.12:continue
        ratios=((z[1:-1]-bg)[:,use]*diff[use]).sum(2)/(diff[use]**2).sum(1)
        alpha=float(np.median(ratios))
        if not .26<alpha<.69 or (abs(ratios-alpha)<.07).mean(1).min()<.72:continue
        res=abs((z[1:-1]-bg-alpha*diff)[:,use])
        if np.median(res)>.025:continue
        matches.append((name,alpha))
    if len(matches)==1:return box,*matches[0]
