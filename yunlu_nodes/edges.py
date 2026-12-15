import numpy as np,cv2,torch
def local(x,a,b,refs):
    # Use the same edge at arrival and departure, suppress nearby persistent edges.
    z=x[a-2:b+2].astype('f')
    first=z[2]-z[1]
    last=z[-3]-z[-2]
    def axis(dim):
        g,h=np.diff(first,axis=dim),np.diff(last,axis=dim)
        pre=np.diff(z[1]-z[0],axis=dim)
        post=np.diff(z[-2]-z[-1],axis=dim)
        vote=(np.sqrt(np.maximum(0,g*h)).mean(2)-np.maximum(abs(pre),abs(post)).mean(2))
        strength=np.clip(vote-4,0,32).mean(1-dim)
        mask=(np.minimum(abs(first),abs(last)).max(2)>8).mean(1-dim)
        ids=np.flatnonzero(mask>max(.05,.22*mask.max()))
        ends=[int(ids[0]),int(ids[-1]+1)] if len(ids)>0 else []
        return ends if strength.max()>1.2 else []
    ys=axis(0)
    if len(ys)<2:return
    xs=axis(1)
    if len(xs)<2:return
    for t in ys:
     for d in ys:
      for l in xs:
       for r in xs:
        if min(d-t,r-l)<32 or not .026<=(d-t)*(r-l)/x.shape[1]/x.shape[2]<=.55:continue
        block=z[:,t:d,l:r]
        bg=(block[1]+block[-2])*.5
        for name,ref in refs.items():
            if not name.startswith('ref_') or not torch.is_tensor(ref) or ref.ndim!=4 or len(ref)!=1 or ref.shape[-1]!=3 or min(ref.shape[1:3])<24:continue
            q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(d-t,r-l),mode='area')[0].movedim(0,-1).cpu().numpy()*255
            if not np.isfinite(q).all() or q.std((0,1)).mean()<20:continue
            diff=q-bg
            denom=(diff**2).mean()
            if denom<1600:continue
            weights=((block-bg)*diff).mean((1,2,3))/denom
            alpha=weights[2:-2].mean()
            if not .26<alpha<.98 or abs(weights[2:-2]-alpha).max()>.06 or abs(weights[[0,1,-2,-1]]).max()>.1:continue
            err=abs(block[2:-2]-bg-alpha*diff).mean(3)
            if err.mean()>9 or (err<15).mean()<.85:continue
            return dict(start=int(a),end=int(b),rect=[l,t,r-l,d-t],reference=name,opacity=round(float(alpha),3),action='review',source='paired_edges')
