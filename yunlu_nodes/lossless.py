"""Recover uniform alpha contamination of a decoded 8-bit source before re-encoding."""
import torch,numpy as np
def invert(images,ref,a,b,bounds):
    if images.dtype!=torch.float32 or not 1<=b-a<=4 or a<1 or b>=len(images):return
    l,t,r,d=bounds
    if not(0<=l<r<=images.shape[2] and 0<=t<d<=images.shape[1]):return
    h,w=d-t,r-l
    if min(h,w)<24 or h*w>1200000 or images.shape[-1]!=3:return
    block=images[a-1:b+1,t:d,l:r].detach().cpu().numpy()
    if not np.isfinite(block).all() or block.min()<0 or block.max()>1:return
    outer=block[[0,-1]]*255
    if np.max(abs(outer-np.rint(outer)))>.0001:return
    if not torch.is_tensor(ref) or ref.ndim!=4 or len(ref)!=1 or ref.shape[3]!=3:return
    q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(h,w),mode='area')[0].movedim(0,-1).cpu().numpy()
    if not np.isfinite(q).all() or q.min()<0 or q.max()>1 or q.std()<.07:return
    # Verify the reconstructed channels against the entire observation.


    decoded=[];alphas=[];strict=False
    for frame in block[1:-1]:
        # Unmix candidate opacities from one high-contrast channel.
        # A candidate must put an independent spread of samples back on the RGB8 lattice.
        dist=(frame-q).ravel()
        peak=np.argmax(np.abs(dist))
        if abs(dist[peak])<.045:return
        raw=q.ravel()[peak]
        inv_gain=(np.arange(256)/255-raw)/dist[peak]
        gain=inv_gain[(inv_gain>1/.75)&(inv_gain<1/.29)]
        idx=np.linspace(0,len(dist)-1,193,dtype=int)
        probe=(q.ravel()[idx]+gain[:,None]*dist[idx])*255
        gain=gain[np.max(np.abs(probe-np.rint(probe)),axis=1)<.001]
        if len(gain)!=1:return
        r=q.ravel()[idx].astype('float64')
        e=dist[idx].astype('float64')
        gain=np.dot(np.rint((r+gain[0]*e)*255)/255-r,e)/np.dot(e,e)
        alpha=float(1-1/gain)
        if not .25<alpha<.71:return
        inv=(frame-alpha*q)/(1-alpha)
        rgb=np.rint(inv*255)
        if rgb.min()<0 or rgb.max()>255:return
        if np.max(np.abs(inv*255-rgb))>.0004:return
        y=rgb/255
        if np.max(np.abs(y*(1-alpha)+q*alpha-frame))>5e-7:return
        if np.mean(np.abs(frame-y))<.035:return
        if sum(np.mean(abs(y-v))for v in block[[0,-1]])>=sum(np.mean(abs(frame-v))for v in block[[0,-1]]):
            # Fast motion can invalidate neighbor distance. Only accept a bit-exact recomposite.
            strict=True
        decoded.append(y)
        alphas.append(alpha)
    if max(alphas)-min(alphas)>1e-6:return
    patch=torch.from_numpy(np.stack(decoded)).to(images)
    if strict:
        expected=images[a:b,t:d,l:bounds[2]]
        test=torch.empty_strided(expected.size(),expected.stride(),device=images.device,dtype=images.dtype)
        test.copy_(patch)
        test.lerp_(torch.from_numpy(q).to(images).unsqueeze(0),round(alphas[0],6))
        if not torch.equal(test,expected):return
    return patch,alphas
