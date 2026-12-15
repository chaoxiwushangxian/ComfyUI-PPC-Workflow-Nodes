import torch,cv2,numpy as np
def sides(frame,l,t,r,d):
    return ((frame[t,l:r],frame[t-1,l:r]),(frame[d-1,l:r],frame[d,l:r]),(frame[t:d,l],frame[t:d,l-1]),(frame[t:d,r-1],frame[t:d,r]))
def estimate(images,ref,hit):
    l,t,r,d=hit["native_bounds"]
    h,w=d-t,r-l
    a,b=hit["start"],hit["end"]
    if min(l,t,images.shape[1]-d,images.shape[2]-r)<4 or not 2<=b-a<=3:return
    q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(h,w),mode='area')[0].movedim(0,-1).cpu().numpy()
    z=images[a-1:b+1,t-1:d+1,l-1:r+1].detach().cpu().numpy()
    if not np.isfinite(q).all() or not np.isfinite(z).all():return
    ratios=[]
    for frame in z:
        vals=[]
        for (inside,outside),edge in zip(sides(frame,1,1,w+1,h+1),[q[0],q[-1],q[:,0],q[:,-1]]):
            diff=edge-outside
            contrast=(diff*diff).sum(1)
            use=contrast>.048
            if use.mean()<.18:continue
            raw=((inside-outside)*diff).sum(1)[use]/contrast[use]
            med=float(np.median(raw))
            vals.append((round(med,4),round(float(np.median(abs(raw-med))),4)))
        ratios.append(vals)
    return q,z,ratios

def restore(images,ref,hit):
    if hit.get("source")!="moving_edges" or not .28<hit["opacity"]<.64:return
    measured=estimate(images,ref,hit)
    if measured is None:return
    _,_,ratios=measured
    if any(len(frame)<3 for frame in ratios):return
    # Confirm reference edges are absent before and after, and stable during the event.
    if any(abs(np.median([m for m,_ in frame]))>.068 for frame in (ratios[0],ratios[-1])):return
    alpha=float(np.median([m for row in ratios[1:-1] for m,_ in row]))
    if not .29<alpha<.62 or abs(alpha-hit["opacity"])>.055:return
    for frame in ratios[1:-1]:
        if sum(abs(m-alpha)<.046 and dev<.06 for m,dev in frame)<3:return
    from .detail import invert_patch
    result=invert_patch(images,ref,hit["start"],hit["end"],hit["native_bounds"],alpha,verified_edges=True)
    if not result or any(abs(a-alpha)>.024 for a in result[1]):return
    return result
