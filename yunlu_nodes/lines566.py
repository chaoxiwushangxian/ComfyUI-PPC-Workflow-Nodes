import numpy as np,cv2
def gate(x,secondary=None):
    # Opposite changes at matching boundaries, within three frames.
    y=np.stack([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in x]).astype('f')
    d=np.diff(y,axis=0)
    axes=[]
    for v in [d,d.transpose(0,2,1)]:
        m=v.shape[2]//4
        w=v[:,:,:m*4].reshape(len(v),v.shape[1],m,4).mean(-1)
        axes.append(np.diff(w,axis=1))
    scores={}
    for gap in (1,2,3):
        peaks=[]
        strength=[]
        isolated=[]
        isolated_pair=[]
        for m in axes:
            f=m[1:-gap-1];g=m[gap+1:-1]
            r=np.maximum(0,np.minimum(abs(f),abs(g))-.45*abs(f+g)-3)
            background=np.maximum(abs(m[:-gap-2]),abs(m[gap+2:]))
            k=np.clip(r-1.2*background,0,24).mean(-1)
            h=k-cv2.blur(k,(15,1))
            isolated.append(h.max(1))
            isolated_pair.append(np.minimum(np.maximum.accumulate(h[:,:-18],axis=1),h[:,18:]).max(1))
            a=np.minimum(r,24).mean(-1)
            p=a-cv2.blur(a,(15,1))
            strength.append(p.max(1)/(p.std(1)+.05))
            # Maximum pair of strong responses separated by at least 18 preview pixels.
            peaks.append(np.minimum(np.maximum.accumulate(p[:,:-18],axis=1),p[:,18:]).max(1))
        salience=np.maximum(*strength)
        amplitude=np.minimum(*peaks)
        distinct=(salience>4.8)&((amplitude>1.05)|((salience>6.2)&(amplitude>.4)))
        distinct&=(np.maximum(*isolated)>1.15)&(np.maximum(*isolated_pair)>.68)
        if secondary is not None:
            extra=(~distinct)&(salience>5.5)&(amplitude>.8)&(np.maximum(*isolated_pair)>.8)&(np.maximum(*isolated)>1.2)
            secondary.extend((int(j+2),int(j+2+gap))for j in np.flatnonzero(extra))
        for j,val in enumerate(np.minimum(*peaks)*distinct):scores[j+2,j+gap+2]=round(float(val),4)
    return scores

def detect(images,pairs,weak,spill=None,strong_rows=None):
    order=8 if weak else 12
    if not pairs:return []
    # Evaluate the second axis only for pairs with two surviving row edges.
    cand={pair:[] for pair in pairs}
    for axis,v in enumerate((images,images.transpose(1,2))):
        if not cand:return []
        indexes=sorted({j for pair in cand for j in pair})
        data=v[:,:,::order].detach().cpu().numpy()
        edge={}
        for j in indexes:
            delta=data[j]-data[j-1]
            edge[j]=np.diff(delta,axis=0)
        for a,b in list(cand):
            f,g=edge[a],edge[b]
            value=cv2.min(cv2.absdiff(f,(0.,0.,0.,0.)),cv2.absdiff(g,(0.,0.,0.,0.)))
            np.minimum(value,.10 if weak else .16,out=value)
            value*=f*g<0
            value=value.mean((1,2))
            score=value-np.convolve(value,np.ones(17)/17,'same')
            n=4 if weak else 3
            peaks=np.argpartition(score,-n)[-n:]
            options=[(int(j+1),int(k+1)) for j in peaks for k in peaks if k-j>=192 and min(score[j],score[k])>(.0045 if weak else .008)]
            if axis==0 and strong_rows is not None and any(min(score[l-1],score[r-1])>.012 for l,r in options):
                strong_rows.append((a,b))
            if weak and spill is not None and not options and score.max()>.016:
                # Suppress adjacent peaks from the same edge before pairing.
                maxima=np.flatnonzero((score>=cv2.dilate(score.astype("float32").reshape(-1,1),np.ones((13,1),np.uint8)).ravel()-1e-7)&(score>.006))
                choices=maxima[np.argsort(-score[maxima])[:6]]
                extra=[(int(j+1),int(k+1))for j in choices for k in choices if k-j>=192 and max(score[j],score[k])>.016]
                if extra:
                    spill.add((a,b))
                    options=extra[:4]
            if options:cand[a,b].append(options)
            else:del cand[a,b]
    found=[]
    for (a,b),coords in cand.items():
        for t,d in coords[0]:
            for l,r in coords[1]:
                if min(l,t,images.shape[1]-d,images.shape[2]-r)>=12 and (d-t)*(r-l)<=600000:found.append((a,b,(l,t,r,d)))
    return found
import cv2
def texture(x):
    lum=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    return lum-cv2.GaussianBlur(lum,(0,0),2)
def distributed(z,target,band,vals,alpha):
    # A moving background can invalidate colour interpolation. This path only flags review.
    if len(z)<4 or abs(vals[0])+abs(vals[-1])>.065 or np.ptp(vals[1:-1])>.06:return False
    h,w=band.shape
    def tile(x):
        return x[:h//4*4,:w//4*4].reshape(4,h//4,4,w//4).mean((1,3))
    energy=tile(band*band)
    use=energy>max(.00008,.13*energy.mean())
    # Letterboxed or plain backgrounds may leave texture only in a central strip.
    strip=use.sum()<10 or not use.any(1).all() or not use.any(0).all()
    if strip:
        spans=sorted([use.any(1).sum(),use.any(0).sum()])
        if use.sum()<8 or spans[0]<2 or spans[1]<4 or energy[use].sum()<.93*energy.sum():return False
        if abs(vals[0])+abs(vals[-1])>.035 or np.ptp(vals[1:-1])>.035:return False
    votes=use.copy()
    for i,f in enumerate(z):
        detail=texture(f)
        projection=tile(detail*band)/np.maximum(1e-8,energy)
        if i==0 or i==len(z)-1:
            votes&=abs(projection)<.16
            continue
        votes&=abs(projection-alpha)<.14
        scores=cv2.matchTemplate(detail,band[6:-6,6:-6],cv2.TM_CCORR_NORMED)
        center=scores[6,6]
        scores[6,6]=-1
        if center<.22 or center-scores.max()<.04:return False
    if strip:return np.array_equal(votes,use)
    return votes.sum()>=.75*use.sum() and votes.any(1).all() and votes.any(0).all()


def match_box(images,refs,boxes):
    if images.dtype!=torch.float32 or images.shape[-1]!=3 or not 12<=len(images)<=96 or images.shape[1]*images.shape[2]>2200000 or not 1<=len(refs)<=9:return
    hits=[]
    if len(boxes)>16:return
    for a,b,(l,t,r,d) in boxes:
        z=images[a-1:b+1,t:d,l:r].detach().cpu().numpy()
        for name,q in refs.items():
            if not name.startswith("ref_") or not torch.is_tensor(q) or q.ndim!=4 or len(q)!=1 or q.shape[-1]!=3:continue
            target=torch.nn.functional.interpolate(q.detach().float().movedim(-1,1),size=(d-t,r-l),mode="area")[0].movedim(0,-1).cpu().numpy()
            if not np.isfinite(target).all() or not np.isfinite(z).all():continue
            band=texture(target)
            power=(band*band).mean()
            if power<.00008:continue
            vals=np.array([(texture(v)*band).mean()/power for v in z])
            if max(abs(vals[0]),abs(vals[-1]))>.09 or np.ptp(vals[1:-1])>.13:continue
            alpha=float(np.mean(vals[1:-1]))
            if not .25<alpha<1.09:continue
            bg=(z[0]+z[-1])*.5
            delta=target-bg
            stable=(abs(z[0]-z[-1]).mean(2)<.085)&((delta**2).sum(2)>.025)
            if stable.mean()<.035:continue
            residual=abs((z[1:-1]-bg-alpha*delta)[:,stable])
            err=float(np.median(residual))
            if err>.03 and (err>.05 or not distributed(z,target,band,vals,alpha)):continue
            hits.append(dict(start=a,end=b,reference=name,opacity=alpha,action="review",source="moving_edges" if err<=.03 else "motion_texture",native_bounds=[l,t,r,d]))
    if len(hits)==1:return hits[0]
    if hits:return False


import torch
def cross_axis(images,pairs):
    # Intersect strong horizontal edges with the vertical evidence in that band.
    boxes=[]
    for a,b in pairs:
        block=images[a-1:b+1].detach()
        def peaks(z):
            before=(z[1]-z[0]).cpu().numpy()
            after=(z[-2]-z[-1]).cpu().numpy()
            f,g=np.diff(before,axis=0),np.diff(after,axis=0)
            v=np.minimum(np.minimum(abs(f),abs(g)),.1)*(f*g>0)
            u=v.mean((1,2))
            score=u-np.convolve(u,np.ones(17)/17,'same')
            loc=np.flatnonzero(score>=cv2.dilate(score.astype("float32").reshape(-1,1),np.ones((13,1),np.uint8)).ravel()-1e-7)
            top=loc[np.argsort(-score[loc])[:5]]
            return [(int(j+1),int(k+1),score[j],score[k])for j in top for k in top if k-j>=192 and j>=11 and k+13<len(score)]
        for t,d,up,down in peaks(block[:,:,::8]):
            if min(up,down)<.012:continue
            for l,r,left,right in peaks(block[:,t+4:d-4:4].transpose(1,2)):
                if max(left,right)>.012 and min(left,right)>.003 and (r-l)*(d-t)<=600000:
                    boxes.append((a,b,(l,t,r,d)))
    return boxes

def scan(images,refs,x):
    if images.dtype!=torch.float32 or images.shape[-1]!=3 or not 12<=len(images)<=96 or images.shape[1]*images.shape[2]>2200000 or not 1<=len(refs)<=9:return
    if min(images.shape[1:3])<448 or len(x)!=len(images):return
    if min(x.shape[1:3])<48:return
    secondary=[]
    pairs=[pair for pair,value in gate(x,secondary).items() if value>.4]
    if not pairs and not secondary:return
    strong=detect(images,pairs,False)
    if len(strong)>16:return
    first=match_box(images,refs,strong)
    if first or first is False:return first
    spill=set()
    strong_rows=[]
    weak=[v for v in detect(images,pairs,True,spill,strong_rows) if v not in strong]
    hit=match_box(images,refs,[v for v in weak if v[:2] not in spill])
    if hit or hit is False:return hit
    extra=[v for v in weak if v[:2] in spill]
    if secondary and len(secondary)<=4:extra+=detect(images,secondary,False)
    hit=match_box(images,refs,extra)
    if hit or hit is False:return hit
    # Resolve only intervals with convincing row evidence but no complete box.
    special=[pair for pair in strong_rows if pair[1]-pair[0]>=2 and not any(x[:2]==pair for x in strong+weak)]
    if 0<len(special)<=4:
        return match_box(images,refs,[x for x in cross_axis(images,special) if x not in strong+weak])
