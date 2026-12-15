import numpy as np,cv2
from .bounds import maximum
def activity(x):
    # Temporal spikes of long straight horizontal/vertical edges.
    n,h,w,_=x.shape
    def score(g):
        y=np.minimum(g,55).astype('f')
        return y.mean(1)-cv2.blur(y,(1,5)).mean(1)
    return np.array([np.r_[score(maximum(cv2.absdiff(t[1:],t[:-1]))),score(maximum(cv2.absdiff(t[:,1:],t[:,:-1])).T)]for t in x])
def axis(v,m):
    ids=[0]+[int(i+1) for i in np.argsort(v)[-3:] if v[i]>1.95]+[m]
    return [(l,r,(v[l-1]if l else 0)+(v[r-1]if r<m else 0)) for l in ids for r in ids if r-l>=20 and (l or r<m)]
def candidates(x):
    n,h,w,_=x.shape
    s=activity(x)
    base=np.diff(s,axis=0)
    q=[]
    for m in range(1,5):
        delta=np.minimum(base[4:n-5-m],-base[4+m:n-5])
        strength=np.minimum(delta[:,:h-1].max(1),delta[:,h-1:].max(1))
        for j in np.flatnonzero(strength>2.4):
            a=int(j+5)
            for t,b,sy in axis(delta[j,:h-1],h):
                for l,r,sx in axis(delta[j,h-1:],w):
                    if .026<=(r-l)*(b-t)/h/w<=.55:
                        q.append((sx+sy,a,a+m,l,t,r-l,b-t))
    for v in sorted(q,reverse=True)[:18]:yield v[1:]
import torch
def weak_edges(x,initial):
    # Re-evaluate faint edges only within a strong opposing pair.
    n,h,w,_=x.shape
    a,b,l,t,bw,bh=initial[0]
    for flip in (False,True):
        z=x if not flip else x.transpose(0,2,1,3)
        left,right=(l,l+bw) if not flip else (t,t+bh)
        if left==0 or right==z.shape[2]:continue
        samples=z[[a-1,a,b-1,b],:,left:right]
        scores=activity(samples)[:,:z.shape[1]-1]
        v=np.minimum(scores[1]-scores[0],scores[2]-scores[3])
        ids=[int(i+1) for i in np.argsort(v)[-12:][::-1] if v[i]>2.]
        if not ids:continue
        for pos in ids[1:]:
            lo,hi=sorted((pos,ids[0]))
            if hi-lo<20 or not .026<=(hi-lo)*(right-left)/(h*w)<=.55:continue
            box=(a,b,lo,left,hi-lo,right-left) if flip else (a,b,left,lo,right-left,hi-lo)
            if box not in initial:yield box

def locate(x,refs):
    if x.dtype!=np.uint8 or x.ndim!=4 or x.shape[-1]!=3 or len(x)<12:return
    initial=list(candidates(x))
    if not initial:return
    result=verify(x,refs,initial)
    if result:return result
    extra=list(weak_edges(x,initial))
    result=verify(x,refs,extra)
    if result:
        result['source']='weak_edge_review'
        return result
    return texture(x,refs,initial+extra)

def verify(x,refs,boxes):
    matches={}
    for a,b,l,t,w,h in boxes:
        z=x[a-1:b+1,t:t+h,l:l+w].astype('f')
        bg=(z[0]+z[-1])*.5
        stable=maximum(cv2.absdiff(z[0],z[-1]))<13
        for name,ref in refs.items():
            if not name.startswith('ref_') or not torch.is_tensor(ref) or ref.ndim!=4 or ref.shape[0]!=1 or ref.shape[-1]!=3 or min(ref.shape[1:3])<24:continue
            if stable.mean()<.1 and b-a>1 and np.abs(z[1]-z[-2]).mean()>6:continue
            r=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(h,w),mode='area')[0].movedim(0,-1).cpu().numpy()*255
            if not np.isfinite(r).all() or r.std((0,1)).mean()<20:continue
            solid=np.abs(z[1:-1]-r).mean((1,2,3))
            if solid.max()<4 and min(np.abs(z[i]-r).mean()for i in (0,-1))>24:
                alpha=1.
            else:
                diff=r-bg
                contrast=(diff**2).sum(2)
                ctrl=stable&(contrast>3800)
                if ctrl.mean()<.09 or ctrl.sum()<185:continue
                yy,xx=np.where(ctrl)
                tiles=np.bincount(yy*3//h*3+xx*3//w,minlength=9)
                if (tiles>=18).sum()<3:continue
                u=diff[ctrl]
                v=z[1:-1,ctrl]-bg[ctrl]
                weight=(v*u).sum(2)/contrast[ctrl]
                alpha=float(np.median(weight))
                if not .26<alpha<.71:continue
                err=np.abs(v-alpha*u).mean(2)
                if ((err<8).mean(1)<.91).any() or np.max(np.abs(np.median(weight,axis=1)-alpha))>.027:continue
            matches[a,b,l,t,w,h]=dict(start=a,end=b,reference=name,opacity=round(alpha,3),rect=[l,t,w,h],action='review',source='line_transient')
    if len(matches)==1:return next(iter(matches.values()))


def texture(x,refs,boxes):
    # Review only. Look for a transient reference texture even when the background moves.
    def band(t):
        return (t-cv2.GaussianBlur(t,(0,0),2))[3:-3,3:-3]
    found={}
    for a,b,l,t,w,h in boxes:
        if min(h,w)<36 or w*h<2400:continue
        if not 1<=b-a<=4 or a<2 or b+2>len(x):continue
        frames=np.stack([band(y.astype('f')) for y in x[a-2:b+2,t:t+h,l:l+w]])
        # A signal scoring >=.89 inside and <=.25 outside cannot have boundary cosine above .665.
        def similar(i,j):
            m,n=frames[i],frames[j]
            return (m*n).sum()>.67*np.sqrt((m*m).sum()*(n*n).sum())
        if similar(1,2) or similar(-2,-3):continue
        for name,ref in refs.items():
            if not name.startswith('ref_') or not torch.is_tensor(ref) or ref.ndim!=4 or len(ref)!=1 or ref.shape[-1]!=3 or min(ref.shape[1:3])<32:continue
            q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(h,w),mode='area')[0].movedim(0,-1).cpu().numpy()*255
            if not np.isfinite(q).all():continue
            r=band(q)
            norm=(r*r).sum()
            if norm<25*r.size:continue
            dot=(frames*r).sum((1,2,3))
            corr=dot/np.sqrt(np.maximum(1,(frames*frames).sum((1,2,3))*norm))
            if corr[2:-2].min()<.89 or np.abs(corr[[0,1,-2,-1]]).max()>.25:continue
            strength=dot[2:-2]/norm
            if strength.min()<.33 or strength.max()>1.08 or np.ptp(strength)>.05:continue
            h2,w2=r.shape[0]//2,r.shape[1]//2
            votes=0
            for u,v in [(0,0),(0,w2),(h2,0),(h2,w2)]:
                region=r[u:u+h2,v:v+w2]
                patch=frames[2:-2,u:u+h2,v:v+w2]
                score=(patch*region).sum((1,2,3))/np.sqrt(np.maximum(1,(patch*patch).sum((1,2,3))*(region*region).sum()))
                votes+=int(score.min()>.72)
            if votes<3:continue
            found[a,b,l,t,w,h,name]=dict(start=a,end=b,rect=[l,t,w,h],reference=name,opacity=round(float(strength.mean()),3),action='review',source='texture_only')
    if len(found)==1:return next(iter(found.values()))
