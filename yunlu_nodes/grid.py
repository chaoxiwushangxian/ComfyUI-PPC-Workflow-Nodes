"""Find only isolated off-grid composites on quantized source frames."""
import numpy as np
import torch
from .lossless import invert

def mask(x):
    v=x.detach()*255
    return ((v-v.round()).abs()>.0005).any(-1)

def repair(images,row,refs,report):
    if images.dtype!=torch.float32 or images.ndim!=4:return
    n,h,w,c=images.shape
    if c!=3 or n>512 or h*w>2400000 or min(h,w)<32:return
    sample=images[:,::max(1,h//54),::max(1,w//48)]
    ratio=mask(sample).float().mean((1,2)).cpu().numpy()
    idx=np.flatnonzero(ratio>0)
    if not 1<=len(idx)<=4 or ratio.max()>.63 or ratio[idx].min()<.012:return
    a,b=int(idx[0]),int(idx[-1]+1)
    if b-a!=len(idx) or a<2 or b+2>n:return
    region=images[a-1:b+1]
    if not torch.isfinite(region).all() or region.min()<0 or region.max()>1:return
    masks=mask(region).cpu().numpy()
    if masks[0].any() or masks[-1].any():return
    bounds=None;dense=True
    for area in masks[1:-1]:
        ys=np.flatnonzero(area.any(1))
        xs=np.flatnonzero(area.any(0))
        if not len(ys) or not len(xs):return
        l,t,r,d=map(int,(xs[0],ys[0],xs[-1]+1,ys[-1]+1))
        if min(r-l,d-t)<24 or not .026<=(r-l)*(d-t)/(h*w)<=.55:return
        if area[t:d,l:r].mean()<.8:dense=False
        if bounds and bounds!=(l,t,r,d):return
        bounds=l,t,r,d
    matched=None
    for name,ref in refs.items():
        if not name.startswith('ref_'):continue
        if not dense:break
        value=invert(images,ref,a,b,bounds)
        if value is None:continue
        if matched:return
        matched=(name,value)
    if matched is None:
        # Opaque references destroy source pixels. Record only, leave other recovery paths available.
        hits=[]
        for name,ref in refs.items():
            if not name.startswith('ref_') or not torch.is_tensor(ref) or ref.ndim!=4 or len(ref)!=1 or ref.shape[-1]!=3:continue
            q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(d-t,r-l),mode='area').movedim(1,-1)
            if not torch.isfinite(q).all() or q.std()<.07:continue
            if torch.equal(q.to(images).expand(b-a,-1,-1,-1),images[a:b,t:d,l:r]):hits.append(name)
        if len(hits)==1:
            report['overlay']=dict(start=a,end=b,rect=[l,t,r-l,d-t],reference=hits[0],opacity=1.,action='review',source='exact_opaque')
        return
    name,(patch,alpha)=matched
    y=images.clone()
    y[a:b,t:d,l:r]=patch
    report['overlay']=dict(start=a,end=b,rect=[l,t,r-l,d-t],reference=name,
        opacity=round(alpha[0],4),action='replace',pixels=list(bounds),source='quantized_source')
    report['fixed'].append([row['segment_index'],a,b,name,'grid_overlay'])
    return y
