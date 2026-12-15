"""Invert only a verified global alpha with an aligned reference and stable control pixels."""
import numpy as np
import torch
import cv2

def attempt(images,ref,a,b,bounds,decoded):
    l,t,r,d=bounds
    if images.shape[-1]!=3 or not images.is_floating_point() or not 1<=b-a<=4:return
    if ref.ndim!=4 or ref.shape[0]!=1 or ref.shape[-1]!=3:return
    block=images[a-1:b+1,t:d,l:r].detach().cpu().float().numpy()
    h,w=block.shape[1:3]
    if min(w,h)<20 or h*w>1200000:return
    q=torch.nn.functional.interpolate(ref.detach().float().permute(0,3,1,2),size=(h,w),mode='area')[0].permute(1,2,0).cpu().numpy()
    if not np.isfinite(block).all() or not np.isfinite(q).all() or min(block.min(),q.min())<0 or max(block.max(),q.max())>1:return
    left,right=block[0],block[-1]
    bg=(left+right)*.5
    diff=q-bg
    stable=np.abs(left-right).max(2)<.032
    neighbors=images[[a-2,b+1],t:d,l:r].detach().cpu().float().numpy()
    stationary=stable & (np.abs(neighbors[0]-left).max(2)<.04) & (np.abs(neighbors[1]-right).max(2)<.04)
    stationary=cv2.erode(stationary.astype("uint8"),np.ones((3,3),np.uint8)).astype(bool)
    if stationary.mean()<.16:return
    contrast=(diff*diff).sum(2)
    valid=stable&(contrast>.048)
    if valid.mean()<.23:return
    # Sample independent tiles so a stationary patch cannot certify the entire region.
    indices=np.indices(valid.shape)
    checker=(indices[0]//12+indices[1]//12)%2
    control=valid&(checker==0)
    test=valid&~control
    if min(control.mean(),test.mean())<.085:return
    evidence=[]
    out=[]
    for frame in block[1:-1]:
        obs=frame-bg
        estimate=(diff*obs).sum(2)[control]/contrast[control]
        alpha=float(np.median(estimate))
        if not .25<alpha<=.69:return
        if np.mean(np.abs(estimate-alpha)<.05)<.87:return
        y=(frame-alpha*q)/(1-alpha)
        # Validate decoded RGB at native size before compensating quantization noise.
        if decoded:
            residual=frame-(bg+alpha*diff)
            loss=np.abs(residual).mean(2)
            if np.quantile(loss[test],.98)>.038:return
            # Reject coherent deviations in the signed mean, including shifted edges.
            support=cv2.blur(stationary.astype('f'),(9,9))
            mean=np.abs(cv2.blur(residual*stationary[:,:,None],(9,9))).mean(2)
            if (mean>.042*np.maximum(support,.7)).any():return
            # Blend only static corroborated pixels with excess inverse noise.
            weight=np.clip((loss-.008)/.026,0,1)*stationary
            y=y+(bg-y)*weight[:,:,None]
        if decoded and (((y<-.08)|(y>1.08)).mean()>.003 or np.abs(y-np.clip(y,0,1)).mean()>.001):
            # Restrict clipping compensation to channels near saturation across four adjacent clean frames.
            extrema=np.stack([neighbors[0],left,right,neighbors[1]])
            under=(y<0)&(extrema.max(0)<.04)
            over=(y>1)&(extrema.min(0)>.96)
            supported=(under|over)&stationary[:,:,None]
            if not supported.any():return
            if np.max(np.abs((y-bg)[supported]))>.22:return
            y=np.where(supported,bg,y)
        if ((y<-.08)|(y>1.08)).mean()>.003 or np.abs(y-np.clip(y,0,1)).mean()>.001:return
        err=np.abs(y-bg).mean(2)
        if err[test].mean()>.027 or np.mean(err[test]>.07)>.025:return
        # Require support on every side where neighboring frames agree.
        for side_index,section in enumerate((np.s_[:3,:],np.s_[-3:,:],np.s_[:,:3],np.s_[:,-3:])):
            keep=valid[section]
            if keep.mean()<.12 or err[section][keep].mean()>.039:
                if not decoded:return
                side=stable[section]
                margin=(t,images.shape[1]-d,l,images.shape[2]-r)[side_index]
                if margin==0:
                    if side.mean()<.25 or loss[section][side].mean()>.021:return
                else:
                    if margin<3:return
                    # Prove the exact edge with paired inside vs outside discontinuities.
                    cut=(np.s_[t-3:t,l:r],np.s_[d:d+3,l:r],np.s_[t:d,l-3:l],np.s_[t:d,r:r+3])[side_index]
                    outside=images[a-1:b+1,cut[0],cut[1]].detach().cpu().float().numpy()
                    axis=(0 if side_index<2 else 1)
                    if not np.isfinite(outside).all():return
                    ext=np.abs(outside[1:-1]-(outside[0]+outside[-1])*.5).mean(3)
                    if np.median(ext)>.03:return
                    for line in range(3):
                        delta=np.take(np.abs(obs[section]).mean(2),line,axis)
                        residual_line=np.take(loss[section],line,axis)
                        if np.median(delta)<.064 or np.median(residual_line)>.032:return
                        if np.mean(residual_line<.45*delta)<.6:return
        # Reject an incorrect resize, misaligned boundary or a locally varying matte.
        bad=((err>.085)&stationary).astype('f')
        if bad.mean()>.002 or cv2.blur(bad,(12,12)).max()>.23 or cv2.blur(bad,(8,8)).max()>.45:return
        if np.abs(y-bg).mean()>=.64*np.abs(obs).mean():return
        out.append(np.clip(y,0,1))
        evidence.append(round(alpha,4))
    if max(evidence)-min(evidence)>.035:return
    return torch.from_numpy(np.stack(out)).to(images),evidence



def recover(images,ref,a,b,bounds):
    from .lossless import invert
    result=invert(images,ref,a,b,bounds)
    if result is not None:return result
    result=attempt(images,ref,a,b,bounds,False)
    l,t,r,d=bounds
    if result is not None or min(r-l,d-t)<192 or (r-l)*(d-t)<60000:return result
    return attempt(images,ref,a,b,bounds,True)
