"""Bounded lip retargeting for an existing single-person video. No model downloads on import."""

def targets(crop_info, reduction=.22, size=512):
    import numpy as np
    if not 0 <= reduction <= .35 or size!=512:
        raise ValueError("expected mild reduction and 512 pixel crops")
    crops=crop_info['crop_info_list']
    if not crops: raise ValueError('empty video')
    masks=np.zeros((len(crops),size,size),dtype=np.float32)
    driving=[]
    for i,c in enumerate(crops):
        driving.append(np.zeros((203,2),dtype=np.float32))
        if c is None: continue
        xyz=np.asarray(c['lmk_crop'])
        if xyz.shape!=(203,2) or not np.isfinite(xyz).all():
            raise ValueError("unusable source")
        z=xyz.astype(np.float32,copy=True)
        driving[i]=z
        delta=z[102]-z[90]
        width=np.linalg.norm(z[66]-z[48])
        if width<24 or not reduction:continue
        gap=np.linalg.norm(delta)/width
        # No alteration at closures. Smoothly taper changes near closed phonemes.
        if gap<=.035 or gap>.7:continue
        mid=(z[90]+z[102])*.5
        edge=z[66]-z[48]
        if abs(np.dot(mid-(z[48]+z[66])*.5,edge))>.24*width**2:continue
        m=np.asarray(c['M_o2c'])[:2]
        if m.shape!=(2,3) or not np.isfinite(m).all():raise ValueError("invalid crop")
        centre=m@np.append(mid,1.)
        horizontal=m[:,:2]@edge
        span=np.linalg.norm(horizontal)
        if not 25<=span<=240 or np.any(centre<.8*span) or np.any(centre>size-.8*span):continue
        u,v=horizontal/span
        cx,cy=centre
        l,r=int(cx-.72*span),int(cx+.72*span)+1
        t,b=int(cy-.72*span),int(cy+.72*span)+1
        y,x=np.ogrid[t:b,l:r];x=x-cx;y=y-cy
        radius=np.hypot((u*x+v*y)/(.68*span),(v*x-u*y)/(.37*span))
        feather=np.clip((1.-radius)/.38,0,1)
        alpha=min(1.,(gap-.035)/.065)
        masks[i,t:b,l:r]=feather*feather*(3.-2.*feather)*alpha
        delta=delta*(1.-reduction*alpha)
        z[90]=mid-.5*delta;z[102]=mid+.5*delta
    return dict(eye_retargeting=False,eyes_retargeting_multiplier=1.,
                lip_retargeting=True,lip_retargeting_multiplier=1.,
                driving_landmarks=driving),masks


def process_batches(images, pipeline, cropper, mappings, reduction=.22, batch=8):
    import torch
    if images.ndim!=4 or images.shape[-1]!=3 or not 2<=batch<=16:
        raise ValueError('unexpected image layout or batch')
    if not reduction or len(images)<2:
        return images,0
    crop,process,composite=[mappings[k]() for k in
        ('LivePortraitCropper','LivePortraitProcess','LivePortraitComposite')]
    result=torch.empty_like(images,device="cpu")
    changed=0
    for start in range(0,len(images),batch):
        src=images[start:start+batch].cpu()
        result[start:start+len(src)]=src
        cropped,info=crop.process(pipeline=pipeline,cropper=cropper,source_image=src,
            dsize=512,scale=2.3,vx_ratio=0.,vy_ratio=-.125,face_index=0,
            face_index_order='large-small',rotate=True)
        if len(cropped)!=len(src) or len(info['crop_info_list'])!=len(src):
            raise ValueError('crop frame count mismatch')
        # Never send a missing first face into the animation model.
        _,masks=targets(info,reduction)
        active=[i for i,m in enumerate(masks) if m.any()]
        if not active:continue
        # The upstream one-frame path expects a valid crop. Duplicate locally
        # and discard only the duplicate, never an actual output frame.
        selection=active if len(active)>1 else active*2
        subset={k:[v[j] for j in selection] if isinstance(v,list) and len(v)==len(src) else v
                for k,v in info.items()}
        params,mask=targets(subset,reduction)
        original=src[selection]
        render,out=process.process(pipeline=pipeline,crop_info=subset,source_image=original,
            driving_images=cropped[selection],lip_zero=False,lip_zero_threshold=.03,
            stitching=True,delta_multiplier=1.,mismatch_method='cut',relative_motion_mode='relative',
            driving_smooth_observation_variance=.000003,opt_retargeting_info=params,
            expression_friendly=False,expression_friendly_multiplier=1.)
        if len(out["out_list"])!=len(selection):
            raise ValueError("unexpected render length")
        for item in out['out_list']:
            if item and 'out' in item:
                x=item['out'].float()
                low=torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x,(2,2,2,2),mode='reflect'),5,stride=1)
                item['out']=(x+.34*(x-low).clamp(-.08,.08)).clamp(0,1)
        frames,region=composite.process(source_image=original,cropped_image=render,
            liveportrait_out=out,mask=torch.from_numpy(mask))
        if tuple(frames.shape)!=tuple(original.shape) or tuple(region.shape)!=tuple(original.shape[:3]):
            raise ValueError('composite shape mismatch')
        for j,idx in enumerate(active):
            mask_j=region[j]>0
            # Reject oversized masks, non-finite outputs and empty crops.
            if not mask_j.any() or float(mask_j.float().mean())>.1 or not torch.isfinite(frames[j]).all():
                continue
            result[start+idx]=torch.where(mask_j[...,None],frames[j],original[j]).to(result)
            changed+=1
    return result,changed


class PPCOralLipBatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'images':('IMAGE',),'pipeline':('LIVEPORTRAITPIPE',),
                'cropper':('LPCROPPER',),'reduction':('FLOAT',{'default':.22,'min':0.,'max':.35,'step':.01})}}
    RETURN_TYPES=('IMAGE','INT')
    RETURN_NAMES=('images','processed_frames')
    FUNCTION='run'
    CATEGORY='PPC/Workflow'
    def run(self,images,pipeline,cropper,reduction):
        from nodes import NODE_CLASS_MAPPINGS
        return process_batches(images,pipeline,cropper,NODE_CLASS_MAPPINGS,reduction)


NODE_CLASS_MAPPINGS={'PPCOralLipBatch':PPCOralLipBatch}
