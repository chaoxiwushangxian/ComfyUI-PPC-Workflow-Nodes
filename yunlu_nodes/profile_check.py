import torch,numpy as np,cv2
def scan(x,a,b,refs):
    if not (2<=a<b<=len(x)-2 and 1<=b-a<=4):return
    h,w=x.shape[1:3]
    z=x[a-1:b+1].astype('f')
    first=z[1]-z[0]
    last=z[-2]-z[-1]
    profile=np.clip(np.minimum(abs(first),abs(last)).mean(2)-3,0,14).mean(0)
    p=np.diff(profile)
    left=np.argsort(-p)[:2];right=np.argsort(p)[:2]
    if min(p[left[0]],-p[right[0]])<.54:return
    edge=np.sqrt(np.maximum(0,np.diff(first,axis=1)*np.diff(last,axis=1))).mean((0,2))
    extra=[j for j in edge.argsort()[::-1][:3] if p[j]<-.1 and j not in right and j-left[0]>=30]
    right=list(right)+extra[:1]
    hits=[]
    for l in left:
     for r in right:
      if r-l<30 or p[l]<.52 or (p[r]>-.52 and r not in extra):continue
      L,R=int(l+1),int(r+1)
      obs=z[1:-1,:,L:R].mean(0)
      bg=(z[0,:,L:R]+z[-1,:,L:R])*.5
      def band(y):
       m=cv2.cvtColor(y,cv2.COLOR_RGB2GRAY)
       return m-cv2.GaussianBlur(m,(0,0),2)
      gray=band(obs)
      # Remove correlated background detail without guessing foreground position.
      prior=band(bg)
      for name,ref in refs.items():
       if not name.startswith('ref_') or not torch.is_tensor(ref) or ref.ndim!=4 or len(ref)!=1 or ref.shape[-1]!=3 or min(ref.shape[1:3])<24:continue
       img=ref[0].detach().float().cpu().numpy()
       if not np.isfinite(img).all():continue
       small=cv2.resize(img,(R-L,min(2*h,len(img))),interpolation=cv2.INTER_AREA)*255
       # A thin band suffices for scale selection. Verify the winner at native preview width.
       thin=lambda t:cv2.resize(t,(12,len(t)),interpolation=cv2.INTER_AREA)
       views=[thin((gray-scale*prior)[2:-2,2:-2]) for scale in (.0,.55)]
       def rough(height):
        q=cv2.resize(small,(R-L,height),interpolation=cv2.INTER_AREA)
        target=thin(band(q)[2:-2,2:-2])
        return max(float(cv2.matchTemplate(g,target,cv2.TM_CCORR_NORMED).max()) for g in views),0,height
       def probe(height):
        q=cv2.resize(small,(R-L,height),interpolation=cv2.INTER_AREA)
        target=band(q)[2:-2,2:-2]
        return max((float(s.max()),int(s.argmax()),height) for scale in (.0,.55) for s in [cv2.matchTemplate((gray-scale*prior)[2:-2,2:-2],target,cv2.TM_CCORR_NORMED)])
       low=max(32,int(.026*h*w/(R-L)))
       high=min(h,int(.55*h*w/(R-L)))
       if low>=high:continue
       best=max(rough(height) for height in range(low,high+1,5))
       if best[0]<.39:continue
       score,t,m=max(probe(height) for height in range(max(low,best[2]-4),min(high,best[2]+4)+1))
       hits.append((round(score,3),L,t,R-L,m,name))
    if not hits:return
    score,L,t,W,H,name=max(hits)
    if score<.68:return
    ref=refs[name]
    q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(H,W),mode='area')[0].movedim(0,-1).cpu().numpy()*255
    block=z[:,t:t+H,L:L+W]
    bg=(block[0]+block[-1])*.5
    diff=q-bg
    stable=(abs(block[0]-block[-1]).mean(2)<12)&((diff**2).mean(2)>900)
    if stable.mean()<.08:return
    actual=(block[1:-1]-bg)[:,stable]
    expected=diff[stable]
    ratios=(actual*expected).sum(2)/(expected**2).sum(1)
    alpha=float(np.median(ratios))
    if not .23<alpha<1.06 or (abs(ratios-alpha)<.13).mean(1).min()<(.55 if score>.79 and len(actual)>1 and np.max(abs(np.median(ratios,axis=1)-alpha))<.07 else .77):return
    return dict(start=a,end=b,rect=[L,t,W,H],reference=name,opacity=round(alpha,3),action='review',source='texture_profile',score=score)

def steady(images,preview,row,refs,report):
    issue=report.get('overlay')
    if not issue or issue.get('action')!='review' or report.get('fixed'):return
    a,b=issue['start'],issue['end']
    if not 2<=min(a,len(images)-b)<5 or not 1<=b-a<=3:return
    if images.dtype!=torch.float32 or images.shape[-1]!=3:return
    if not .26<issue.get('opacity',0)<.7:return
    H,W=images.shape[1:3];h,w=preview.shape[1:3]
    l,t,bw,bh=issue['rect']
    l,t,r,d=round(l*W/w),round(t*H/h),round((l+bw)*W/w),round((t+bh)*H/h)
    if min(l,t,W-r,H-d)<2 or min(d-t,r-l)<32 or (r-l)*(d-t)>600000:return
    ref=refs[issue['reference']]
    if ref.ndim!=4 or len(ref)!=1 or ref.shape[-1]!=3:return
    block=images[a-2:b+2,t:d,l:r].detach().cpu().numpy()
    q=torch.nn.functional.interpolate(ref.detach().float().movedim(-1,1),size=(d-t,r-l),mode='area')[0].movedim(0,-1).cpu().numpy()
    if not np.isfinite(block).all() or block.min()<0 or block.max()>1 or not np.isfinite(q).all() or q.min()<0 or q.max()>1:return
    left,right=block[1],block[-2]
    for m,n in [(block[0],left),(left,right),(right,block[-1])]:
        delta=abs(m-n).mean(2)
        if delta.mean()>.014 or cv2.blur(delta,(9,9)).max()>.10:return
    bg=(left+right)*.5
    diff=q-bg
    contrast=(diff**2).sum(2)
    keep=(contrast>.055)&(abs(left-right).mean(2)<.03)
    if keep.mean()<.32:return
    y,x=np.indices(keep.shape)
    train=keep&((y//8+x//8)%2==0)
    test=keep&~train
    if min(train.mean(),test.mean())<.12:return
    alpha=[]
    for m in block[2:-2]:
        ratios=((m-bg)*diff).sum(2)/np.maximum(contrast,1e-6)
        v=float(np.median(ratios[train]))
        if not .26<v<.69 or abs(v-issue['opacity'])>.05:return
        if (abs(ratios[test]-v)<.09).mean()<.9:return
        err=abs(m-bg-v*diff).mean(2)
        if err.mean()>.021 or cv2.blur(err,(9,9)).max()>.045:return
        for side in (err[:3],err[-3:],err[:,:3],err[:,-3:]):
            if side.mean()>.031:return
        alpha.append(v)
    if max(alpha)-min(alpha)>.025:return
    result=images.clone()
    for i in range(a,b):
        result[i,t:d,l:r]=torch.lerp(images[a-1,t:d,l:r],images[b,t:d,l:r],(i-a+1)/(b-a+1))
    issue.update(action='replace',pixels=[l,t,r,d],source='verified_steady')
    report['fixed'].append([row['segment_index'],a,b,issue['reference'],'verified_steady'])
    return result
