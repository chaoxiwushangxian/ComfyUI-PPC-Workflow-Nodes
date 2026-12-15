"""Brief, rectangular reference leakage in a locked close-up."""
import re,torch,cv2,numpy as np
from .middle import eligible
from .bounds import boundaries,maximum
def proposals(x,edge=False):
 n,h,w,_=x.shape
 small=x[:,::4,::4].astype(np.int16)
 d=np.diff(small,axis=0)
 high=np.maximum.reduce((np.abs(d[...,0]),np.abs(d[...,1]),np.abs(d[...,2])))
 hits=(high>16).mean((1,2))
 seen=[[],[]]
 extra=[]
 for a in np.flatnonzero(hits>.016)+1:
  margin=2 if edge else 5
  if a<margin or a+margin>=n:continue
  for b in range(a+1,min(a+5,n-margin+1)):
   if edge and min(a,n-b)>=5:continue
   if hits[b-1]<.016:continue
   shared=np.minimum(high[a-1],high[b-1])
   if (shared>16).mean()<.016:continue
   difference=np.abs(d[a-1]+d[b-1])
   stable=np.maximum.reduce((difference[...,0],difference[...,1],difference[...,2]))<16
   if ((shared>16)&stable).mean()<.016:continue
   strict=min(hits[a-1],hits[b-1])>.023 and ((shared>23)&stable).mean()>=.016
   delta=cv2.min(maximum(cv2.absdiff(x[a],x[a-1])),maximum(cv2.absdiff(x[b],x[b-1])))
   back=cv2.absdiff(x[b],x[a-1])
   extra.extend((int(a),int(b),*box) for box in boundaries(delta))
   if len(extra)>26:return []
   binary=((delta>18)&(maximum(back)<18)).astype('uint8')
   for weak in ([0,1] if strict else [1]):
    for box in rectangles(delta,binary,back,weak,h,w):
     if len(seen[weak])<=6:seen[weak].append((int(a),int(b),*box))
 found=list(dict.fromkeys(seen[0]+seen[1]))
 extra=[e for e in extra if e not in found]
 return [] if len(found)>6 or len(extra)>20 else extra+found
def rectangles(delta,binary,back,weak,h,w):
   both=(delta>(7 if weak else 15)).astype("uint8")
   blobs=cv2.connectedComponentsWithStats(cv2.morphologyEx(both if weak else binary,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)))[2][1:]
   ys=np.flatnonzero(both.sum(1)>=max(12,.59*both.sum(1).max()))
   xs=np.flatnonzero(both.sum(0)>=max(12,.59*both.sum(0).max()))
   if len(ys) and len(xs):
    l,t=xs.min(),ys.min()
    bw,bh=xs.max()+1-l,ys.max()+1-t
    stable=not weak or back[t:t+bh,l:l+bw].mean()<=5
    if stable and min(bw,bh)>=20 and .026<=bw*bh/(h*w)<=.55 and both[t:t+bh,l:l+bw].mean()>.64:
     yield tuple(map(int,(l,t,bw,bh)))

   for l,t,bw,bh,area in blobs:
    if min(bw,bh)<20 or not .026<=bw*bh/(h*w)<=.55 or area<.79*bw*bh:continue
    stable=not weak or back[t:t+bh,l:l+bw].mean()<=5
    if not stable or binary[t:t+bh,l:l+bw].mean()<(.32 if weak else .54):continue
    yield tuple(map(int,(l,t,bw,bh)))

def match(base,observed,refs):
 h,w=base.shape[:2];e=observed-base
 for name,ref in refs.items():
  if not name.startswith('ref_') or not torch.is_tensor(ref) or ref.ndim!=4 or len(ref)!=1 or min(ref.shape[1:3])<24 or ref.shape[-1]!=3:continue
  r=torch.nn.functional.interpolate(ref.detach().permute(0,3,1,2).float(),size=(h,w),mode='area')[0].permute(1,2,0).cpu().numpy()*255
  if not np.isfinite(r).all() or r.std((0,1)).mean()<20:continue
  diff=r-base
  alpha=float((diff*e).sum()/max(1.,float((diff**2).sum())))
  if not .28<alpha<1.06:continue
  residue=observed-(base+alpha*diff)
  if np.mean(np.abs(residue))>min(10,.20*np.mean(np.abs(e))):continue
  if cv2.blur(np.abs(residue).mean(2),(8,8)).max()>36:continue
  return name,alpha
def screen(images,preview,row,script,refs,report):
 if not refs or not eligible(row,script) or row.get('fps',24)!=24 or row.get('keep_count')!=len(images) or len(images)<12:return images
 if re.search(r'(?i)字幕|叠图|叠加|贴纸|角标|水印|标志|标识|图标|画中画|半屏|拼贴|海报|卡片|特效|展示图|包装文字|subtitle|caption|sticker|overlay|logo|watermark|collage|inset|title|banner|panel|split|pop.up|badge|icon|label|text appears',script):return images
 from .grid import repair
 restored=repair(images,row,refs,report)
 if restored is not None:return restored
 x=preview.detach().mul(255).round().clamp(0,255).byte().numpy()
 candidate=_check(images,x,row,refs,report,False)
 if candidate is images and report.get('overlay',{}).get('source')=='texture_profile':
  from .profile_check import steady
  verified=steady(images,x,row,refs,report)
  if verified is not None:return verified
 issue=report.get("overlay")
 if candidate is images and issue and issue.get("action")=="review" and not report.get("fixed"):
  a,b=issue["start"],issue["end"]
  if "rect" in issue and (min(a,len(images)-b)<5 or issue.get("source") not in ("weak_edge_review","texture_only")) and 2<=min(a,len(images)-b) and .26<issue.get("opacity",0)<.69:
   from .detail import invert_patch
   l,t,w,h=issue["rect"]
   H,W=images.shape[1:3]
   ph,pw=x.shape[1:3]
   box=round(l*W/pw),round(t*H/ph),round((l+w)*W/pw),round((t+h)*H/ph)
   recovered=invert_patch(images,refs[issue["reference"]],a,b,box,issue["opacity"])
   if recovered is None:
    from .detail import locate_native
    refined=locate_native(images,a,b,box)
    if refined:
     if refined!=box:
      from .unmix import recover
      recovered=recover(images,refs[issue["reference"]],a,b,refined)
     box=refined
     if recovered is None:recovered=invert_patch(images,refs[issue["reference"]],a,b,box,issue["opacity"],verified_edges=True)
   if recovered is not None:
    left,top,right,bottom=box
    y=images.clone()
    y[a:b,top:bottom,left:right]=recovered[0]
    issue.update(action="replace",pixels=list(box),source="detail_inverse",alpha=recovered[1])
    report["fixed"].append([row["segment_index"],a,b,issue["reference"],"detail_inverse"])
    return y
 if candidate is images and not report.get("overlay"):
  from .lines566 import scan
  hit=scan(images,refs,x)
  if hit:
   report["overlay"]=hit
   if not report.get("probe_only"):
    from .side import restore
    result=restore(images,refs[hit["reference"]],hit)
    if result is not None:
     a,b=hit["start"],hit["end"]
     l,t,r,d=hit["native_bounds"]
     y=images.clone()
     y[a:b,t:d,l:r]=result[0]
     hit.update(action="replace",pixels=[l,t,r,d],alpha=result[1],source="sides_inverse")
     report["fixed"].append([row["segment_index"],a,b,hit["reference"],"sides_inverse"])
     return y
 return candidate

def _check(images,x,row,refs,report,edge):
 if edge and len(x)>18:
  found=proposals(x[:10],True)
  found=[r for r in found if r[0]<5]
  found.extend((a+len(x)-10,b+len(x)-10,*r) for a,b,*r in proposals(x[-10:],True) if b>5)
 else:found=proposals(x,edge)
 accepted={}
 for a,b,l,t,w,h in found:

  z=x[:,t:t+h,l:l+w]
  base=(z[a-1].astype("f")+z[b])*.5
  proof=match(base,z[a],refs)
  if proof:accepted[(a,b)]=(l,t,w,h,z,base,proof)
 if not accepted:
  from .bounds import transparent
  for a,b,l,t,w,h in found:
   z=x[:,t:t+h,l:l+w]
   base=(z[a-1].astype("f")+z[b])*.5
   proof=transparent(z,a,b,base,refs)
   if proof:accepted[(a,b)]=(l,t,w,h,z,base,proof)
 if not accepted:
  if edge:
   if report.get('overlay'):return images
   from .edges import local
   hits=[];missing=[]
   for part,offset in [(x[:10],0),(x[-10:],len(x)-10)]:
    jumps=np.diff(part[:,::4,::4].astype(np.int16),axis=0)
    active=np.flatnonzero((np.abs(jumps).max(3)>10).mean((1,2))>.01)+1
    pairs=[]
    for i in active:
     for j in active:
      if not (2<=i<j<=8 and j-i<=4 and min(i+offset,len(x)-offset-j)<5):continue
      ratio=((jumps[i-1]*jumps[j-1].astype(np.int32)).min(2)<-144).mean()
      if .016<ratio<.57:pairs.append((ratio,int(i),int(j)))
    if not pairs:continue
    strength,a,b=max(pairs)
    hit=local(part,a,b,refs)
    if not hit and len(refs)<=12 and part.shape[1]*part.shape[2]<=96000:
     # Rank the returning pixels instead of counting all movement in the window.
     def rank(pair):
      _,i,j=pair
      f=jumps[i-1].astype('i')
      g=-jumps[j-1].astype('i')
      v=np.minimum(np.abs(f),np.abs(g))-np.abs(f-g)
      stable=np.where(f*g>0,v,0).max(2)
      return float(np.clip(stable-14,0,56).mean()),i,j
     score,a,b=max(map(rank,pairs))
     if score<.32:continue
     from .profile_check import scan
     hit=scan(part,a,b,refs)
     if not hit and score>.7:missing.append((a+offset,b+offset))
    if hit:hits.append(dict(hit,start=a+offset,end=b+offset))
   if not hits and missing:
    from .detail import search
    H,W=images.shape[1:3]
    ph,pw=x.shape[1:3]
    for a,b in missing:
     native=search(images,a,b,refs)
     if native:
      (l,t,r,d),name,alpha=native
      hits.append(dict(start=a,end=b,reference=name,opacity=round(alpha,3),action="review",source="native_edges",rect=[round(l*pw/W),round(t*ph/H),round(r*pw/W)-round(l*pw/W),round(d*ph/H)-round(t*ph/H)]))
   if len(hits)==1:report['overlay']=hits[0]
   return images
  from .residual import residual
  issue=residual(x,refs,match)
  if issue is None:
   from .projection import locate
   issue=locate(x,refs)
  if issue:
   report['overlay']=issue
   if issue.get('source') in ('weak_edge_review','texture_only'):return images
   a=issue['start'];b=issue['end'];l,t,w,h=issue['rect']
   H,W=images.shape[1:3];ph,pw=x.shape[1:3]
   bounds=round(l*W/pw),round(t*H/ph),round((l+w)*W/pw),round((t+h)*H/ph)
   restored=None
   if .25<issue['opacity']<.70:
    from .unmix import recover
    res=recover(images,refs[issue['reference']],a,b,bounds)
    if res is not None:restored=res[0]
   elif issue['opacity']>.965 and b-a<=3:
    from .trajectory import reconstruct
    restored=reconstruct(images,refs[issue['reference']],a,b,bounds)
   if restored is not None:
    y=images.clone()
    left,top,right,bottom=bounds
    y[a:b,top:bottom,left:right]=restored
    issue.update(action='replace',pixels=list(bounds))
    report['fixed'].append([row['segment_index'],a,b,issue['reference'],'checked_local_overlay'])
    return y
  # Never displace a prior decision, including manual review.
  if not issue:return _check(images,x,row,refs,report,True)
  return images
 if len(accepted)!=1:return images
 (a,b),(l,t,w,h,z,base,proof)=accepted.popitem()
 issue=dict(start=a,end=b,rect=[l,t,w,h],reference=proof[0],opacity=round(proof[1],3),action='review')
 report['overlay']=issue
 strict=len(proof)==2
 if strict and any(not match(base,z[k],{proof[0]:refs[proof[0]]}) for k in range(a+1,b)):
  from .bounds import transparent
  if not transparent(z,a,b,base,{proof[0]:refs[proof[0]]}):return images
  strict=False
 H,W=images.shape[1:3]
 ph,pw=x.shape[1:3]
 L,T=max(0,int(l*W/pw)-1),max(0,int(t*H/ph)-1)
 R,B=min(W,int(np.ceil((l+w)*W/pw))+1),min(H,int(np.ceil((t+h)*H/ph))+1)
 patch=images[a-2:b+2,T:B,L:R].detach().float()
 if not torch.isfinite(patch).all():return images
 for i,j in [(0,1),(1,-2),(-2,-1)]:
  d=(patch[i]-patch[j]).abs().mean(-1)
  if not strict or d.mean()>.018 or torch.nn.functional.avg_pool2d(d[None,None],8,4).max()>.08:
   if strict and .967<=proof[1]<=1.04 and b-a<=3:
    from .trajectory import reconstruct
    box=round(l*W/pw),round(t*H/ph),round((l+w)*W/pw),round((t+h)*H/ph)
    restored=reconstruct(images,refs[proof[0]],a,b,box)
    if restored is None:return images
    left,top,right,bottom=box
    y=images.clone()
    y[a:b,top:bottom,left:right]=restored
    issue.update(action='replace',pixels=list(box))
    report['fixed'].append([row['segment_index'],a,b,proof[0],'tracked_overlay'])
    return y
   if not .25<proof[1]<.73:return images
   from .unmix import recover
   left,top,right,bottom=round(l*W/pw),round(t*H/ph),round((l+w)*W/pw),round((t+h)*H/ph)
   result=recover(images,refs[proof[0]],a,b,(left,top,right,bottom))
   if result is None:return images
   y=images.clone()
   y[a:b,top:bottom,left:right]=result[0]
   issue.update(action='replace',pixels=[left,top,right,bottom],alpha=result[1])
   report['fixed'].append([row['segment_index'],a,b,proof[0],'invert_overlay'])
   return y
 from .detail import locate_native
 precise=locate_native(images,a,b,(L,T,R,B))
 if precise:
  left,top,right,bottom=precise
  if L<=left<right<=R and T<=top<bottom<=B:
   L,T,R,B=precise
   patch=images[a-2:b+2,T:B,L:R].detach().float()
 y=images.clone()
 for k in range(a,b):
  y[k,T:B,L:R]=torch.lerp(patch[1],patch[-2],(k-a+1)/(b-a+1))
 issue.update(action='replace',pixels=[L,T,R,B])
 report['fixed'].append([row['segment_index'],a,b,proof[0],'local_overlay'])
 return y
