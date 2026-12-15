from .bounds import maximum,boundaries,transparent
import cv2,numpy as np
def residual(x,refs,match):
 # Rank transients by colour reversals. Subtract neighbouring motion to locate a temporary rectangle.
 d=np.diff(x[:,::4,::4].astype('int16'),axis=0)
 candidates=[]
 for a in range(5,len(x)-5):
  for b in range(a+1,min(len(x)-4,a+5)):
   q=np.minimum(abs(d[a-1]),abs(d[b-1]))-abs(d[a-1]+d[b-1])//2
   strength=(q.max(2)>12).mean()
   if strength>.008:candidates.append((strength,a,b))
 found={}
 for _,a,b in sorted(candidates,reverse=True)[:6]:
  u=cv2.min(maximum(cv2.absdiff(x[a],x[a-1])),maximum(cv2.absdiff(x[b],x[b-1])))
  motion=maximum(cv2.absdiff(x[b],x[a-1]))
  edge1=maximum(cv2.absdiff(x[a-1],x[a-2]))
  edge2=maximum(cv2.absdiff(x[b+1],x[b]))
  regions=set()
  for m in [motion,cv2.max(edge1,edge2)]:
   regions.update(boundaries(cv2.subtract(u,m)))
  for l,t,w,h in sorted(regions):
   z=x[:,t:t+h,l:l+w]
   base=(z[a-1].astype('f')+z[b])*.5
   proof=transparent(z,a,b,base,refs)
   if proof is None:
    proof=match(base,z[a],refs)
    if not proof or not all(match(base,z[k],{proof[0]:refs[proof[0]]}) for k in range(a+1,b)):continue
   found[a,b,l,t,w,h]=proof
 if len(found)==1:
  (a,b,l,t,w,h),proof=next(iter(found.items()))
  return dict(start=a,end=b,rect=[l,t,w,h],reference=proof[0],opacity=round(proof[1],3),action='review',source='motion_residual')
