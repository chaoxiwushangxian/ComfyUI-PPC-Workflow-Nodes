import cv2
import numpy as np
import re
def magnification(a,b):
 def edge(x):return cv2.GaussianBlur(cv2.Canny(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),35,90),(5,5),1.1)
 a,b=edge(a),edge(b)
 if min(np.count_nonzero(a),np.count_nonzero(b))<180:return None
 out=[]
 for z in np.arange(1.,2.31,.025):
  src=cv2.resize(a,None,fx=z,fy=z)
  _,v,_,p=cv2.minMaxLoc(cv2.matchTemplate(src,b,cv2.TM_CCORR_NORMED))
  out.append((v,z))
 v,z=max(out)
 return (round(v,3),round(float(z),3))
def analyse(x,edges):
 if edges[0]!=0 or edges[-1]!=len(x) or min(np.diff(edges))<20:raise ValueError('clock')
 d=np.r_[0,np.abs(np.diff(x.astype('f'),axis=0)).mean((1,2,3))]
 def dist(i,j):return float(cv2.absdiff(x[i],x[j]).mean())
 peaks=[]
 for i in range(4,len(x)):
  noise=np.median(d[max(1,i-9):i].tolist()+d[i+1:i+10].tolist())
  if d[i]>=max(4,noise*7):peaks.append(i)
 found=[];used=set()
 for t in edges[1:-1]:
  near=[p for p in peaks if abs(p-t)<=6]
  if len(near)!=1:found.append(('uncertain',t,t));continue
  i=near[0];used.add(i)
  if i==t:continue
  found.append(('early' if i<t else 'carry',t,i))
 for i in peaks:
  if i in used:continue
  j=next((p for p in peaks if p>i),len(x))
  if i>=len(x)-6:
   a=magnification(x[i-1],x[i]);b=magnification(x[i-3],x[-1])
   ok=a and b and min(a[0],b[0])>.84 and min(a[1],b[1])>=1.45 and abs(a[1]-b[1])<.06
   found.append(('tail_scale' if ok else 'unknown_tail',i,len(x)))
  elif j-i<=6 and j not in used and j<len(x) and dist(i-1,j)<min(3,.24*min(d[i],d[j])):
   found.append(('flash',i,j));used.add(j)
  else:found.append(('unclassified',i,j))
 return found,d
def plan(x,edges,text,*,trusted_still=False,protected=True,fps=24,local_retime=False):
 events,d=analyse(x,edges)
 result={'events':events,'mapping':None}
 if not events or fps!=24 or not trusted_still or protected:return result
 scene=re.sub(r'(?is)<d>.*?</d>','',text)
 if not re.search(r'(?i)no people.{0,10}hands|无人且无手',scene):return result
 if not re.search(r'(?i)off.screen narrator|画外音|旁白',scene):return result
 if len(re.findall(r'(?mi)^\[Shot \d+\]',scene))!=len(edges)-1:return result
 if re.search(r'(?i)first frame|last frame|end card|zoom|push|pull|tilt|whip|flash|montage|transition|insert|cutaway|certificate|illustration|fade|time.lapse|motion|rotat|pan\b|caption|subtitle|before the cut|early cut|freeze|turns?|moves?|首帧|尾帧|推近|拉远|证书|插画|授权|快切|闪回|转场|渐隐|提前|字幕|定格|回放|摇镜|旋转|移动',scene):return result
 if len(events)!=1:return result
 kind,t,i=events[0]
 if kind not in ('early','carry','tail_scale','flash') or abs(i-t)>4:return result
 # Only a known two-shot boundary may be retimed locally. Never sample across it.
 local=local_retime is True and len(edges)==3 and kind in ('early','carry')
 if local:
  if int(d.argmax())!=i or t!=edges[1]:return result
  lo,hi=min(t,i)-12,max(t,i)+12
  if lo<12 or hi>len(x)-12:return result
 src=edges.copy()
 if kind in ('early','carry'):src[src.index(t)]=i
 if kind=='tail_scale':src[-1]=t
 mapping=[]
 for l,r,a,b in zip(edges,edges[1:],src,src[1:]):
  good=[k for k in range(a,b) if kind!='flash' or not t<=k<i]
  if len(good)<24:return result
  v=x[good].astype('f')
  # A slow continuous move must also abstain, even if adjacent frames are similar.
  if max(np.abs(np.diff(v,axis=0)).mean((1,2,3)))>2 or np.abs(v-v[0]).mean((1,2,3)).max()>3:return result
  drift=np.abs(v-v[0]).mean(3)
  if (drift.max(0)>35).mean()>.035:return result
  if local:
   # Keep whole-shot motion limits. Check finer motion only in the pixels we resample.
   start,end=max(a,lo),min(b,hi)
   region=x[start:end].astype('f')
   drift=np.abs(region-region[0]).mean(3)
  if any(cv2.blur(frame,(5,5)).max()>24 for frame in drift):return result
  if local:
   left,right=max(l,lo),min(r,hi)
   mapping.extend(range(l,left))
   mapping.extend(np.linspace(start,end-1,right-left).tolist())
   mapping.extend(range(right,r))
   continue
  mapping.extend(np.interp(np.linspace(0,len(good)-1,r-l),np.arange(len(good)),good).tolist())
  if kind=='flash' and a<=t<b:
   # Do not interpolate through a missing frame.
   mapping[l:r]=[float(k) if not t<=k<i else [t-1,i,(k-t+1)/(i-t+1)] for k in range(l,r)]
 result['mapping']=mapping
 return result
