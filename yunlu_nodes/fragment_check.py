import hashlib,json,re
from pathlib import Path
import numpy as np
KEY='_verified_segments'
def require(ok):
 if not ok:raise ValueError('fragment integrity mismatch')
def pathof(root,name):
 require(re.fullmatch(r'output/selflift_auto_segment_[A-Za-z0-9_-]+\.mp4',name))
 p=Path(root).resolve(strict=True)/name.split('/')[1]
 require(p.resolve(strict=True)==p and p.is_file())
 return p
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(262144),b''):h.update(b)
 return h.hexdigest()
def signature(name,row):
 return hashlib.sha256(json.dumps([name,row],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def inspect(s,root,final):
 paths,rows,proof=s['paths'],s['records'],s.get(KEY,[])
 require(len(paths)==len(rows)==len(set(paths))==len(proof)+int(not final) and len(paths)>0)
 offset=0
 for i,(name,row) in enumerate(zip(paths,rows)):
  require(row['segment_index']==i and row['output_start']==offset and row['keep_count']>0)
  offset+=row['keep_count']
  if i<len(proof):
   require(proof[i][0]==signature(name,row))
   if final:require(sha(pathof(root,name))==proof[i][1])
def displaced(truth,seen,other,error):
 import cv2
 distance=cv2.norm(other,seen,cv2.NORM_L1)/truth.size
 if distance>.66*error or error-distance<.45:return False
 energy=cv2.resize((truth-other)**2,(8,12),interpolation=cv2.INTER_AREA)
 residual=cv2.resize((seen-other)**2,(8,12),interpolation=cv2.INTER_AREA)
 active=energy>3.5
 return active.sum()>=3 and np.mean(residual[active]<energy[active]*.42)>.80

def color_check(record):
 # Temporal evidence requires an independently encoded source, not just a
 # similar average colour. Exclude global codec bias and sustained drift.
 if len(record)<4:return
 data=np.asarray(record,dtype=np.float32)
 truth,decoded=data[:,0],data[:,1]
 ref=truth.mean(axis=(1,2))
 seen=decoded.mean(axis=(1,2))
 residual=seen-ref
 bias=np.median(residual,axis=0)
 aligned=seen-bias
 errors=np.abs(residual-bias).max(axis=1)
 indices=np.flatnonzero((errors>=4) & (np.abs(residual).max(axis=1)>=4))
 if not indices.size:return
 for run in np.split(indices,np.where(np.diff(indices)>1)[0]+1):
  if len(run)>4:continue
  around=[k for k in (run[0]-1,run[-1]+1) if 0<=k<len(record)]
  if not around or errors[around].max()>2.5:continue
  for i in run:
   tol=min(2.,errors[i]*.32)
   matches=np.flatnonzero((np.abs(ref-aligned[i]).max(axis=1)<=tol) &
                         (np.abs(seen-seen[i]).max(axis=1)<=tol) & (errors<=2.5))
   for j in matches:
    # Confirm that the other picture also explains the spatial error.
    dist=np.abs(decoded[i]-truth[i]-bias).mean()
    if (np.abs(decoded[i]-truth[j]-bias).mean()<dist*.55 and
        np.abs(decoded[i]-decoded[j]).mean()<dist*.55):
     raise PixelMismatch(f'encoded colour mismatch at frame {i}')



def temporal_descriptor(centered):
 import cv2
 # Mean absolute error of a pooled image is a lower bound on the original.
 # The two descriptors separately bound distance, not a weighted similarity.
 return np.stack([cv2.resize(x,(8,12),interpolation=cv2.INTER_AREA).ravel()
                  for x in (centered,np.abs(centered))])

def temporal_check(batch,uncertain):
 if not uncertain:return
 # One byte per pixel per gray thumbnail; no second video decode or GPU cache.
 descriptors=np.stack([temporal_descriptor(centered_view(x)) for x in batch])
 for pos,gray,error in uncertain:
  seen=centered_view(gray)
  limit=min(.66*error,error-.45)
  lower=np.abs(descriptors-temporal_descriptor(seen)).mean(axis=2).max(axis=1)
  # Account for float32 reductions. Exact spatial check still decides each hit.
  hits=np.flatnonzero(lower<=limit+.001)
  expected=centered_view(batch[pos])
  for i in hits:
   if i==pos:continue
   if displaced(expected,seen,centered_view(batch[i]),error):
    kind='advance' if i>pos else 'replay'
    delta='lead' if i>pos else 'lag'
    raise PixelMismatch(f'encoded {kind} at frame {pos} {delta} {abs(int(i)-pos)}')

def centered_view(gray):
 v=gray.astype('f')
 return v-v.mean()


def bind(state,images,root):
 import cv2
 s=json.loads(state)
 inspect(s,root,False)
 name,row=s['paths'][-1],s['records'][-1]
 p=pathof(root,name)
 digest=sha(p)
 require(len(images)==row['keep_count'])
 cap=cv2.VideoCapture(str(p))
 try:
  require(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-24)<.001)
  batch=[];uncertain=[];colors=[]
  for pos,img in enumerate(images):
   ok,bgr=cap.read()
   require(ok and tuple(img.shape)==bgr.shape)
   if hasattr(img,'detach'):img=img.detach().cpu().float().numpy()
   # Compare over at least one complete 4:2:0 chroma cell per sample.
   size=(min(160,bgr.shape[1]//2),min(240,bgr.shape[0]//2))
   ref=cv2.resize(img,size,interpolation=cv2.INTER_AREA)
   if ref.dtype!=np.uint8:
    require(np.isfinite(ref).all())
    ref=np.clip(np.rint(ref*255),0,255).astype(np.uint8)
   out=cv2.resize(bgr,size,interpolation=cv2.INTER_AREA)
   diff=cv2.absdiff(out[:,:,::-1],ref)
   if diff.mean()>=10 or cv2.blur(diff,(6,6)).max()>=24:
    raise PixelMismatch('encoded image differs at frame '+str(int(cap.get(cv2.CAP_PROP_POS_FRAMES))-1))
   # Check temporal identity only against images in this same trusted batch.
   gray=cv2.resize(cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY),(80,120),interpolation=cv2.INTER_AREA)
   actual=cv2.resize(cv2.cvtColor(out,cv2.COLOR_BGR2GRAY),(80,120),interpolation=cv2.INTER_AREA)
   colors.append((cv2.resize(ref,(8,12),interpolation=cv2.INTER_AREA),cv2.resize(out,(8,12),interpolation=cv2.INTER_AREA)[:,:,::-1]))
   batch.append(gray)
   error=cv2.norm(centered_view(gray),centered_view(actual),cv2.NORM_L1)/gray.size
   if error>.85:uncertain.append((pos,actual,error))
  require(not cap.read()[0])
  temporal_check(batch,uncertain)
  color_check(colors)
 finally:cap.release()
 require(digest==sha(p))
 s.setdefault(KEY,[]).append([signature(name,row),digest])
 return json.dumps(s)
def verify(state,root):
 s=json.loads(state)
 inspect(s,root,True)
 del s[KEY]
 return json.dumps(s)
class PPCBindSegment:
 RETURN_TYPES=('STRING',)
 CATEGORY='PPC/Shot isolation'
 FUNCTION='run'
 @classmethod
 def INPUT_TYPES(cls):return {'required':{'state':('STRING',{'forceInput':True}),'images':('IMAGE',)}}
 @classmethod
 def IS_CHANGED(cls,**kwargs):return float('nan')
 def run(self,state,images):
  import folder_paths
  return (bind(state,images,folder_paths.get_output_directory()),)
class PPCVerifySegments(PPCBindSegment):
 @classmethod
 def INPUT_TYPES(cls):return {'required':{'state':('STRING',{'forceInput':True})}}
 def run(self,state):
  import folder_paths
  return (verify(state,folder_paths.get_output_directory()),)
class PixelMismatch(ValueError):pass
NODE_CLASS_MAPPINGS={c.__name__:c for c in (PPCBindSegment,PPCVerifySegments)}
