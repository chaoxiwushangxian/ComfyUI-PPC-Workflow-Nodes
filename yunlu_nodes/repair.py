from .fragment_check import PPCBindSegment, PPCVerifySegments, PixelMismatch, bind, require
from pathlib import Path
import numpy as np
import json
import subprocess,uuid
def rgb_buffer(a,buf):
 lo,hi=a.min(),a.max()
 require(np.isfinite(lo) and np.isfinite(hi))
 if lo<0 or hi>1:
  a=np.clip(a,0,1)
 np.multiply(a,np.float32(255),out=buf,casting='unsafe')
 return memoryview(buf).cast('B')

def repair(state,images,root):
 try:return bind(state,images,root)
 except PixelMismatch:pass
 # Only the exact tensor passed to the encoder is authoritative.
 n,h,w,c=images.shape
 require(c==3 and h%2==w%2==0 and n>0)
 path=Path(root)/('selflift_auto_segment_'+uuid.uuid4().hex+'.mp4')

 with subprocess.Popen(['ffmpeg','-nostdin','-v','error','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt','rgb24','-r','24','-i','pipe:0','-an','-threads','4','-c:v','libx264','-crf','12','-pix_fmt','yuv420p','-n',str(path)],stdin=subprocess.PIPE) as proc:
   try:
    buf=np.empty((h,w,c),dtype=np.uint8)
    for frame in images:
     a=frame.detach().cpu().float().numpy()
     require(proc.stdin.write(rgb_buffer(a,buf))==buf.nbytes)
    proc.stdin.close()
    require(proc.wait(timeout=60)==0)
   finally:
    if proc.poll() is None:proc.kill()
 s=json.loads(state)
 s['paths'][-1]='output/'+path.name
 return bind(json.dumps(s),images,root)
class PPCRepairEncodedSegment(PPCBindSegment):
 def run(self,state,images):
  import folder_paths
  return (repair(state,images,folder_paths.get_output_directory()),)
NODE_CLASS_MAPPINGS={'PPCRepairEncodedSegment':PPCRepairEncodedSegment,'PPCVerifySegments':PPCVerifySegments}
