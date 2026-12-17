import re,math,json
import torch
import torch.nn.functional as F
def preview(images):
 out=[]
 for batch in images.split(6):
  v=F.interpolate(batch.permute(0,3,1,2).float(),(228,126),mode='area')
  if not torch.isfinite(v).all():raise ValueError('nonfinite')
  out.append(v.mul(255).round().clamp_(0,255).byte().permute(0,2,3,1).cpu())
 return torch.cat(out).numpy()
def eligible(text,n,m):
 if n not in (56,73,90,107) or m not in (48,56,72,73,90,96,107):return False
 if not re.search(r'(?i)off-screen narrator.*?<Audio 1>',text) or len(re.findall(r'<d>[^<>]+</d>',text))!=1:return False
 v=re.sub('<d>[^<>]+</d>','',text)
 if not re.search(r'(?is)non_diegetic_music:\s*(?:N/A|None)\.\s*\Z',v):return False
 if re.search(r'(?i)\b(?:handheld|intentional|speed ramp|jump cut|snap cut|cut at|cut on|match cut|watermark|final frame|ending frame|time code|slide|glide|dolly|rack focus|sticker|inset)\b|第\s*\d+\s*帧|秒后|切点|指定|片尾|最后一帧|手持|放大|缩小|水印|贴纸|掀开|倾斜|提起|特效|变化',v):return False
 if re.search(r'(?i)subtitles?|change angle|switch|camera moves|spins?|rotate|morph|frame by frame|animated|steam|splash|pour|flowing|hands enter|moving|approach|animation|change focus|shake|reflection|light change|shadow moves|swing|blink|wobble|opens?\s+the|closes?\s+the|rolls?|lift|refocus|intro|outro|timecode|镜头移动|旋转|水流|光影变化|晃动|展示过程',v):return False
 if not re.search(r'(?im)^\[Shot 1\]\s*(?:Medium|Wide)\b',v):return False
 hold=re.search(r'(?im)^\[Shot 2\]\s*(?:Hold for ([234]) seconds\.\s*)?Close-up\b[^\n]+same angle\.[^\n]*No dialogue\.',v)
 return bool(hold and (not hold[1] or int(hold[1])*24==m))

class PPCStillBoundaryGuard:
 RETURN_TYPES=('IMAGE','STRING')
 FUNCTION='run'
 CATEGORY='PPC/Shot isolation'
 @classmethod
 def INPUT_TYPES(cls):
  return {'required':{'images':('IMAGE',),'first':('INT',{'forceInput':True}),'second':('INT',{'forceInput':True}),'source':('STRING',{'forceInput':True}),'selected':('BOOLEAN',{'forceInput':True}),'enabled':('BOOLEAN',{'default':False})},
          'optional':{'local_retime':('BOOLEAN',{'default':False})}}
 def run(self,images,first,second,source,selected,enabled,local_retime=False):
  def skip(reason):return images,json.dumps({'status':reason})
  if selected is not True or enabled is not True:return skip('inactive')
  if type(first)!=int or type(second)!=int or first+second!=len(images):return skip('clock_mismatch')
  if not eligible(source,first,second):return skip('protected')
  if images.ndim!=4 or images.shape[-1]!=3 or not images.is_floating_point():return skip('format')
  from .seam import plan,analyse
  edges=[0,first,first+second]
  x=preview(images)
  result=plan(x,edges,source,trusted_still=True,protected=False,local_retime=local_retime)
  mapping=result['mapping']
  if mapping is None:return skip('review' if result['events'] else 'unchanged')
  # Keep the original clip untouched. Interpolate only between approved same-shot samples.
  y=images.clone()
  for i,value in enumerate(mapping):
   if value==i:continue
   a,b,w=value if isinstance(value,list) else (math.floor(value),math.ceil(value),value%1)
   if not (0<=a<=b<len(images) and 0<=w<=1):return skip('unsafe_mapping')
   y[i].copy_(torch.lerp(images[a],images[b],w))
  events,d=analyse(preview(y),edges)
  if events or int(d.argmax())!=first:return skip('failed_recheck')
  return y,json.dumps({'status':'aligned','events':result['events'],'cut':first})
NODE_CLASS_MAPPINGS={'PPCStillBoundaryGuard':PPCStillBoundaryGuard}
