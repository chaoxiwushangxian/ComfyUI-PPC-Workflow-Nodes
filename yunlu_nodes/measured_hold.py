"""Restore only confirmed dry holds using cells from one uninterrupted take."""
import numpy as np
import cv2
import re
from .spoken_blocks import PPCSpokenBlocksV1
def _frame(frame,p):
    if len(p.shape)!=2 or p.shape[0]<468 or p.shape[1]!=2 or not np.isfinite(p).all():return
    ax=p[263]-p[33];s=float(np.linalg.norm(ax))
    if s<64 or ax[0]/s < .91:return
    basis=np.array([ax,[-ax[1],ax[0]]],np.float32)/s
    center=(p[61]+p[291])*.5
    face=(p-center)@basis.T/s;w=face[291,0]-face[61,0];gap=(face[14,1]-face[13,1])/w if w else 2
    if not (.29<w<.76 and abs(face[1,0])<.17 and -.03<gap<.56):return
    ext=int(np.ceil(.55*s))
    if min(*center,frame.shape[1]-center[0],frame.shape[0]-center[1])<ext+2:return
    # Compare texture and temporal changes on a common grid. Keep the interior from one source, no dissolved teeth.
    y,x=np.mgrid[-23:23,-42:42];mx=np.float32((np.stack([x,y],-1)@basis)*(s/105)+center)
    sample=cv2.remap(frame,mx,None,cv2.INTER_LINEAR)
    gr=cv2.cvtColor(sample,cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp=np.mean(np.abs(gr-cv2.GaussianBlur(gr,(5,5),.9)))
    return center,basis,s,face[[1,2,33,263,61,291],:].reshape(-1),float(w),float(gap),gr,float(hp)
def _select(info,l,r,terminal=False):
    if not all(info[i]is not None for i in range(l-2,min(len(info),r+2))):return
    a=l;b=r
    def same(i,j):
        u,t=info[i],info[j]
        return (u is not None and t is not None and np.linalg.norm(u[0]-t[0])<.22*u[2] and abs(u[2]/t[2]-1)<.10 and np.linalg.norm(u[3][:4]-t[3][:4])<.145)
    if not all(same(i,i+1)for i in range(l-2,min(len(info)-1,r+1))):return
    while a>0 and same(a-1,a) and l-a<96:a-=1
    while b<len(info)and same(b-1,b)and b-r<96:b+=1
    vals=info[a:b];gaps=np.array([v[5]for v in vals]);shape=np.stack([v[3]for v in vals]);scale=np.array([v[2]for v in vals])
    widths=np.array([v[4]for v in vals]);sharp=np.array([v[7]for v in vals]);thumb=np.stack([v[6]for v in vals])
    L=l-a;R=r-a
    # A long quiet region may include one shorter burst of articulation.
    # Require a sustained strong opening bracketed by two relaxations and visible independent motion.
    visible=gaps[L:R]
    moving=np.diff(np.r_[0,np.int8(visible>.12),0])
    bursts=list(zip(np.flatnonzero(moving==1),np.flatnonzero(moving==-1)))
    articulated=any(y-x>=6 and x>=2 and len(visible)-y>=2 and
                    max(visible[x-2:x])<.045 and max(visible[y:y+2])<.045
                    and (any(j-i>=2 and (j<x or i>y) for i,j in bursts)
                         or (x>=3 and len(visible)-y>=3 and min(visible[0],visible[-1])>.15)) for x,y in bursts)
    if (np.median(visible)<.065 and not articulated) or np.ptp(visible)<.085 or max(abs(np.diff(visible)))<.03:return
    if terminal:
        # Ignore simple settling, an open smile or a single small twitch. Require
        # visible articulation after the first closure in the measured tail.
        lows=np.flatnonzero(visible<.055)
        if not len(lows) or not any(
                i>=2 and i+4<len(visible) and max(visible[:i])>.115
                and np.sum(visible[i+1:]>.12)>=3 and visible[-1]<.09
                and np.max(visible[i+1:])>.175 for i in lows):return
    med=np.median(shape[L:R],axis=0)
    dist=np.linalg.norm(shape[:,:4]-med[:4],axis=1)
    reliable=(dist<.11)&(abs(scale/np.median(scale[L:R])-1)<.135)&(abs(widths-np.median(widths[L:R]))<.105)
    centerwidths=widths[L:R]
    if terminal:
        centerwidths=np.convolve(np.pad(centerwidths,2,mode="edge"),np.ones(5)/5,mode="valid")
    quiet=(reliable&(gaps>=-.015)&(gaps<.015)&(widths<=min(centerwidths)+.143)&(widths>=max(centerwidths)-.143))
    if not quiet.any():return
    quality=float(np.quantile(sharp[quiet],.65))
    if quality<.8:return
    quiet &= sharp>=quality*.92
    if not quiet.any():return
    # A single closed expression in the middle. Solve entry/exit jointly for that expression.
    ramp=min(3,(r-l-5)//2)
    if ramp<3:return
    def project(j):
        left=np.clip(1-(j-L+1)/(ramp+1),0,1)
        right=np.clip(1-(R-j)/(ramp+1),0,1)
        return max(.01,left*gaps[L-1],0 if terminal else right*gaps[R])
    path=np.array([L-1]);cost=np.zeros(1);hist=[]
    for j in range(L,R if terminal else R+1):
        core=L+ramp<=j<(R if terminal else R-ramp)
        if j==R:pick=np.array([R])
        elif core:pick=np.flatnonzero(quiet)
        else:
            pick=np.flatnonzero(reliable & (abs(widths-widths[j])<.144) & (np.abs(gaps-project(j))<.12) & (sharp>=.80*quality))
            if not len(pick):return
        if core and j>L+ramp:
            if not np.array_equal(path,pick):return
            cost+=dist[pick]*1.4
            hist.append((path,np.arange(len(path))));continue
        a0=thumb[path,::2,::2];b0=thumb[pick,::2,::2]
        diff=np.mean(np.abs(a0[:,None,:,:]-b0[None,:,:,:]),axis=(2,3))
        err=cost[:,None]+.13*diff+.035*np.maximum(0,diff-10)**2+12*np.abs(gaps[path,None]-gaps[None,pick])
        best=np.argmin(err,axis=0);cost=err[best,np.arange(len(pick))]
        if j<R:
            cost+=np.abs(gaps[pick]-project(j))*25+dist[pick]*4+np.abs(widths[pick]-widths[j])*4
        hist.append((path,best));path=pick
    chain=[int(path[np.argmin(cost)]+a)] if terminal else [];ix=int(np.argmin(cost))
    for path,best in reversed(hist):
        ix=int(best[ix]);chain.append(int(path[ix]+a))
    chosen=list(reversed(chain))[1:]
    assert len(chosen)==r-l
    return chosen
def apply(frames,points,pcm,l,r,*,authorized=False,sr=32000,fps=24,terminal=False):
    n=len(frames)
    if authorized is not True or fps!=24 or sr!=32000 or not(14<=r-l<=46 and l>=4 and (r==n if terminal else r<=n-4) and n<=430):return {}
    if len(points)!=n or pcm.ndim!=2 or pcm.shape[0] not in (1,2)or abs(pcm.shape[-1]-n*sr/fps)>2*sr/fps or not np.isfinite(pcm).all():return {}
    if np.max(np.abs(pcm[:,int(l*sr/fps):int(np.ceil(r*sr/fps))]))>.002:return {}
    if not all(len(f)==1 for f in points) or any(z.dtype!=np.uint8 or z.shape!=frames[0].shape for z in frames):return {}
    if not all(np.max(abs(pcm[:,int(i*sr/fps):int(j*sr/fps)]))>.02 for i,j in ([(max(0,l-12),l)] if terminal else [(max(0,l-12),l),(r,min(n,r+12))])):return {}
    thumb=np.stack([x[::10,::10,::].astype(np.int16)for x in frames])
    if np.max(np.mean(abs(np.diff(thumb,axis=0)),axis=(1,2,3)))>28:return {}
    info=[_frame(im,p[0]) for im,p in zip(frames,points)]
    donors=_select(info,l,r,terminal)
    if not donors:return {}
    output={}
    for k,j in enumerate(donors,l):
        img=frames[k];src=frames[j]
        c,basis,s,features,w,g,_,_=info[k];o,basis2,s2,features2,w2,g2,_,_=info[j]
        if terminal:
            if abs(w2-w)>.16:return {}
            if abs(w2-w)>.145 and (g>=.055 or np.linalg.norm(features[:4]-features2[:4])>.11):return {}
            w=float(np.mean([info[min(r-1,max(l,k+di))][4] for di in range(-2,3)]))
        if abs(s2/s-1)>.16 or abs(w2-w)>.145:return {}
        if k==j:continue
        xx,yy=np.round(c).astype(int);u=int(np.ceil(.54*s))
        reg=np.s_[yy-u:yy+u,xx-u:xx+u];y,x=np.mgrid[yy-u:yy+u,xx-u:xx+u]
        local=(np.stack([x,y],-1)-c)@basis.T/s
        loc=np.float32((local/[np.clip(w/w2,.93,1.07),1])@basis2*s2+o)
        tile=cv2.remap(src,loc,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
        rad=np.hypot(local[:,:,0]/(.58*max(w,w2)),local[:,:,1]/.205)
        if np.any((rad<1.37)&((loc[:,:,0]<2)|(loc[:,:,1]<2)|(loc[:,:,0]>img.shape[1]-3)|(loc[:,:,1]>img.shape[0]-3))):return {}
        band=(rad>=1.04)&(rad<=1.33)
        if not np.any(band):return {}
        color=np.median(img[reg][band].astype(float)-tile[band],axis=0)
        if np.max(abs(color))>20:return {}
        alpha=np.clip((1.37-rad)/.47,0,1)
        alpha=(alpha*alpha*(3-2*alpha))[...,None]
        new=np.clip(np.rint(img[reg]*(1-alpha)+(tile+color)*alpha),0,255).astype(np.uint8)
        output[k]=(reg,new,j)
    return output

def protect(images, audio, face_landmarks, window, queue, plan, authored):
    """Plan, pure speech track and image window must agree. Never write to a source tensor."""
    import torch
    identity = (images, 0)
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        return identity
    n, h, w, channels = images.shape
    if not images.is_floating_point() or channels != 3 or not 39 <= n <= 430 or type(window) is not int:
        return identity
    if not all(isinstance(t, str) and t for t in (authored, queue, plan)):
        return identity
    if re.search(r'(?i)\b(?:eats?|chews?|sips?|bites?|drinks?|laughs?|smiles?|yawns?|kiss(?:es)?|whistles?|blows?|occlu\w*|mask|singing|dancing|turns? away|profile|mouth open|covers? (?:her|his) mouth)\b|吃一口|咀嚼|大笑|遮住|喝一口|亲吻|\b(?:eat(?:en|ing)|chew(?:ed|ing)|sipp(?:ed|ing)|bit(?:ing|ten)|drink(?:ing)?|swallow\w*|laugh\w*|smil\w*|grin\w*|gigg\w*|yawn\w*|kiss\w*|whistl\w*|blow\w*|cough\w*|sneez\w*|smok\w*|lick\w*|masks?|masked|cropped mouth|pout\w*|open(?:s|ed|ing)? (?:her |his |the |their )?(?:lips|mouth)|(?:lips|mouth) (?:open\w*|part\w*)|part\w* (?:her |his |the |their )?lips|cover\w* (?:her |his |the |their )?(?:mouth|face)|side view|turn\w* away|look\w* away)\b|进食|喝|饮用|吞咽|吞下|吃着|食用|啃|咬|抿|品尝|舔|吹气|吹口哨|吹凉|笑|嘟嘴|哈欠|咳嗽|打喷嚏|张嘴|张口|嘴唇分开|嘴唇张开|口罩|挡住|捂嘴|捂着嘴|侧脸|背对|转过身', authored):
        return identity
    try:
        item = PPCSpokenBlocksV1()._prepare(True,window,n,plan,queue,authored)
        if not item or item[1] != 'voice':
            return identity
        length, spans = item[0]
        holds = [(a+b,c) for (_,a,b),(_,c,_) in zip(spans,spans[1:]) if c > a+b]

        terminal=False
        if not holds:
            import json
            description=json.loads(plan)
            segs=description['segments']
            if window+1!=len(segs) or not spans or description['output_frames']!=segs[-1]['output_start']+n:
                return identity
            head,sound=authored.split('overall_soundscape:')
            if not re.fullmatch(r"(?i)\s*(?:voice only|speech only|dialogue only|仅口播|仅人声)[.。]?(?:\s*(?:no (?:other (?:people[’']s )?|additional |extra )?(?:off[- ]?screen voices?|voice[- ]?overs?|narration|voices)|(?:不要|禁止|不允许|不得|没有)(?:额外的?)?(?:画外音|旁白))[.。!]?)?\s*",sound):
                return identity
            parts=re.split(r'(?m)^\[Shot ([1-9]|10)\]\n',head)
            if (parts[1::2]!=[str(i+1) for i in range(len(segs))]
                    or not re.fullmatch('(?:A|One) fixed (?:medium|medium close-up|wide) shot\\. The (?:host|presenter) faces the camera in the [a-zA-Z -]{2,74} of <Picture [12]>\\.(?: The (?:item|object|product|bottle|carton|box|jar|pouch|tube|can|container|tin)(?: from <Picture [12]>)? (?:is|remains|stays) (?:still|upright|visible|stationary) on the (?:counter|table|desk|shelf)(?: beside the (?:presenter|host))?\\.)?(?:\\n<Subject 1> \\(S1\\) speaks, (?:friendly|natural|neutral|calm): <d>\\[Chinese\\][^<>\\n]{1,320}</d>){1,10}',parts[-1].strip())
                    or re.search(r'(?i)<(?:Video |Motion |Audio (?!1>)|Subject (?!1>))|\b(?:off[- ]?screen|silent|narrat\w*|voice[- ]?over|sing(?:s|ing)?|sang|reaction|laugh\w*|lick\w*|yell(?:s|ed|ing)?|whisper\w*|breath\w*)\b|画外音|旁白|吐舌|发笑|哼唱|做鬼脸|打嗝|叹气|惊讶|打哈欠',head)):
                return identity
            begin=sum(spans[-1][1:])
            end=length
            if not 19200<=end-begin<=64000 or abs(round(segs[-1]['measured_seconds']*32000)-begin-14400)>2:
                return identity
            terminal=True
        elif len(holds)==1 and 22400<=holds[0][1]-holds[0][0]<=64000 and re.search(r'(?i)\bPause for [012](?:\.[0-9]+)? seconds?\b',authored):
            begin,end=holds[0]
        else:
            return identity
        l=(24*begin+31999)//32000+1
        r=n if terminal else 24*end//32000-1
        if not (4<=l<r and (terminal or r<=n-4) and 14<=r-l<=46):
            return identity
        frames = face_landmarks['frames']
        wave = audio['waveform']
        if (not isinstance(wave, torch.Tensor) or not wave.is_floating_point() or len(frames) != n or tuple(face_landmarks['image_size']) != (h,w)
                or audio['sample_rate'] != 32000 or tuple(wave.shape) != (1,2,length)
                or not all(len(f) == 1 for f in frames)):
            return identity
        points = [np.asarray(f[0]['landmarks_xy'],dtype=np.float32) for f in frames]
        if any(p.ndim != 2 or p.shape[0]<468 or p.shape[1]!=2 or not np.isfinite(p).all() for p in points):
            return identity
    except (KeyError, TypeError, IndexError, ValueError, AttributeError, OverflowError, RecursionError):
        return identity
    pcm = wave[0].detach().float().cpu().numpy()
    if np.any(pcm[:,begin:end] != 0):
        return identity
    thumbs = images[:,::max(1,h//30),::max(1,w//30)].detach().float().cpu().numpy()
    if not np.isfinite(thumbs).all() or np.abs(np.diff(thumbs,axis=0)).mean(axis=(1,2,3)).max() > .12:
        return identity
    # Only transfer a bounded mouth-area crop to the CPU. No resize.
    mid = np.stack([(p[61]+p[291])*.5 for p in points])
    scale = max(np.linalg.norm(p[263]-p[33]) for p in points)
    radius = int(np.ceil(scale*.57))+4
    x0,y0 = np.floor(mid.min(axis=0)).astype(int)-radius
    x1,y1 = np.ceil(mid.max(axis=0)).astype(int)+radius
    if x0<0 or y0<0 or x1>w or y1>h or (x1-x0)*(y1-y0)*n > 40000000:
        return identity
    box = images[:,y0:y1,x0:x1,:].detach()
    crops=[]
    for j in range(0,n,16):
        data = box[j:j+16].float().cpu().numpy()
        if not np.isfinite(data).all() or data.min() < -.01 or data.max()>1.01:
            return identity
        crops.extend(np.uint8(np.rint(np.clip(data,0,1)*255)))
    shifted = [[p-[x0,y0]] for p in points]
    edits = apply(crops,shifted,pcm,l,r,authorized=True,terminal=terminal)
    if not edits or any(k<l or k>=r for k in edits):
        return identity
    # Do not quantize any untouched pixels. Do not feed corrected images to the next frame.
    output = images.clone()
    for i,(region,patch,_) in edits.items():
        y,x = region
        original = crops[i][region]
        changed = torch.as_tensor(np.any(original!=patch,axis=2),device=images.device)
        tile = torch.as_tensor(patch,device=images.device,dtype=images.dtype)/255.
        target = output[i,y0+y.start:y0+y.stop,x0+x.start:x0+x.stop]
        target.copy_(torch.where(changed.unsqueeze(-1),tile,target))
    return output,len(edits)
