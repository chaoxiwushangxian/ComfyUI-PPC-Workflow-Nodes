"""Window aligned measured speech. Pure planning and signed time checks, no network or file I/O."""
import json,math,re
from decimal import Decimal, ROUND_HALF_UP
SR=32000

def ticks(t):
    if type(t) not in (float,int) or not math.isfinite(t) or not 0<=t<=120:
        raise ValueError("invalid time")
    return int((Decimal(str(t))*SR).to_integral_value(rounding=ROUND_HALF_UP))

def route(text):
    """Do not infer speakers or delete effects. Unknown or mixed intent keeps the authored mix."""
    if type(text)!=str or len(text)>80000 or text.count('overall_soundscape:')!=1:
        return 'preserve'
    pre,tail=text.split('overall_soundscape:')
    if re.search(r'(?i)<(?:Audio |Subject )(?!1>)|<Video |<Motion |original audio|原声直出|合唱|singing|duet|\brap\b',pre):
        return 'preserve'
    if '<Audio 1>' not in pre or '<Subject 1>' not in pre or '<d>' not in pre:return 'preserve'
    tail=re.sub(r'(?i)\s*non_diegetic_music:\s*(?:N/A|none|无音樂|无)\.?\s*\Z','',tail).strip()
    neg=r"(?:no (?:other (?:people[’']s )?|additional |extra )?(?:off[- ]?screen voices?|voice[- ]?overs?|narration)|no additional voices|no extra speech|(?:不要|禁止|不允许|不得|没有)(?:额外的?)?(?:画外音|旁白))"
    voice=re.fullmatch(r"(?i)(?:voice only|dialogue only|speech only|仅人声|仅口播)(?:(?:[.。!！;；,，]\s*|\s+)(?:"+neg+r"[.。!！]?)?)?",tail)
    pre=re.sub(r'<d>[^<>]*</d>', '', pre)
    if voice and not re.search(r'(?i)\b(foley|sound effects?|sfx|ambient|music bed|chime|squeez[ei]\w* sound|room tone|audible|click sound)\b|音效|背景音|配乐',pre):
        return 'voice'
    return 'guide'

def boundaries(plan,q):
    segments=plan['segments']; ts=q['timeline']
    if not (1<=len(segments)<=10 and 1<=len(ts)<=10 and q['attempts']==len(ts) and q.get('splits',0)==0 and not q.get('queue') and len(segments)==plan['count']):
        raise ValueError("incomplete measurement")
    cursor=0;index=0;result=[]
    for wi,x in enumerate(segments):
        n=x['model_frames'];ids=x['source_blocks']
        if (type(n)!=int or not 39<=n<=719 or n%17!=5 or x['segment_index']!=wi or x['keep_start']!=0
            or x['keep_count']!=n or x['output_start']!=cursor or x.get('continuation') or x.get('guide_enabled')):
            raise ValueError("needs separate time mapping")
        if type(x['shot'])!=int or type(x['visual_only'])!=bool or type(ids)!=list or any(type(i)!=int for i in ids) or ids!=list(range(index,index+len(ids))) or index+len(ids)>len(ts):
            raise ValueError("invalid ownership")
        if x['shot']!=wi or bool(x['visual_only'])!=bool(not ids) or ''.join(ts[i]['text'] for i in ids)!=x['text']:
            raise ValueError("changed dialogue")
        length=((cursor+n)*SR+12)//24-(cursor*SR+12)//24
        clock=0;spans=[]
        for j in ids:
            r=ts[j]
            if (type(r['source_block'])!=int or r['source_block']!=j or r['shot']!=x['shot'] or str(r['subject'])!='1' or str(r['voice'])!='1'
                or type(r['shot'])!=int or not isinstance(r['text'],str) or not r['text'].strip() or r.get('gap',0)!=0):
                raise ValueError("ambiguous speaker")
            left=ticks(r['pause_before']);right=ticks(r['pause_after']);samples=ticks(r['audio_seconds'])
            if not samples or abs(left+right+samples-ticks(r['seconds']))>2:
                raise ValueError("timing mismatch")
            spans.append((j,clock+left,samples));clock+=left+samples+right
        if clock>length:raise ValueError("clock overflow")
        result.append((length,spans));index+=len(ids);cursor+=n
    if index!=len(ts) or cursor>2880:raise ValueError("unassigned speech")
    return result

def render(entry,blocks):
    import numpy as np
    length,spans=entry
    out=np.zeros((2,length),dtype=np.float32)
    for j,start,want in spans:
        raw=blocks[j]
        if raw.dtype!=np.float32 or raw.ndim!=2 or raw.shape[0] not in (1,2) or not np.isfinite(raw).all():
            raise ValueError("bad waveform")
        n=raw.shape[1]
        if abs(n-want)>1 or start+n>length or n==0:raise ValueError("refuse to trim speech")
        if any(start<other<start+n for _,other,_ in spans):raise ValueError("block overlap")
        out[:,start:start+n]=raw
    return out

class PPCSpokenBlocksV1:
    DESCRIPTION = "Measured speech binding, guided_host_clock_v1, guarded delivery and optional reserve_tail v1."
    CATEGORY='PPC/Audio'
    FUNCTION='bind'
    RETURN_TYPES=('AUDIO','BOOLEAN','BOOLEAN','STRING')
    RETURN_NAMES=('voice','guide_ready','voice_only','reason')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':dict(enabled=('BOOLEAN',{'default':False}),window=('INT',{'forceInput':True}),frames=('INT',{'forceInput':True}),
          plan=('STRING',{'forceInput':True}),queue=('STRING',{'forceInput':True}),authored=('STRING',{'forceInput':True})),
          'optional':{'reserve_tail':('BOOLEAN',{'default':False}), 'delivery_clock':('STRING',{'forceInput':True}), 'bound_voice':('AUDIO',{'forceInput':True}),
                      **{'voice'+str(i):('AUDIO',{'lazy':True,'forceInput':True})for i in range(10)}}}
    def _prepare(self,enabled,window,frames,plan,queue,authored,**_):
        mode=route(authored)
        if enabled is not True or mode=='preserve':return
        if type(frames)!=int or type(window)!=int or not 0<=window<10 or max(len(plan),len(queue))>3000000:return
        graph=json.loads(plan);q=json.loads(queue)
        if graph['segments'][window]['model_frames']!=frames:return
        rows=re.findall(r'<d>\[[^\]<>]+\]([^<>]+)</d>',authored)
        if len(rows)!=authored.count('<d>') or rows!=[r['text'] for r in q['timeline']]:return
        seg=graph['segments'][window]
        entry=boundaries(graph,q)[window]
        # Ignore camera-negative boilerplate in the sound header. Screen visibility is per shot.
        chunks=re.split(r'(?m)^\[Shot ([1-9]|10)\][ \t]*\r?$',authored.split('overall_soundscape:')[0])
        shot=seg['shot']
        if len(chunks[1::2])!=len(re.findall(r"(?m)^\[Shot ",authored)):return
        if not chunks[1::2] or [int(i) for i in chunks[1::2]]!=list(range(1,len(chunks)//2+1)):return
        if len(graph['segments'])!=len(chunks)//2:return
        if type(shot)!=int or not 0<=shot<len(chunks)//2:return
        by_shot=[re.findall(r'<d>\[[^\]<>]+\]([^<>]+)</d>',part) for part in chunks[2::2]]
        if by_shot!=[[r['text'] for r in q['timeline'] if r['shot']==k] for k in range(len(by_shot))]:return
        if any(type(r['shot'])!=int or not 0<=r['shot']<len(by_shot)for r in q['timeline']):return
        scene=chunks[2*shot+2]
        if 'speaker_units' in seg and seg['speaker_units']!=[dict(source_block=i,subject='1',voice=1)for i,_,_ in entry[1]]:return
        mode=scope(scene,mode)
        if not mode:return
        if not any(len(x['source_blocks'])>1 or x['visual_only'] for x in graph['segments']) and not re.search(r"(?i)\bno (?:other (?:people[’']s )?|additional |extra )?(?:off[- ]?screen voices?|voice[- ]?overs?|narration)|(?:不要|禁止|不允许|不得|没有)(?:额外的?)?(?:画外音|旁白)",authored.split('overall_soundscape:')[1]):return
        return entry,mode
    def _deliver(self,kw):
        import torch
        ready=self._prepare(**kw)
        if not ready or ready[1] not in ('voice','offscreen'):
            raise ValueError('scope')
        (length,spans),mode=ready
        clock=json.loads(kw['delivery_clock'])
        raw=kw['bound_voice']
        a=raw['waveform']
        target=clock['target_samples']
        index=clock['segment_index']
        n=clock['retained_count']
        start=clock['output_start']
        if (type(target)!=int or type(index)!=int or type(n)!=int or type(start)!=int
                or index!=kw['window'] or start<0 or start+n>2880
                or not 0<n or not kw['frames']-8<=n<=kw['frames']+1
                or target!=((start+n)*SR+12)//24-(start*SR+12)//24
                or raw['sample_rate']!=SR or not isinstance(a,torch.Tensor)
                or a.shape!=(1,2,length) or a.dtype!=torch.float32 or not torch.isfinite(a).all()):
            raise ValueError('delivery clock')
        # The downstream half-sine fade is 2 ms. Refuse to remove any nonzero
        # measured speech. Do not stretch syllables or move authored pauses.
        if target-64<max((left+size for _,left,size in spans),default=0):
            if a[:,:,target-64:].count_nonzero():
                raise RuntimeError('PPC_MEASURED_SPEECH_AT_CUT')
        if target==length:
            audio=a
        elif target<length:
            audio=a[:,:,:target].contiguous()
        else:
            audio=torch.nn.functional.pad(a,(0,target-length))
        return {'waveform':audio,'sample_rate':SR},False,True,'delivered'

    def _reserve(self,enabled,plan,queue,authored,**_):
        if enabled is not True or route(authored)!='voice' or max(len(plan),len(queue))>3000000:return plan
        g=json.loads(plan)
        if (g.get('schema')!='rh-native-plan-v1' or g.get('mode')!='with_voice'
                or type(g['count'])!=int or not 2<=g['count']<=10
                or 'reference_context' in g or g.get('raw_passthrough')):return plan
        cursor=0
        changes={}
        for i,s in enumerate(g['segments']):
            count=s['model_frames']
            if (not s.get('native_audio') or s['visual_only'] or s.get('first_frame_enabled')
                    or s.get('last_frame_enabled') or s.get('carry_image') or s.get('raw_passthrough')
                    or any(k in s for k in ('delivered_frames','authored_shot_windows','head_trim','audio_context','authored_insert_windows'))
                    or s['output_start']!=cursor):return plan
            pair=self._prepare(True,i,count,plan,queue,authored)
            if not pair or pair[1]!='voice':return plan
            spans=pair[0][1]
            end=max(start+size for _,start,size in spans)
            # A cumulative 24 fps boundary may round down by a sample. Include a 2 ms fade.
            if end+64>((count-8)*SR)//24:
                if count+17>719:return plan
                changes[i]=count+17
            cursor+=count
        if cursor!=g['output_frames'] or not changes or cursor+17*len(changes)>2880:return plan
        cursor=0
        for i,s in enumerate(g['segments']):
            s['output_start']=cursor
            if i in changes:s['model_frames']=s['keep_count']=changes[i]
            cursor+=s['keep_count']
        g['output_frames']=cursor
        g['actual_seconds']=cursor/24
        return json.dumps(g,ensure_ascii=False,allow_nan=False,separators=(',',':'))

    def reserve(self,**kw):
        try:return self._reserve(**kw)
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,OverflowError,RecursionError):
            return kw['plan']

    def check_lazy_status(self,**kw):
        if kw.get('reserve_tail') is True:return []
        if 'delivery_clock' in kw or 'bound_voice' in kw:return []
        try:
            r=self._prepare(**kw)
            if r:return ['voice'+str(i) for i,_,_ in r[0][1] if kw.get('voice'+str(i)) is None]
        except (ValueError,TypeError,IndexError,KeyError,AttributeError,OverflowError,RecursionError):pass
        return []
    def bind(self,**kw):
        import torch
        if kw.get('reserve_tail') is True:
            staged=self.reserve(**kw)
            return {'waveform':torch.zeros(1,2,1),'sample_rate':SR},staged!=kw['plan'],False,staged
        if 'delivery_clock' in kw or 'bound_voice' in kw:
            try:return self._deliver(kw)
            except (ValueError,KeyError,TypeError,AttributeError,IndexError,OverflowError,RecursionError):
                raise RuntimeError('PPC_MEASURED_AUDIO_INVALID: delivery clock') from None
        protected=False
        def fallback(reason):
            if protected:
                raise RuntimeError('PPC_MEASURED_AUDIO_INVALID: '+reason)
            return {'waveform':torch.zeros(1,2,1),'sample_rate':SR},False,False,reason
        try:
            pair=self._prepare(**kw)
            if not pair:return fallback('inactive')
            entry,mode=pair;blocks={}
            # Protect only a positively identified voice-only job with a complete plan.
            # Mixed audio, unrecognized plans and old graphs keep their existing behavior.
            protected=mode in ('voice','offscreen')
            if protected:
                q=json.loads(kw['queue'])
                if 'accepted' in q:
                    rows=q['accepted']
                    keys=('source_block','shot','voice','subject','text','pause_before','pause_after')
                    if (not isinstance(rows,list) or len(rows)!=len(q['timeline'])
                            or any(not isinstance(x,dict) or any(x.get(k)!=y[k] for k in keys)
                                   for x,y in zip(rows,q['timeline']))):
                        return fallback('accepted speech order')
                if any(kw.get('voice'+str(i)) is None for i,_,_ in entry[1]):
                    return fallback('missing measured speech')
            for i,_start,_want in entry[1]:
                a=kw['voice'+str(i)]
                raw=a['waveform']
                if not isinstance(raw,torch.Tensor) or raw.ndim!=3 or raw.shape[0]!=1 or raw.shape[1] not in (1,2) or raw.shape[2]<1 or not raw.is_floating_point():
                    return fallback('sample format')
                rate=a['sample_rate']
                if type(rate)!=int or rate not in (24000,SR):return fallback('sample rate')
                if abs(raw.shape[2]-round(_want*rate/SR))>1 or not torch.isfinite(raw).all():
                    return fallback('sample clock')
                if protected and not raw.count_nonzero():
                    return fallback('silent measured speech')
                src=raw[0].detach().float()
                if rate!=SR:
                    from torchaudio.functional import resample
                    src=resample(src,rate,SR)
                blocks[i]=src.cpu().numpy()
            w=torch.from_numpy(render(entry,blocks)).unsqueeze(0)
            return {'waveform':w,'sample_rate':SR},bool(entry[1]) and mode!='offscreen',mode in ('voice','offscreen'),'aligned'
        except (ValueError,TypeError,IndexError,KeyError,AttributeError,OverflowError,RecursionError,ImportError):
            return fallback('not safely mappable')
NODE_CLASS_MAPPINGS={'PPCSpokenBlocksV1':PPCSpokenBlocksV1}


NODE_DISPLAY_NAME_MAPPINGS={"PPCSpokenBlocksV1":"PPC Measured Speech Blocks"}

"""Read staging directions only; quoted words must not choose a lip-sync mode."""
import re
_tag = re.compile(r'<d>[^<>]*</d>')
_negative = re.compile(r"(?i)(?<!\w)(?:no|without)\s+(?:(?:additional|extra|other(?:\s+people[’']s)?)\s+)?(?:off[- ]?screen voices?|voice[- ]?overs?|narration)(?=\s*[.,;!?\n]|\s*$)|(?:不要|禁止|不允许|不得|没有)(?:额外的?)?(?:画外音|旁白)(?=[，。！？；\s]|$)")
_off=re.compile(r'(?i)\b(?:off[- ]?screen|voice[- ]?over|narration|mouth closed|closed (?:mouth|lips)|no (?:speaker|face|person)|only hands|hands[- ]only|back to camera|without talking|silently|no talking)\b|画外音|旁白|闭口|不说话|不露脸|背对')
_direct=re.compile(r'(?i)\b(?:speaks? (?:directly )?to camera|lip[- ]?sync|on[- ]camera (?:dialogue|speech|speaker)|addresses the camera)\b|对镜口播|对镜说话|同步口型')
def scope(scene,mode):
    lines=_negative.sub('',_tag.sub('',scene))
    if not _off.search(lines):return mode
    if mode!='voice' or _direct.search(lines):return None
    return 'offscreen'

"""Optional extension for the known fixed fallback. The caller owns the existing digest check."""
def patch_fallback(src):
    from copy import deepcopy
    g=deepcopy(src)
    def add(j,ty,**i):
        k=str(945551000+j)
        if k in g:raise ValueError('collision')
        g[k]=dict(class_type=ty,inputs=i)
        return [k,0]
    def test(k,ty,name,value):
        if g[k]['class_type']!=ty or g[k]['inputs'][name]!=value:raise ValueError('unexpected source')
    test('970015','TrimAudioDuration','audio',['999207025',0])
    test('933900009','easy ifElse','on_true',['933900008',0])
    test('933900007','MiniMaxH3AddGuide','audio',['933900013',0])
    test('400300','easy whileLoopEnd','initial_value2',['999210004',0])
    no=['97020064',0]
    speech=add(1,'ComfyMathExpression',expression='a != 0 and b == 0 and c == 0 and d == 0 and e == 0 and f == 0 and g == 0',
        **{'values.'+chr(97+i):[k,2 if k=='933900002' else 0]for i,k in enumerate(['933900002','982087004','998832004','999201001','99713212','919396003','7801001'])})
    eligible=add(8,'easy ifElse',boolean=['500014',0],on_true=[speech[0],2],on_false=no)
    # Keep the old graph completely lazy when there is no measured speech.
    feed={}
    for i in range(10):
        feed['voice'+str(i)]=['400300',i+2]
    b=add(2,'PPCSpokenBlocksV1',enabled=eligible,window=['409610',1],frames=['409619',0],plan=['982087029',0],queue=['400300',0],authored=['232',0],**feed)
    def choose(j,when,yes,otherwise):
        return add(j,'easy ifElse',boolean=when,on_true=yes,on_false=otherwise)
    guide=choose(3,eligible,[b[0],1],no)
    voice=choose(4,eligible,[b[0],2],no)
    guided=add(5,'MiniMaxH3AddGuide',**dict(g['933900007']['inputs'],audio=b))
    guided=add(9,'MiniMaxH3AudioGuideFeather',**dict(g['933900008']['inputs'],positive=guided))
    test('762013','easy ifElse','on_false',['933900009',0])
    test('933900007','MiniMaxH3AddGuide','positive',['730022',0])
    test('999207054','easy ifElse','on_false',['730022',0])
    quiet_or_legacy=choose(10,voice,['730022',0],g['762013']['inputs']['on_false'])
    g['762013']['inputs']['on_false']=choose(6,guide,guided,quiet_or_legacy)
    g['970015']['inputs']['audio']=choose(7,voice,b,['999207025',0])
    test('970016','AudioFade','audio',['919648010',0])
    test('970017','AudioPad','pad_right',['970013',0])
    test('970010','PPCFixed970010','input_text',['414013',0])
    test('919648010','easy ifElse','boolean',['919648009',0])
    # Keep explicit hold handling and the original soundtrack path intact.
    fit=choose(11,voice,choose(12,['919648009',0],no,['998832011',0]),no)
    args={k:t for k,t in g[b[0]]['inputs'].items() if not k.startswith('voice')}
    delivered=add(13,'PPCSpokenBlocksV1',delivery_clock=['970010',0],bound_voice=b,**args)
    g['970016']['inputs']['audio']=choose(14,fit,delivered,['919648010',0])
    g['970017']['inputs']['pad_right']=choose(15,fit,add(16,'PrimitiveInt',value=0),['970013',0])
    # Model-only schedule. Keep the delivery plan, dialogue schedule and source assets intact.
    test('9482060','PPCFixed9482060','input_text',['500046',0])
    test('9482145','EmptyMiniMaxH3LatentAV','length',['409619',0])
    test('762016','easy ifElse','on_false',['122',0])
    test('762017','easy ifElse','on_false',['121',0])
    gate=add(40,'ComfyMathExpression',expression='a != 0 and b != 0 and c == 0 and d == 0 and e == 0 and f == 0',
        **{'values.a':['933900002',2],'values.b':['9482096',2],'values.c':['982087004',0],
           'values.d':['998832004',0],'values.e':['999201001',0],'values.f':['919648009',0]})
    zero=add(41,'PrimitiveInt',value=0)
    schedule=add(42,'PPCSpokenBlocksV1',enabled=[gate[0],2],window=zero,frames=zero,
                 plan=['500046',0],queue=['400300',0],authored=['232',0],reserve_tail=True)
    reserve=choose(43,['500014',0],choose(44,[gate[0],2],[schedule[0],1],no),no)
    g['9482060']['inputs']['input_text']=choose(45,reserve,[schedule[0],3],['500046',0])
    loaded=add(46,'LoadJsonFromText',data=[schedule[0],3])
    segments=add(47,'GetObjectFromJson',json=loaded,key='segments')
    part=add(48,'easy indexAnything',any=segments,index=['409610',1])
    amount=add(49,'GetIntFromJson',json=part,key='model_frames')
    extra=add(50,'ComfyMathExpression',expression='a == b + 17',**{'values.a':amount,'values.b':['409619',0]})
    take=choose(51,reserve,[extra[0],2],no)
    g['9482145']['inputs']['length']=choose(52,take,amount,['409619',0])
    padded=add(53,'AudioPad',audio=b,pad_left=0,pad_right=22667,pad_mode='constant')
    g['945551005']['inputs']['audio']=choose(54,take,padded,b)
    crop=add(55,'ImageFromBatch',image=['122',0],batch_index=0,length=['409619',0])
    g['762016']['inputs']['on_false']=choose(56,take,crop,['122',0])
    seconds=add(57,'ComfyMathExpression',expression='a / 24',**{'values.a':['409619',0]})
    trimmed=add(58,'TrimAudioDuration',audio=['121',0],duration=seconds,start_index=0)
    g['762017']['inputs']['on_false']=choose(59,take,trimmed,['121',0])
    # The pinned graph has a second scheduler independent of the direct video path.
    test('990009428','BasicScheduler','steps',['990009431',0])
    test('97020001','easy mergeVideosFromPaths','audio',['970020',0])
    test('97020001','easy mergeVideosFromPaths','audio_mode','override')
    standard=add(20,'ComfyMathExpression',expression='a == 0 and b == 8',
                 **{'values.a':['990021',0],'values.b':['990009431',0]})
    use=choose(21,['933900002',2],[standard[0],2],no)
    steps=choose(22,use,add(23,'PrimitiveInt',value=9),['990009431',0])
    scale=choose(24,use,add(25,'PrimitiveFloat',value=0.6),['938600005',0])
    transition=choose(26,use,add(27,'PrimitiveInt',value=6),['938600002',0])
    g['990009428']['inputs']['steps']=steps
    for k,n in g.items():
        if n['class_type']!='SelfLiftH3Sampler':continue
        for port,source in [('sigmas','990009428'),('lowres_scale','938600005'),('transition_step','938600002')]:
            test(k,'SelfLiftH3Sampler',port,[source,0])
        n['inputs'].update(lowres_scale=scale,transition_step=transition)
    limited=add(28,'PPCAudioPeakLimiter',audio=['970020',0],ceiling=0.84,suppress_isolated_bursts=False)
    g['97020001']['inputs']['audio']=choose(29,['933900002',2],limited,['970020',0])
    return g


def _visual_scope(position):
    other=3-position
    # Explicit role definitions and repeated sole location. Decline product demonstrations, held props and authored edits.
    scene=r'<Picture '+str(position)+r'>'
    subject=r'<Subject 1> \(S1\) speaks, [A-Za-z ,\-]{1,40}: <d>\[Chinese\][\u3400-\u9fff，。？！、；：]{1,100}</d>'
    beat=r'(?:(?:She|He|The host) nods gently\. )?Pause for [0-9](?:\.\d{1,2})? seconds?\.'
    line=r'(?:A |One )fixed (?:medium|medium close-up|wide) shot\. The (?:host|presenter) faces the camera in the (?:same )?(?P=room) of '+scene+r'\.'
    row=r'\[Shot (?:[1-9]|10)\]\n'+line+r'\n'+subject+r'(?:\n(?:'+beat+r'\n)?'+subject+r'){0,9}'
    return (r'(?im)\A(?=[\s\S]{1,11000}\Z)(?=[\s\S]*?^'+scene+r': (?:the )?(?P<room>[a-z][a-z -]{1,68}), scene reference\.$)'
        r'(?=[\s\S]*?^<Picture '+str(other)+r'>: [a-z][a-z -]{1,68}, object texture reference\.$)'
        r'(?![\s\S]*?<Picture (?![12]>))(?![\s\S]*?^<Picture ([12])>:[\s\S]*?^<Picture \2>:)'
        r'(?![\s\S]*?\b(?:holds?|holding|shows?|showing|showcase|demonstrat\w*|displays?|gestures?|inserts?|cutaway|hands?|package|wearing|logo|closeup|product shots?|on the table|front and center|tabletop|alternate angle|zoom|pan|rotation|macro|wears?|presenting|poses?|featur\w*|appears?|beside|visible|foreground|outfit change|props?|in frame|turns?|walk\w*|picks?|showcase|put\w*|beside|packaging|brand|label|on the counter|keep.{0,40}in view)\b(?! subtitles\.))'
        r'(?![\s\S]*?(?<!do not display )(?<!no )\b(?:subtitles?|titles?|captions?|overlay|on-screen text)\b)'
        r'(?!(?:(?!<d>)[\s\S])*(?:展示|摆放|手持|字幕|屏显|举起|身边|换装|切镜|走动|推镜|特写|入镜|出镜|背景音乐|放在|桌上|标签|捧|托举))'
        r'(?:(?!\[Shot |detailed_description:)[\s\S])*?^detailed_description:\n'+row+r'(?:\n{1,3}'+row+r'){1,9}\n{1,3}overall_soundscape:\n[^\n]{1,150}\s*\Z')
def visual_rules(pos):
    def rule(regex_pattern,replace):return dict(regex_pattern=regex_pattern,replace=replace,count=0,dotall=False,multiline=False,case_insensitive=False)
    # Match the JSON value, never other fields or quoted user text. Only the sanitized visual copy is routed here.
    tag=r'<Picture '+str(pos)+r'>'
    src=(r'("prompt"\s*:\s*"subject_definitions:\\n<Subject 1> \(S1\), voice identity referenced by <Audio 1>\.\\n)'
      +tag+r': (?:the )?([A-Za-z -]{2,70}), scene reference\.\\nsummary:\\n(?:[^"\\]|\\[nrt]){1,720}?\\n<Subject 1> \(S1\) speaks, [a-zA-Z ,\-]{1,40}:\\n((?:[^"\\]|\\[nrt]){1,1250}?)\\ndetailed_description:\\n\[Shot 1\]\\n'
      +r'((?:A |One )fixed (?:medium|medium close-up|wide) shot\. The (?:host|presenter) faces the camera in the (?:same )?[A-Za-z -]{2,70}) of '+tag+r'\.\\n'
      +r'((?:(?!\\nPerform each described action)(?:[^"\\]|\\[nrt])){10,2500})\\nPerform each described action[^"]{1,2600}?\\nnon_diegetic_music:\\nN/A"')
    dst=(r'\g<1>Filming location: \g<2>, from the supplied scene image.\\nsummary:\\nOne continuous locked camera view. The presenter remains in the same spot in \g<2> from the first frame through the last. Keep the face and upper body visible with the original hair and clothing. The location supplies the background on both sides of the host.\\n\g<3>\\nPreserve real surfaces, lighting and depth. Keep the camera image clear to the lower edge throughout.\\ndetailed_description:\\n[Shot 1]\\n\g<4> as shown in the supplied location. Keep the same composition throughout.\\n\g<5>\\noverall_soundscape:\\nFollow the supplied voice track. In every quiet gap and after the last syllable, both lips rest gently together with a still jaw until speech resumes.\\nnon_diegetic_music:\\nN/A"')
    # Only delivery markers on this sanitized copy; no substitution outside prompt, including speaker units.
    sub=(r'("prompt"\s*:\s*"subject_definitions:\\n<Subject 1> \(S1\), voice identity referenced by <Audio 1>\.\\nFilming location: [^"]{1,4500}?)'
         r'<Subject 1> \(S1\) speaks, ([A-Za-z ,\-]{1,40}): <d>\[Chinese\](?:[\u3400-\u9fff，。？！、；：]|\\u[0-9a-fA-F]{4}){1,100}</d>')
    rules=[rule(src,dst)]+[rule(sub,r'\g<1>The same host, \g<2>, matches the guided voice only while it sounds.')]*10
    for r in rules:re.compile(r['regex_pattern'])
    return json.dumps(rules,separators=(',',':'))
def _visual_staging(src,meta):
    import copy
    g=copy.deepcopy(src);m=meta['mapping']
    c=g[m['9482140']]['inputs']
    old=c['plan_json']
    assert old==[m['887900162'],0]
    nxt=iter(range(945571000,945571500))
    def add(typ,**kw):
        k=str(next(nxt));assert k not in g
        g[k]=dict(class_type=typ,inputs=kw)
        return [k,0]
    def choose(test,y,n):return add('easy ifElse',boolean=test,on_true=y,on_false=n)
    def match(inp,pat):
        re.compile(pat)
        return add('RegexMatch',string=inp,regex_pattern=pat,case_insensitive=False,dotall=False,multiline=False)
    yes=['998832011',0];no=['97020064',0]
    empty=c['empty_image_sentinel']
    one,two=c['user_image_1'],c['user_image_2']
    locations=[c['scene_image_'+str(j)]for j in range(1,5)]
    # Reject extra images and an already bound scene. Check real input ports, not only prose.
    conditions=[(meta['authored'],True),(['933900002',2],True),(['999310113',0],True),(meta['checked'],True),(['9482000',0],True),(['9482090',0],False),([m['500005'],0],False)]
    for name in ['user_image_'+str(i)for i in range(1,10)]+['scene_image_'+str(i)for i in range(1,5)]:
        conditions.append((add('1hew_AnyEmptyBool',any=c[name]),name not in ('user_image_1','user_image_2')))
    safe=yes
    for flag,requires in reversed(conditions):safe=choose(flag,safe,no) if requires else choose(flag,no,safe)
    first=match(['232',0],_visual_scope(1));second=match(['232',0],_visual_scope(2))
    pass1=choose(first,yes,second)
    pre=choose(safe,pass1,no)
    options=[add('PPCRegexSequence',string=old,rules=visual_rules(i)) for i in [1,2]]
    vision=choose(first,*options)
    # Every prompt transformed and validated, without reference_context or unrendered speech fragments.
    between=r'(?:(?!"prompt"\s*:)[\s\S])*?'
    start=r'"prompt"\s*:\s*"subject_definitions:\\n<Subject 1> \(S1\), voice identity referenced by <Audio 1>\.\\nFilming location: '
    body=r'(?:(?!<Picture|<d>|</d>)[^"]){1,3100}?matches the guided voice(?:(?!<Picture|<d>|</d>)[^"]){1,3100}"'
    # Prevent ambiguous redistributions between two required phrases.
    body=body.replace(r'(?!<Picture|<d>|</d>)',r'(?!<Picture|<d>|</d>|matches the guided voice)',1)
    valid=match(vision,r'\A(?=[\s\S]{1,180000}\Z)(?![\s\S]*?"(?:continuation|visual_only|guide_enabled)"\s*:\s*true)(?![\s\S]*?"reference_context"\s*:)\{"count":(?:[2-9]|10),"segments":\['+between+r'(?:'+start+body+between+r'){2,10}\Z')
    cond=choose(pre,valid,no)
    visual=add('RegexReplace',string=vision,regex_pattern=r'\A\{"count":',replace='{"caption_contract":"audio_only_v1","count":',count=1,case_insensitive=False,multiline=False,dotall=False)
    # At this point the exact prefix of every prompt is validated. Pin item to the remapped slot only on the checked branch.
    gap=(r'("prompt"\s*:\s*"subject_definitions:\\n<Subject 1> \(S1\), voice identity referenced by <Audio 1>\.\\nFilming location: [^"]{1,4500}?)Pause for ([0-9](?:\.\d{1,2})? seconds?\.)')
    # Consume the matched marker so several pauses in one window get one cue each.
    flags=dict(count=0,multiline=False,dotall=False,case_insensitive=False)
    rules=[dict(**flags,regex_pattern=gap,replace=r'\g<1>Both lips meet and stay closed throughout the quiet interval of \g<2>')]*9
    rules.append(dict(**flags,regex_pattern='('+start[:-len('Filming location: ')]+')Filming location: ',replace=r'\g<1><Picture 1>: Object appearance only. If in view, match the item, its surface, container and existing markings exactly as pictured. Keep its position stable.\\nFilming location: '))
    visual=add('PPCRegexSequence',string=visual,rules=json.dumps(rules,separators=(',',':')))
    joined=add('StringFormat',f_string='{a}\n##measured-host##\n{b}',**{'values.a':['400300',0],'values.b':visual})
    pat=r'\A\{\s*"queue"\s*:\s*\[\s*\][\s\S]{1,120000}?"timeline"\s*:\s*(\[[^\[\]]{1,15000}\])\s*,\s*"splits"\s*:\s*0,\s*"attempts"\s*:\s*(?:[1-9]|10)\s*\}\n##measured-host##\n\{'
    opts=dict(regex_pattern=pat,string=joined,case_insensitive=False,multiline=False,dotall=False)
    flag=add('RegexMatch',**opts)
    payload=add('RegexReplace',**opts,replace=r'{"guided_host_clock_v1":\g<1>,',count=1)
    visual=add('easy ifElse',boolean=flag,on_true=payload,on_false=visual)
    c['plan_json']=choose(cond,visual,old)
    c['scene_image_1']=choose(cond,choose(first,one,two),locations[0])
    c['user_image_1']=choose(cond,choose(first,two,one),one)
    c['user_image_2']=choose(cond,empty,two)
    return g


_gate_header="(?im)\\A(?=[\\s\\S]{1,11000}\\Z)(?![\\s\\S]*(?:\\b(?:foley|sfx|sound effects?|sound of|sounds? like|chimes?|music bed|room tone|audible|ambience|ambient|soundtrack|jingle|applause)\\b|配乐|音效|背景音|原声直出))(?P<pre>(?:(?!overall_soundscape:)[\\s\\S])*?^overall_soundscape:)\\r?\\n[ \\t]*(?:voice only|dialogue only|speech only|仅人声|仅口播)(?:[.。!！;；,，][ \\t]*|[ \\t]+)(?:no (?:other (?:people[’']s )?|additional |extra )?(?:off[- ]?screen voices?|voice[- ]?overs?|narration)|no additional voices|no extra speech|(?:不要|禁止|不允许|不得|没有)(?:额外的?)?(?:画外音|旁白))[.。!！]?[ \\t]*(?P<tail>\\r?\\n?)\\Z"
_gate_replace='\\g<pre>\\nVoice only. No additional voices.\\g<tail>'
_pure_speaker='(?is)\\A(?=.{1,11000}\\Z)(?=.*<Audio 1>)(?=.*\\[Shot 1\\])(?=.*\\[Shot 2\\])(?=.*<d>(?:(?!\\[Shot ).)*<d>)(?!.*(?:<Audio (?!1>)|<Subject (?!1>)|<Video |<Motion |<Scene |original audio|music|whisper|singing|duet|off[- ]?screen|voice[- ]?over|narration|旁白|画外音|歌词|哼唱|音效|静默|不出声|背对|原声|no talking|no speech|no dialogue|out of frame|face hidden|do not speak|mouth closed|lips closed|sound effects?|chant|applause|room tone|(?:\\b(?:silent|silently|hands only|no face|no person|back to camera|voiceover|closed mouth|without talking)\\b|闭口|不说话|静音|合唱|对唱|配音分离)|(?:\\b(?:foley|sfx|sound effects?|sound of|sounds? like|chimes?|music bed|room tone|audible|ambience|ambient|soundtrack|jingle|applause)\\b|配乐|音效|背景音|原声直出)))(?:(?!overall_soundscape:).)*overall_soundscape:\\s*(?:voice only|speech only|dialogue only|仅口播|仅人声)[.。]?(?:\\s*No additional voices[.。]?)?\\s*\\Z'
_exact_queue='\\A(?=[\\s\\S]{1,130000}\\Z)\\{\\s*"queue"\\s*:\\s*\\[\\s*\\]\\s*,\\s*"accepted"\\s*:\\s*\\[[\\s\\S]{1,110000}?\\]\\s*,\\s*"timeline"\\s*:\\s*\\[\\s*\\{\\s*"source_block"\\s*:\\s*0,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t0>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*1,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t1>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*2,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t2>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*3,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t3>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*4,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t4>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*5,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t5>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*6,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t6>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*7,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t7>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*8,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t8>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\}(?:,\\s*\\{\\s*"source_block"\\s*:\\s*9,\\s*"shot"\\s*:\\s*[0-9],\\s*"subject"\\s*:\\s*"1",\\s*"voice"\\s*:\\s*1,\\s*"text"\\s*:\\s*"(?P<t9>[\\u3400-\\u9fff，。？！、；：]{1,100})",\\s*"audio_seconds"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*(?:"edge_(?:head|tail)"\\s*:\\s*\\d+(?:\\.\\d+)?,\\s*){0,2}"pause_before"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"pause_after"\\s*:\\s*\\d(?:\\.\\d+)?,\\s*"gap"\\s*:\\s*0(?:\\.0+)?,\\s*"seconds"\\s*:\\s*\\d+(?:\\.\\d+)?\\s*\\})?)?)?)?)?)?)?)?)?\\s*\\]\\s*,\\s*"splits"\\s*:\\s*0,\\s*"attempts"\\s*:\\s*(?(t1)(?(t2)(?(t3)(?(t4)(?(t5)(?(t6)(?(t7)(?(t8)(?(t9)10|9)|8)|7)|6)|5)|4)|3)|2)|1)\\s*\\}\\n###SPEECH66###\\n(?(t0)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t0)</d>)(?(t1)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t1)</d>)(?(t2)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t2)</d>)(?(t3)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t3)</d>)(?(t4)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t4)</d>)(?(t5)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t5)</d>)(?(t6)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t6)</d>)(?(t7)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t7)</d>)(?(t8)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t8)</d>)(?(t9)(?:(?!<d>|</d>)[\\s\\S])*?<Subject 1> \\(S1\\) speaks, [a-zA-Z ,\\-]{1,40}: <d>\\[Chinese\\](?P=t9)</d>)(?:(?!<d>|</d>)[\\s\\S])*?\\Z'

def attach_checked_scene(src):
    import copy
    g=copy.deepcopy(src)
    def add(i,t,**kw):
        key=str(945572000+i)
        if key in g:raise ValueError('collision')
        g[key]=dict(class_type=t,inputs=kw)
        return [key,0]
    def match(i,x,p):
        return add(i,'RegexMatch',string=x,regex_pattern=p,multiline=False,dotall=False,case_insensitive=False)
    text=add(1,'RegexReplace',string=['232',0],regex_pattern=_gate_header,replace=_gate_replace,count=1,multiline=False,case_insensitive=False,dotall=False)
    authored=match(2,text,_pure_speaker)
    both=add(3,'StringFormat',f_string='{a}\n###SPEECH66###\n{b}',**{'values.a':['400300',0],'values.b':['232',0]})
    checked=match(4,both,_exact_queue)
    orig=['232',0]
    yes=['998832011',0];no=['97020064',0]
    def choose(i,flag,y,n):
        return add(i,'easy ifElse',boolean=flag,on_true=y,on_false=n)
    paired=add(5,'RegexReplace',string=orig,regex_pattern=_join_pair,replace=r'\g<1>',count=0,case_insensitive=False,multiline=False,dotall=False)
    test=add(6,'StringFormat',f_string='{a}\n###SPEECH66###\n{b}',**{'values.a':['400300',0],'values.b':paired})
    same=match(7,test,_exact_queue)
    same=choose(9,match(8,paired,r'(?ms)<d>(?:(?!\[Shot ).)*?<d>'),same,no)
    same=choose(11,match(10,orig,r'(?m)^.*\bPause for (?:[1-5](?:\.\d{1,2})?|0\.[1-9]\d?) seconds?\.$'),same,no)
    same=choose(13,match(12,orig,_exclusions),no,same)
    same=choose(14,authored,same,no)
    grouped=choose(15,checked,no,same)
    checked=choose(16,checked,yes,grouped)
    # A compacted clip is usable only beside the corresponding verified visual branch.
    g['945551002']['inputs']['authored']=choose(17,grouped,paired,orig)
    for k in ('945551013','945551042'):
        g[k]['inputs']['authored']=g['945551002']['inputs']['authored']
    return _visual_staging(g,dict(checked=checked,authored=authored,mapping={k:k for k in g}))

_join_pair='(?m)^((?P<style><Subject 1> \\(S1\\) speaks, (?:friendly|neutral|natural|calm): <d>\\[Chinese\\])[\\u3400-\\u9fff，、]{3,19}。)</d>\\n(?P=style)(?=[\\u3400-\\u9fff，、]{3,19}。</d>$)'
_exclusions='(?i)\\b(?:each sentence|every sentence|each line|every line|by sentence|by line|by phrase|as written individually|times?|timing|stops?|beat|breathe|breath|separate\\w*|individually|one by one|speed|rate|slow\\w*|quick\\w*|fast|tempo|hold|silence|gap|break|chant|wait|timecode|cadence|spacing|no pauses?|without pauses?|no merge|delay|emphasi\\w*|rhythm|split|repeats?|whisper\\w*|original audio|no talking)\\b|留白|禁止合并|逐条|间隔|分句|停一下|暂停|停半拍|停顿|慢读|逐句|逐字|每句|各句|按句|句间|逐条|逐行|逐段|一行一句|节奏|加速|语速|分开|单独|卡点|断句|慢速|停留|换气|静音|原声|不说话|不要合并|[0-9]:[0-9]'
