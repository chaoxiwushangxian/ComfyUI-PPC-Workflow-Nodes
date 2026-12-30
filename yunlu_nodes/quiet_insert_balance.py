"""Rearrange quiet blocks only in free, unseen narration."""
import json
import re
import numpy as np

# 32 kHz stereo. No resampling, gain changes, added silence or sample loss.
HOP=320
LIMITS=(-45,-38,-32)


# Free-text visual fields cannot carry timing, cast, or delivery instructions.
# A novel description deliberately uses the original audio.
_VISUAL = frozenset("""
a an the of on at in with from and to only its this that same original single
blue white green black red yellow brown silver gold grey gray beige pink orange
light dark soft warm cool bright natural neutral pale clean simple clear
small large round circular flat curved rectangular smooth textured glossy matte
ceramic glass metal steel wooden wood porcelain cotton paper plastic stone fabric
cup mug bowl plate bottle box can jar vase container lid handle rim edge base
body stripe stripes contour contours line lines shape shapes color colors colour
colours texture textures pattern patterns surface finish detail details design
product products object objects material materials item items package packaging
label logo print printed lettering grain reflection reflections highlight highlights
center centre framing perspective close up macro shot view views composition
background foreground room studio kitchen table tabletop counter countertop
shelf desk wall window indoor outdoor setting scene surroundings interior front
side left right top bottom near by beside against under above below over part
identity appearance outfit clothing hairstyle hair continuity consistent intact
unchanged stable still fixed lighting position placement proportions size scale
""".split())
_DELIVERY = r'(?:neutral|calm|warm|friendly|natural|relaxed|gentle|soft|cheerful|confident)'
_AMBIENCE = re.compile(r'\s*Quiet (?:indoor|outdoor|room|studio|kitchen|office|home|ambient|natural|interior|exterior) ambience\.\s*No music, no extra speech\.\s*')
_DETAIL = re.compile(
    r'A close-up product detail\. No person appears and no one is on camera\. '
    r'<Picture [1-9]> supplies only the ([A-Za-z, -]{3,120})\. '
    r'A tight uninterrupted macro view fills the frame with ([A-Za-z, -]{3,120}) '
    r'from the first instant to the last\.\s*'
    r'<Subject 1> \(S1\) says in an off-screen voiceover, ' + _DELIVERY + r': '
)


def _visual(text):
    words = re.split(r'[, -]+', text.lower().strip())
    return bool(words) and all(word in _VISUAL for word in words)


def _unique_pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate key')
    return obj


def _strict_types(plan, queue):
    if type(plan.get('count')) is not int:
        return False
    for seg, line in zip(plan['segments'], queue['queue']):
        if any(type(seg[k]) is not int for k in
               ('keep_count', 'model_frames', 'output_start', 'keep_start', 'segment_index', 'shot')):
            return False
        if type(line['voice']) is not int:
            return False
        if any(type(line[k]) not in (int, float) for k in
               ('rate', 'pause_before', 'pause_after', 'start')):
            return False
        if not isinstance(line['text'], str) or not line['text'].strip():
            return False
        if not isinstance(seg['source_blocks'], list) or len(seg['source_blocks']) != 1:
            return False
        if type(seg['source_blocks'][0]) is not int:
            return False
        if not isinstance(seg['speaker_units'], list) or len(seg['speaker_units']) != 1:
            return False
        speaker = seg['speaker_units'][0]
        if type(speaker['source_block']) is not int or type(speaker['voice']) is not int:
            return False
    return True


def _exact_blocks(plan, queue, authored, phrases):
    # The original fixed-clock contract omits fps. Any declared clock must agree.
    segments, lines = plan['segments'], queue['queue']
    if not isinstance(segments, list) or not isinstance(lines, list):
        return False
    for row in [plan, queue, *segments, *lines]:
        if not isinstance(row, dict):
            return False
        for name in ('fps', 'frame_rate', 'output_fps', 'video_fps'):
            if name in row and (type(row[name]) not in (int, float) or row[name] != 24):
                return False
    for i, (seg, line) in enumerate(zip(segments, lines)):
        if any(type(row.get(key)) is not int or row[key] != i for row, key in
               ((seg, 'shot'), (seg, 'segment_index'), (line, 'shot'), (line, 'source_block'))):
            return False
        if line.get('language') != 'Chinese' or not isinstance(line.get('text'), str):
            return False
        if 'raw_dialogue' in line and line['raw_dialogue'] != '<d>[Chinese]' + line['text'] + '</d>':
            return False
    if authored.count('detailed_description:') != 1 or authored.count('overall_soundscape:') != 1:
        return False
    pre, body = authored.split('detailed_description:')
    shots, sound = body.split('overall_soundscape:')
    if not _AMBIENCE.fullmatch(sound):
        return False
    pieces = re.split(r'(?m)^\[Shot ([1-9][0-9]?)\][ \t]*\n', shots)
    if pieces[0].strip() or len(pieces) not in (9, 15):
        return False
    blocks = [part.strip() for part in pieces[2::2]]
    if pieces[1::2] != [str(i+1) for i in range(len(blocks))]:
        return False
    start = 1 if len(blocks) == 4 else 3
    suffix = '<d>[Chinese]' + phrases[1] + '。</d>'
    if not blocks[start].endswith(suffix):
        return False
    header = blocks[start][:-len(suffix)]
    if not header or blocks[start+1] != header + '<d>[Chinese]' + phrases[2] + '。</d>':
        return False
    detail = _DETAIL.fullmatch(header)
    if not detail or not all(_visual(field) for field in detail.groups()):
        return False
    action, rendered = lines[1]['action'], segments[1]['prompt']
    if not pre.strip():
        # Minimal schema has no global instructions or surrounding dialogue.
        return (all(not segments[i].get("prompt") and not lines[i].get("action") for i in (0, 2))
                and len(blocks) == 4 and blocks[0] == blocks[-1] == 'A medium shot.'
                and action == rendered == header and authored.count('<d>') == authored.count('</d>') == 2)
    if len(blocks) != 7 or action != '[Shot 2]\n' + header:
        return False
    if authored.count('<d>') != 7 or authored.count('</d>') != 7:
        return False
    for group, line in ((blocks[:start], lines[0]), (blocks[start+2:], lines[2])):
        words = []
        for block in group:
            part = re.fullmatch(r'A fixed medium shot\. The host faces the camera in ([A-Za-z -]{1,90}) of <Picture [1-9]>\.\n'
                                r'<Subject 1> \(S1\) speaks, ' + _DELIVERY + r': <d>\[Chinese\]([^<>]+)</d>', block)
            if not part or not _visual(part[1]):
                return False
            words.append(part[2])
        if ''.join(words) != line['text']:
            return False
    # Require a complete, known renderer envelope. Do not accept a header substring.
    if re.search(r'(?i)\b(?:tim\w*|visible|always|must|throughout|sync\w*|camera|exact|hold|pause|every|remain|rhythm|tempo|speed|duration|second[s]?|deadline|voiceover|mouth|lip\w*|show|all|each|keep showing)\b', pre.replace('voice timbre only.', '')):
        return False
    meta = re.fullmatch(
        r'subject_definitions:\n(<Subject 1> \(S1\), voice identity referenced by <Audio 1>\.)\n'
        r'The host is the person asset with (?:her|his) original face, hair and outfit\.\n'
        r'(<Picture [1-9]>: [a-zA-Z -]{1,100}, object texture reference\.)\n'
        r'<Picture [1-9]>: [a-zA-Z -]{1,100}, scene reference\.\n<Audio 1>: voice timbre only\.\s*'
        r'summary:\s*(A host introduces [A-Za-z, -]{1,160}\. Adjacent views with identical framing are continuous\.)\s*'
        r'retention_analysis:\s*(Keep [A-Za-z, -]{1,160}\. Do not display subtitles\.)\s*', pre)
    if not meta or meta[2].split(':')[0] not in header:
        return False
    if not all(_visual(field) for field in re.findall(r'<Picture [1-9]>: ([A-Za-z -]+),', pre)):
        return False
    if not _visual(meta[3].split('. ')[0][len('A host introduces '):]):
        return False
    if not _visual(meta[4].split('. ')[0][len('Keep '):]):
        return False
    expected = (
        'subject_definitions:\n' + meta[1] + '\n' + meta[2] +
        '\nsummary:\nOne continuous shot, already established from the first frame. ' + header.split('\n')[0] +
        '\nSilent production notes. Only text inside dialogue tags may be spoken. ' + meta[3] +
        ' \nretention_analysis:\n ' + meta[4] +
        ' \nDo not insert reference stills or detail cards as shots. The first frame already shows the current described location and physical state. Preserve the same person, facial proportions, age, hair, clothing and accessories. Compare all references assigned to each identity together. Scene references supply scenery only. Maintain continuous motion within each authored take.'
        '\ndetailed_description:\n[Shot 1]\n' + header + '<d>[Chinese]' + lines[1]['text'] + '</d>'
        '\n\n\n\nPerform each described action with its adjacent exact spoken line, preserving authored silent holds and emotional pauses. The complete natural dialogue determines timing; numeric speaking deadlines are advisory.'
        '\n\noverall_soundscape:\nGenerate synchronized native voice and mouth motion using the same speaker identity and natural delivery as the uploaded voice reference. The reference supplies vocal identity, never source words to repeat. Treat every supplied dialogue block above as a verbatim script. Speak every word once, in order; preserve short words and particles. After each scripted line ends, continue its described physical action with natural breathing or the requested ambience until the next scripted line. Do not fill a pause with speech. Do not invent a sign-off, greeting, filler, repetition, or extra line. Background music must not introduce unscripted vocals or intelligible words.'
        '\n\n' + sound.strip() + '\n\nnon_diegetic_music:\nN/A')
    return rendered == expected

def context(plan, queue, authored):
    try:
        return _context(plan, queue, authored)
    except (AttributeError, TypeError, KeyError, ValueError, IndexError, OverflowError):
        return None

def _context(plan,queue,authored):
    if not isinstance(authored,str) or len(authored)>46000:
        return None
    if re.search(r'(?i)timecode|(?:\d+[:.])?\d+\s*(?:s\b|sec|ms\b|秒|帧)|<Video |<Motion |<Audio (?!1>)|beat\b|pause|breath|karaoke|rapid|immediat|deliberate|silence|wait\b|sound effect|sfx|mixing|sync\b|music cue|卡点|口型|节奏|停顿|停留|定时|音效|字幕|快速|慢速|断句|呼吸|配乐|静默|延迟|无缝|紧接|倒数',authored):
        return None
    if not re.search(r'(?i)\boverall_soundscape:\s*Quiet [\w -]{0,50}ambience\.\s*No music, no extra speech\.\s*\Z',authored):
        return None
    if plan.get('caption_contract')!='audio_only_v1' or plan.get('count')!=3 or len(plan['segments'])!=3 or len(queue['queue'])!=3:
        return None
    if not _strict_types(plan, queue):return None
    total=0
    for i,(seg,line) in enumerate(zip(plan['segments'],queue['queue'])):
        frames=seg['keep_count']
        if (type(frames)!=int or not 40<=frames<=719 or frames%17!=5 or seg['model_frames']!=frames
            or seg['output_start']!=total or seg['keep_start']!=0 or seg['segment_index']!=i
            or seg['shot']!=i or seg['source_blocks']!=[i] or seg['native_audio'] is not True
            or seg['visual_only'] is not False or seg['continuation'] is not False
            or any(seg.get(f,False) is not False for f in ('raw_passthrough','guide_enabled','internal_split','first_frame_enabled','carry_image','grouped_shots'))
            or seg['speaker_units']!=[dict(source_block=i,subject='1',voice=1)] or line['auto'] is not True
            or line['shot']!=i or line['subject']!='1' or line['voice']!=1 or line['text']!=seg['text']
            or line['rate']!=1 or line['pause_before']!=0 or line['pause_after']!=0 or line['start']!=0 or line['end'] is not None):
            return None
        total+=frames
    middle=queue['queue'][1]
    text=middle['text']
    phrases=re.fullmatch(r'([\u4e00-\u9fff]{6,22})。([\u4e00-\u9fff]{6,22})。',text)
    if not phrases or middle['language']!='Chinese' or not 0.66<=len(phrases[1])/len(phrases[2])<=1.5:
        return None
    if not _exact_blocks(plan, queue, authored, phrases):return None
    return (plan['segments'][1]['output_start'],plan['segments'][2]['output_start'],total)

def energy(wav):
    rows=wav[:len(wav)//HOP*HOP].reshape(-1,2*HOP).astype(np.float64)
    return 10*np.log10(np.mean(rows*rows,axis=1)+1e-14)

def bounds(db,L,R,threshold):
    active=np.flatnonzero(db>=threshold)
    gaps=[(int(i+1),int(j)) for i,j in zip(active,active[1:]) if j-i>=9]
    inside=[(i,j) for i,j in gaps if L<i<j<R and j-i>=24]
    edge=[(i,j) for i,j in gaps if i<R<j]
    if len(inside)!=1 or len(edge)!=1:return None
    (m,n),(h,t)=inside[0],edge[0]
    if not (0.33<((m+n)/2-L)/(R-L)<0.67 and 24<=n-m<=46 and h-n>=70 and m-L>=70 and h<R-29 and 60<t-h<=100):return None
    return m,n,h,t

def propose(wav,frames):
    def reject(reason):return wav,dict(changed=False,reason=reason)
    if frames is None:return reject('protected')
    if wav.ndim!=2 or wav.shape[1]!=2 or wav.dtype!=np.float32 or abs(len(wav)-round(frames[2]*32000/24))>HOP*4:
        return reject('shape')
    if not np.isfinite(wav).all() or np.max(np.abs(wav))>1.0:return reject('level')
    L,R=[round(v*100/24)for v in frames[:2]]
    db=energy(wav)
    spots=[bounds(db,L,R,c) for c in LIMITS]
    if None in spots or np.ptp(spots,axis=0).max()>3:return reject('ambiguous')
    m,n,h,t=spots[1]
    a=(m+n)//2
    b=h+12
    x=min(20,(t-h-(n-m))//2,R-h-28,55-(n-m))
    if x<5:return reject('too_little')
    A,B,X=[v*HOP for v in (a,b,x)]
    quiet=max(np.abs(wav[A-2*HOP:A+2*HOP]).max(),np.abs(wav[B-2*HOP:B+X+2*HOP]).max())
    if quiet>10**(-50/20):return reject('unsafe_splice')
    candidate=np.concatenate((wav[:A],wav[B:B+X],wav[A:B],wav[B+X:]))
    joins=[A,A+X,B+X]
    if max(np.abs(candidate[i]-candidate[i-1]).max() for i in joins)>10**(-53/20):return reject('discontinuity')
    z=energy(candidate)
    def sounding(w,levels):
        return w[:len(levels)*HOP].reshape(-1,2*HOP)[levels>=min(LIMITS)]
    if (not np.array_equal(sounding(wav,db),sounding(candidate,z)) or
        not np.array_equal(candidate[:A],wav[:A]) or not np.array_equal(candidate[B+X:],wav[B+X:]) or
        not np.array_equal(candidate[A:A+X],wav[B:B+X]) or not np.array_equal(candidate[A+X:B+X],wav[A:B])):
        return reject('samples')
    for m,n,h,t in spots:
        if max(n-m+x,t-h-x)>=t-h or n-m+x>58 or t-h-x<35:
            return reject('no_gain')
    return candidate,dict(changed=True,offsetSamples=X,transferFrom=B,transferTo=A,
        peakQuietDb=float(20*np.log10(float(quiet)+1e-12)),unchangedSamplesAndOrderAboveMinus45=True,
        pausesMs={str(level):[[10*(n-m),10*(t-h)],[10*(n-m+x),10*(t-h-x)]]for level,(m,n,h,t)in zip(LIMITS,spots)})

class PPCQuietInsertBalanceV1:
    CATEGORY='PPC/Audio'
    RETURN_TYPES=('AUDIO','STRING')
    FUNCTION='apply'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'audio':('AUDIO',),'eligible':('BOOLEAN',{'forceInput':True}),
               **{k:('STRING',{'forceInput':True}) for k in ('plan','queue','authored')},
               'enabled':('BOOLEAN',{'default':False})}}
    def apply(self,audio,eligible,plan,queue,authored,enabled=False):
        if enabled is not True or eligible is not True:return audio,'off'
        try:
            w=audio['waveform']
            if (type(audio['sample_rate']) is not int or audio['sample_rate']!=32000 or w.ndim!=3 or w.shape[0:2]!=(1,2)
                or w.shape[-1]>32000*90 or w.device.type!='cpu'
                or not all(isinstance(s,str)and len(s)<=160000 for s in (plan,queue,authored))):return audio,'layout'
            scope=context(json.loads(plan, object_pairs_hook=_unique_pairs),
                          json.loads(queue, object_pairs_hook=_unique_pairs),authored)
            if scope is None:return audio,'protected'
            a,log=propose(w[0].detach().numpy().T,scope)
            if not log['changed']:return audio,log['reason']
            out=w.new_tensor(a.T.copy()).unsqueeze(0)
            return dict(audio,waveform=out),json.dumps(log)
        except (KeyError,ValueError,TypeError,IndexError,AttributeError,RuntimeError,OverflowError,RecursionError):
            return audio,'invalid'
NODE_CLASS_MAPPINGS={'PPCQuietInsertBalanceV1':PPCQuietInsertBalanceV1}
