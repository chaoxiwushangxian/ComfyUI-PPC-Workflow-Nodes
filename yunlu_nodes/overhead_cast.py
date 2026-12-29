"""Optional overhead framing before scene composition. Original authored frames and raw inputs remain read-only."""
import re
pic=re.compile(r'<Picture ([1-9])>')
excludes=re.compile(r'(?i)\b(?:the )?reference background and pose are not adopted[.]')
conflict=re.compile(r'(?i)\b(?:opening frame|start frame|first frame|first image|establishing shot|freeze|collage|flashback|cutaway|cut to|montage|pose from|image to video|reference still|side by side|picture.in.picture|split.screen|keep (?:their|the|both|original) poses?|composite|green screen|reference pose|full.body|eye.level|front.facing|standing|portrait|title card|headshot)\b|首帧|原图开场|站姿|定格|快切|分屏|叠加')
def agrees(mapped,line,prompt,frames):
 body=mapped.partition('\n')[2]+line
 actual=prompt.rsplit('[Shot 1]',1)[-1].partition('\n')[2]
 if actual.startswith(body):return True
 if type(frames)is not int or frames<1 or frames>2880:return False
 if 'Opening beat 00:00.000–00:01.000 belongs to this same continuous shot' not in prompt:return False
 head=re.search(r'(?m)^\[Shot 1\] From 00:01\.000 to (\d+):([0-5]\d)\.(\d{3}),$',prompt)
 if not head:return False
 a,b,c=map(int,head.groups());end=(60*a+b)*1000+c
 if abs(end-1000-frames*1000/24)>.51:return False
 def move(m):
    mm,ss,ms=map(int,m.groups());t=min(end,1000+(60*mm+ss)*1000+ms)
    return f'{t//60000:02}:{(t//1000)%60:02}.{t%1000:03}'
 def adjust(row):
    if not re.fullmatch(r'(?:Beat [1-9]\d* — \d+:\d\d\.\d{3}–\d+:\d\d\.\d{3}:|Voice cue \d+:\d\d\.\d{3}–\d+:\d\d\.\d{3} \(phrase \d+\))',row):return row
    return re.sub(r'(\d+):([0-5]\d)\.(\d{3})',move,row).replace('Beat 1 — 00:01.000–','Beat 1 — 00:00.000–')
 return actual.startswith('\n'.join(adjust(row)for row in body.split('\n')))
def _scope(source,meta,plan,scene,actors,unused,*,enabled=False):
 if enabled is not True or unused or not isinstance(source,str) or len(source)>65536 or type(scene)is not int or len(actors)!=2:return False
 if not isinstance(meta,dict)or not isinstance(plan,dict):return False
 if not all(type(k)is int and 1<=k<=9 for k in actors)or scene in actors:return False
 if not all(type(meta.get(k))is int and meta[k]==0 for k in ('shot','segment_index','output_start','keep_start')):return False
 if any(meta.get(k)is not False for k in ('first_frame_enabled','carry_image','continuation','guide_enabled','visual_only','boundary_image_inherit')):return False
 if any(meta.get(k)for k in ('last_frame_enabled','authored_insert_windows','reference_video','transition','authored_shot_windows','raw_passthrough','same_take_group','internal_split_origin','protected_frames','locked_first_frame')):return False
 if meta.get('native_audio')is not True or meta.get('source_blocks')!=[0] or type(meta['source_blocks'][0])is not int:return False
 if not isinstance(meta.get('text'),str)or not meta['text'].strip():return False
 if any(plan.get('crop_'+str(i))is not False for i in range(1,10))or plan.get('crop_used')is not False:return False
 slots=[plan.get('route_slot_'+str(i))for i in range(1,10)]
 orig=meta.get('original_slots')
 if not isinstance(orig,list)or len(orig)not in (3,4)or not all(type(x)is int and 1<=x<=9 for x in orig)or len(set(orig))!=len(orig):return False
 if not all(type(x)is int for x in slots)or slots!=orig+[0]*(9-len(orig))or not set(actors)|{scene}<=set(orig):return False
 if not all(type(plan.get('route_audio_slot_'+str(i))) is int and plan['route_audio_slot_'+str(i)]==0 for i in range(1,4)):return False
 bs=meta.get('bindings')
 if not isinstance(bs,list)or len(bs)!=len(orig):return False
 ident={};names=set()
 for i,b in enumerate(bs,1):
    if not isinstance(b,dict)or type(b.get('local_picture'))is not int or b['local_picture']!=i or type(b.get('original_slot'))is not int or b['original_slot']!=orig[i-1]:return False
    if b.get('roles')!=[b.get('role')]:return False
    if orig[i-1] in actors:
        who=b.get('subject_ids')
        if not isinstance(who,list)or len(who)!=1 or type(who[0])is not str or not re.fullmatch(r'[1-9]\d*',who[0])or b.get('role')not in ('speaker_identity','person_identity','character_identity')or b.get('subject_roles')!=['person']:return False
        ident[orig[i-1]]=who[0];names.add(who[0])
    elif b.get('role')!='declared_reference'or b.get('subject_ids')!=[]:return False
 if len(names)!=2 or meta.get('subject_roles')!={k:'person'for k in names}:return False
 speakers=meta.get('speaker_units')
 if not isinstance(speakers,list)or len(speakers)!=1 or not isinstance(speakers[0],dict)or speakers[0].get('subject') not in names or speakers[0].get('voice')is not None:return False
 if source.count('[Shot ')!=1 or source.count('<d>')!=1 or source.count('</d>')!=1:return False
 events=meta.get('action_provenance')
 if not isinstance(events,list)or len(events)!=1 or not isinstance(events[0],dict):return False
 e=events[0];act=e.get('original_action');line=e.get('raw_dialogue');prompt=plan.get('prompt')
 if not all(isinstance(z,str)and z for z in (act,line,prompt)):return False
 if not act.startswith('[Shot 1]')or meta['text']not in line or not line.startswith('<d>')or not line.endswith('</d>'):return False
 if act+line not in re.sub(r'\[Shot 1\]\s+','[Shot 1] ',source):return False
 if conflict.search(source.replace(line,'')) or re.search(r'(?i)\b(?:retain|copy|match|use|keep|preserve|reproduce|adopt)\b[^.\n;]{0,55}\bposes?\b|(?:指定|保持|保留|沿用).{0,8}姿势',source.replace(line,'')):return False
 header=source.split('summary:',1)[0]
 if not isinstance(meta.get('source_metadata'),dict):return False
 if not header.startswith('subject_definitions:')or not meta.get('source_metadata',{}).get('header','').startswith(header):return False
 for slot,who in ident.items():
    defs=[z for z in header.splitlines()if z.startswith('<Subject '+who+'>')]
    if len(defs)!=1 or pic.findall(defs[0])!=[str(slot)]or not excludes.search(defs[0]):return False
    start='<Picture '+str(slot)+'>'
    if act.count(start)!=1:return False
    binding=act.split(start,1)[1].split('<Picture ',1)[0]
    if '<Subject '+who+'>' not in binding or not re.search(r'(?i)\bwithout adopting (?:the )?reference background or pose[;.]',binding):return False
 if not re.search(r'(?im)^<Picture '+str(scene)+r'> (?:is|supplies|provides) [^.\n]*\b(?:scene|location|setting|environment)\b',header):return False
 first=re.split(r'(?im)^Beat\s+2\b',act,1)[0]
 if not _first_direction(first) or set(map(int,pic.findall(first)))!=set(orig):return False
 if not set(map(int,pic.findall(act)))<=set(orig):return False
 mapped=pic.sub(lambda m:'<Picture '+str(orig.index(int(m[1]))+1)+'>',act)
 if mapped!=e.get('reference_mapped_action')or not agrees(mapped,line,prompt,meta.get('keep_count')) or prompt.count(line)!=1:return False
 return True

_HEADER = re.compile(r'\[Shot 1\]\s+From \d+:[0-5]\d\.\d{3} to \d+:[0-5]\d\.\d{3},\s*Beat 1\s*—\s*\d+:[0-5]\d\.\d{3}–\d+:[0-5]\d\.\d{3}:\s*')
_CHANGE = re.compile(r'\b(?:first|initial(?:ly)?|before|then|begin\w*|start\w*|opens?|opening|precedes?|preceded|switch\w*|tilt\w*|transition\w*|cuts?|pan|pans|show|next|subsequently|portraits?|instead|never|no|not|avoid|except|only after|delayed|moves? to)\b|开头|开场|首帧|先拍|先看|先展示|先给|不要俯拍|拒绝俯拍|切到|再转|不以',re.I)
_DECL = re.compile(r'(?:In (?:the |a |an )?[\w -]{1,90},\s*)?<Picture ([1-9])> (?:supplies|provides|defines) [\w ,()<>’\'-]{3,300}',re.I)
_ANGLE = re.compile(r'(?:a |an |the )?(?:top[- ]down|overhead|bird[\'’]s[- ]eye) (?:view|shot|camera)\b',re.I)
def _first_direction(text):
    if not isinstance(text,str) or text.count('[Shot 1]')!=1:return False
    before,_,shot=text.partition('[Shot 1]')
    if re.search(r'(?i)\b(?:first|initial(?:ly)?|before|then|begin\w*|start\w*|opens?|opening|preced\w*|switch\w*|tilt\w*|cut to|show|portrait\w*|followed by|(?:no|avoid|never) (?:an? )?(?:top[- ]down|overhead))\b|开头|开场|首帧|先拍|先看|先展示|先给|不要俯拍|不以|切到|再转',before):return False
    lead=_HEADER.match('[Shot 1]'+shot)
    if not lead:return False
    body=('[Shot 1]'+shot)[lead.end():]
    sentences=re.split(r'[.;]\s+',body, maxsplit=10)
    declared=set()
    for clause in sentences:
        clause=clause.strip()
        if _ANGLE.match(clause):
            return not _CHANGE.search(clause)
        stamp=_DECL.fullmatch(clause)
        if not stamp or stamp[1] in declared or _CHANGE.search(clause):return False
        declared.add(stamp[1])
    return False
def _verified_angle(source,meta,plan,scene,actors,unused,*,enabled=False):
    if enabled is not True:return False
    if not _scope(source,meta,plan,scene,actors,unused,enabled=True):return False
    fields=(source,meta.get('prompt'),_render_scope(plan.get('prompt'),meta))
    return all(_first_direction(item) for item in fields)

def _render_scope(plan, meta):
    # Accept the existing compiler's exact introductory paragraph only
    # when the mapped excerpt and the two clock values can be verified.
    key='Opening beat 00:00.000–00:01.000 belongs to this same continuous shot'
    if not isinstance(plan,str) or key not in plan:return plan
    # This pre-route metadata has the source frame count; the render
    # context is attached later. Reconstruct only the supported lattice.
    frames=meta.get('model_frames')
    if type(frames)is not int or frames<60 or (frames-5)%17 or frames!=meta.get('keep_count'):return plan
    render=5+17*((frames+24-5+16)//17)
    if render>362:return plan
    shot=plan.partition('[Shot 1]')[2].strip()
    cuts=[shot.find(t)for t in ('<Subject','<d>','[Shot 2]','Follow the chosen','Perform each described')if t in shot]
    op=shot[:min(cuts)].strip() if cuts else shot
    op='. '.join(op.split('. ')[:2]).strip()
    if not 0<len(op)<=420:return plan
    def fmt(seconds):
        ms=round(seconds*1000)
        return '%02d:%06.3f'%(ms//60000,ms%60000/1000)
    end=1+meta['keep_count']/24
    rend=render/24
    if not 1<end<=rend<=124:return plan
    setup=key+" and may be shown: from the very first frame the image already shows this shot's own framing, subjects and location as described here: "+op+" No other view, establishing view, empty scene, reference still, earlier shot or camera cut appears before, at or after 00:01.000 unless the authored text below explicitly asks for it. During the opening beat keep a quiet natural settle in that same framing with the scene ambience; the authored action and dialogue continue in the same take from about 00:01.000 to "+fmt(end)+". After "+fmt(end)+" until "+fmt(rend)+", hold the final physical state without adding words or events.\n"
    prefix='detailed_description:\n'
    if plan.count(key)!=1 or plan.count(prefix)!=1 or plan.find(prefix)>plan.find(key):return plan
    if key in meta.get('prompt',''):return plan
    # Compilation can terminate the excerpt with a full stop and insert
    # camera style before it. Never skip a neighboring or unknown line.
    for exact in (setup,setup.replace(op+' No other view',op+'. No other view',1)):
        if ('\n'+exact) in plan.partition(prefix)[2].partition('[Shot 1]')[0]:
            return plan.replace(exact,'',1)
    return plan

_TIMING = re.compile(r'\b(?:first|initial\w*|prior|preced\w*|before|prelude|instead|starts?|opening|begins?|lead[- ]?in|only after|after showing|earlier|initially|original pose|establishing|precedes|followed by|frontal|introduct\w*|close[- ]?up of (?:the )?(?:faces?|people))\b|(?:先|开(?:场|头|始)|起始|首[镜帧]|最初|初始|原姿势|正脸|转为|然后|之前|之后再|再切|过渡到|抬镜|从.+转到)',re.I)
def _clean(s):
    return re.sub(r'<d>.*?</d>', '',s,flags=re.S)
def _match(meta,plan):
    units=meta.get('speaker_units')
    provenance=meta.get('action_provenance')
    if not all(type(x)==list and len(x)==1 and type(x[0])==dict for x in (units,provenance)):return False
    person=units[0];event=provenance[0]
    if not all(type(i.get('source_block')) is int and i['source_block']==0 for i in (person,event)):return False
    if 'voice' not in person or person['voice'] is not None:return False
    identity=person.get('subject')
    if type(identity)!=str or not re.fullmatch(r'[1-9]\d*',identity):return False
    actor_ids=meta.get('identity_subjects')
    if type(actor_ids)!=list or len(actor_ids)!=2 or not all(type(z)==str for z in actor_ids) or len(set(actor_ids))!=2 or identity not in actor_ids:return False
    if set(actor_ids)!=set(meta.get('subject_roles',{})):return False
    who=re.findall(r'<Subject ([1-9]\d*)>\s*\(S\d+\)\s*speaks\b', event.get('original_action',''),flags=re.I)
    if who!=[identity]:return False
    slots=meta.get('slot_indices')
    if type(slots)!=list or len(slots)!=9 or not all(type(i)==int for i in slots):return False
    for i,n in enumerate(slots,1):
        if any(type(t)!=int or n!=t for t in (meta.get('slot_'+str(i)),plan.get('route_slot_'+str(i)))):return False
    return True
def eligible(source,meta,plan,scene,actors,unused,*,enabled=False):
    if enabled is not True:return False
    try:
        if not _verified_angle(source,meta,plan,scene,actors,unused,enabled=True):return False
        if not _match(meta,plan):return False
        if _TIMING.search(_clean(source)):return False
        for x in (meta['prompt'],_render_scope(plan['prompt'],meta)):
            # Only compare the creative text. Preserve the compiler's
            # verified pre-roll and generated duration instructions.
            body=_clean(x).split('Follow the chosen total duration,',1)[0]
            if _TIMING.search(body.split('[Shot 1]')[0]):return False
            direction=body.partition('[Shot 1]')[2].split('Beat 2',1)[0]
            if _TIMING.search(direction):return False
        return True
    except (TypeError,ValueError,KeyError,IndexError,AttributeError):
        return False
