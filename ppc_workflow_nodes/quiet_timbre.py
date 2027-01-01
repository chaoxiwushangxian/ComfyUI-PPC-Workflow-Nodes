"""Only isolate an explicitly silent, independently authored visual shot.
No inference about gaps within a spoken line or about an untagged narrator.
"""
import re

_BOUND = re.compile(r'(?im)^<Subject 1> \(S1\), voice identity referenced by <Audio 1>\.[ \t]*$')
_TIMBRE = re.compile(r'(?im)^<Audio 1>:[ \t]*(?:voice[- ]timbre only|timbre reference only|仅供音色参考|仅作音色参考)[.。]?[ \t]*$')
_QUIET = re.compile(r'(?im)^(?:(?:a |an )?silent (?:close[- ]?up|insert|shot|view|cutaway|detail|wide|medium|hold|pause)\b|(?:no dialogue|no speech|the (?:host|presenter|speaker) (?:remains|stays) silent)[., !]|(?:本镜|此镜|全镜)?(?:静音|无台词|无口播|无对白|无人声|保持闭口|不说话|静默)(?:[。！，、,.\s]|$))')
_RISK = re.compile(r'(?i)<\s*/?\s*(?:d|video|motion|audio)\b|(?:\boff[- ]?screen\b|\b(?:audio|sound\w*|ambien\w*|footsteps?|effects?|rustl\w*|clinks?|clicks?|foley|room tone|music\w*|playback|vocal\w*|voices?|voice[- ]?over|dialog\w*|speaks?|speaking|speech|narrat\w*|shouts?|whispers?|sings?|lyrics?|record\w*|asks?|says?|yells?|reads?|mouths?|talk\w*|hums?|laughs?|sighs?|cries|responds?|breath\w*|coughs?|sneezes?|chews?|eats?|drinks?|but|except|unless|until|instead|ignore|not|cancel|override)\b)|环境声|房间底噪|音效|背景声|脚步声|配乐|音乐|旁白|画外|对白|台词|讲|说|唱|低语|解说|口播|声音|人声|朗读|配音|原声|播报|音频|念|喊|咳|笑|哭|吃|喝|取消|忽略|除了|除非|不过|但是|不要|并非|不是|而是')
_TAIL = re.compile(r"(?i)(?:voice|speech|dialogue) only[.!]?(?:[ \t]+no (?:other people['’]s off-screen voices|off-screen voices|additional voices|music, no extra speech)\.)?|仅(?:口播|人声|对白)[。！]?")
def quiet_prompt(source, segments, i):
    """Return adjusted prompt, or None to keep the entire original route."""
    if not isinstance(source,str) or not 0 < len(source) <= 32000 or not isinstance(segments,list) or not 2<=len(segments)<=10:
        return None
    s=segments[i]
    if not isinstance(s,dict) or s.get('visual_only') is not True or s.get('native_audio') is not True:
        return None
    if s.get('text')!='' or s.get('speaker_units')!=[] or s.get('source_blocks')!=[] or s.get('guide_enabled') is not False or s.get('continuation') is not False:
        return None
    if any(s.get(k) for k in ('first_frame_enabled','raw_passthrough','voice_visual_scope','authored_shot_windows','internal_split_origin','confirmed_group_voice_slots','_explicit_mixed_v1')):
        return None
    if s.get('identity_subjects')!=['1'] or s.get('declared_subjects')!=['1'] or s.get('subject_roles')!={'1':'person'}:
        return None
    if not all(isinstance(a,dict) and type(a.get('shot')) is int and a['shot']==j and type(a.get('segment_index')) is int and a['segment_index']==j for j,a in enumerate(segments)):
        return None
    raw=source.replace('\r\n','\n').strip()
    if raw.count('detailed_description:')!=1 or raw.count('overall_soundscape:')!=1 or raw.count('non_diegetic_music:')>1:
        return None
    head,_,rest=raw.partition('\ndetailed_description:\n')
    defs,sep,summary=head.partition('\nsummary:')
    if not sep or not defs.startswith('subject_definitions:\n') or len(_BOUND.findall(defs))!=1 or len(_TIMBRE.findall(defs))!=1:
        return None
    scrub=_BOUND.sub('',_TIMBRE.sub('',raw))
    if re.search(r'(?i)<\s*(?:Audio|Motion|Video)\b|<Subject\s+(?!1>)|\(S(?!1\))\d+\)|\b(?:recording|soundtrack|playback|uploaded audio|reference audio|original audio|original sound|voice[- ]?over|narrat\w*|dubbed|podcast|dialogue continues)\b|旁白|原声|录音|参考音频|画外音|朗读|配音|跟读|人声延续|贯穿全片|全程口播',scrub):
        return None
    desc,sep,tail=rest.partition('\noverall_soundscape:\n')
    sound,musicsep,music=tail.partition('\nnon_diegetic_music:')
    if not sep or not _TAIL.fullmatch(sound.strip()) or (musicsep and music.strip().lower().rstrip('.。') not in ('n/a','none','无','无音乐','no music')):
        return None
    shots=re.split(r'(?m)^\[Shot ([1-9]\d?)\][ \t]*\n',desc)
    if shots[0].strip() or shots[1::2]!=[str(j+1) for j in range(len(segments))]:
        return None
    action=shots[2*i+2].strip()
    if not action or len(action)>1600 or not _QUIET.match(action) or _RISK.search(_QUIET.sub('',action,count=1)):
        return None
    if any('<d>' not in shots[2*j+2] or not a.get('source_blocks') or a.get('visual_only') is not False for j,a in enumerate(segments) if j!=i and not a.get('visual_only')):
        return None
    if not any(a.get('source_blocks') and a.get('text') for a in segments):
        return None
    p=s.get('prompt')
    if not isinstance(p,str) or len(p)>32000 or p.count('overall_soundscape:')!=1 or p.count('non_diegetic_music:')!=1 or re.search(r'(?i)<\s*/?\s*(?:audio|d|motion|video)\b',p):
        return None
    visual,_,rest=p.partition('\noverall_soundscape:\n')
    bed,_,music=rest.partition('\nnon_diegetic_music:')
    if (not bed.startswith('Only the specified location ambience and physical action sounds are audible. Keep the subject silent,')
            or 'The soundtrack contains no spoken voice.' not in visual or music.strip().lower().rstrip('.。') not in ('n/a','none','无','无音乐','no music')):
        return None
    if not _TAIL.fullmatch(bed.strip().split('\n')[-1].strip()) or bed.strip().split('\n')[-1].strip()!=sound.strip():
        return None
    key='<Subject 1> (S1), voice identity referenced by .'
    if visual.count(key)!=1 or visual.count('detailed_description:')!=1:
        return None
    local=visual.split('detailed_description:')[1].split('[Shot 1]\n')
    if len(local)!=2 or local[1].split('\n\n')[0].strip()!=action:
        return None
    visual=visual.replace(key,'<Subject 1> (S1).')
    return visual+'\noverall_soundscape:\nSilent interval. No human voice or background speech.\n\nnon_diegetic_music:'+music
