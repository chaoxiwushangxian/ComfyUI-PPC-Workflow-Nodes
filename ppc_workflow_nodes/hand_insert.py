"""Isolate hands-only inserts in protected shot plans. Uncertain cases retain the current graph."""
import re
from . import shot_visibility as visibility
def isolate(v, script, seg):
    t=v.get('generation_prompt')
    if not isinstance(script,str) or not isinstance(t,str) or not isinstance(seg,dict) or not isinstance(seg.get('prompt'),str)  or not visibility._valid(script,seg,t):
        return v
    if v.get('use_character') is not True or v.get('use_product') is not True or not isinstance(v.get('audio_1'),(str,type(None))):
        return v
    if any(not (v.get(k) is None or v.get(k) is False or (isinstance(v.get(k),str) and v.get(k)=='')) for k in ('audio_2','audio_3','video_1','video_2','video_3','vip_authored_wardrobe_only')):
        return v
    if seg.get('continuation') is not False or any(seg.get(k) for k in ('guide_enabled','first_frame_enabled','last_frame_enabled','transition','boundary_image_inherit','authored_shot_windows','raw_passthrough','internal_split_origin')):
        return v
    blocks=re.split(r'(?im)^\s*\[Shot\s+(\d+)\]\s*',script)
    i=seg.get('shot')
    if type(i)!=int or not 0<=i<len(blocks)//2 or blocks[1::2]!=list(map(str,range(1,len(blocks)//2+1))):
        return v
    body=re.split(r'(?im)^\s*(?:overall_soundscape|non_diegetic_music):',blocks[2*i+2])[0].strip()
    tags=lambda s:re.findall(r'(?s)<d>.*?</d>',s)
    quiet=seg.get('visual_only') is True
    if visibility._role(body)!='hands' or len(tags(body))!=int(not quiet) or tags(body)!=tags(t) or tags(body)!=tags(seg.get('prompt','')):
        return v
    direct=re.sub(r'(?s)<d>.*?</d>','',body)
    if not re.search(r'(?i)hands? only|只露手|仅拍双手',direct) or (not quiet and not re.search(r'(?i)voice[- ]?over|画外音|旁白',direct)):
        return v
    if not re.search(r'(?i)\b(?:navy|black|white|grey|gray|blue|pink|brown|red|green|yellow|beige)\s+(?:\w+ ){0,2}sleeves?\b|(?:藏青|黑|白|蓝|黄|红|灰)色.{0,5}袖',direct):
        return v
    if re.search(r'(?i)flashback|montage|dissolve|transition|single take|reflection|mirror|portrait|tattoo|jewelry|reference hand|<Video|<Subject (?!1>)|首帧|尾帧|倒影|镜面|转场|闪回|蒙太奇|纹身|一镜到底',script):
        return v
    if quiet:
        return _quiet(v,script,seg,visibility,body)
    if not v.get('audio_1') and not re.search(r'(?i)voice|音色',script.partition('summary:')[0]):
        return v
    old='{{person_ref}} identifies the off-camera speaker <Subject 1> and the hands and sleeves only.'
    if t.count(old)!=1 or t.count('{{person_ref}}')!=1 or '{{product_ref}}' not in t or t.count('[Shot ')!=1:
        return v
    pre,sep,post=t.partition('[Shot 1]')
    if not sep or not all(l.strip() in post for l in body.splitlines() if l.strip()):
        return v
    pre=pre.replace(old,'<Subject 1> speaks off camera. Frame only the described hands, sleeves, product and setting from the first frame.')
    pre=pre.replace('Use the character reference for hand appearance and sleeve continuity only.','Keep the authored sleeve and hand details consistent.').replace('Character references define identity only.','')
    if re.search(r'(?i)character reference|character asset|person_ref|visible mouth',pre):
        return v
    return dict(v,generation_prompt=pre+sep+post,use_character=False,character_file='',character_base64='',character_sha256='',character_bytes=0,character_owner_tag='',character_transport='base64')


def _quiet(v,script,seg,visibility,body):
    t=v['generation_prompt']
    pre,sep,tail=t.partition('[Shot 1]')
    norm=lambda s:' '.join(s.split())
    if not sep or '[Shot ' in tail or norm(body)!=norm(tail.partition('overall_soundscape:')[0]):
        return v
    if any(seg.get(k) for k in ('speaker_units','text','source_blocks')) or not re.search(r'(?i)\bno (?:speech|dialogue)\b|无口播|无对白',body):
        return v
    if re.search(r'(?i)<Audio|<Picture|<Motion|voice[- ]?over|旁白|画外音|<Subject|source audio|soundtrack reference|原声直通',body+tail):
        return v
    controls=re.sub(r'(?im)^Keep the original audio effects <Audio 1>\.[ 	]*$', '', script) if v.get('audio_1') else script
    if re.search(r'(?i)<Picture|<Motion|<Video|original audio|source audio|原声直通|logo overlay|title card|reference background|指定转场|字幕卡',controls):
        return v
    if not all(token in pre for token in ('{{person_ref}}','{{product_ref}}','This is a visual-only interval.','Mouth logic:', 'the product held and shown by')):
        return v
    env=[l for l in pre.splitlines() if re.fullmatch(r'<Picture ([1-9])>: environment reference only \(background, room layout and lighting\); no person from <Picture \1> appears\.',l)]
    if len(env)!=1 or len(re.findall(r'<Picture \d+>',pre))!=2 or len(re.findall(r'<Scene [1-4]>',body))!=1:
        return v
    if not re.search(r'(?i)flat|stationary|静置|平放',body):
        return v
    retention=seg['prompt'].partition('retention_analysis:')[2].partition('detailed_description:')[0]
    if not retention or not re.search(r'(?i)^(?:[^<>]*)(?:same (?:shop|room|counter|scene)|同一场景)',retention):
        return v
    retention=re.sub(r'(?im)^One (?:presenter|host) and one ', 'One ',retention)
    retention=retention.replace('Preserve the same person, facial proportions, age, hair, clothing and accessories. Compare all references assigned to each identity together.','Keep the sleeve and hand details consistent.').replace('Dialogue is heard only. ','')
    display=visibility._display_instructions(pre.partition('summary:')[0]).replace(' All spoken language is heard only, never rendered as text.','')+retention
    if not display or re.search(r'(?i)\b(?:presenter|person|host|face|hair|lips|mouth|handheld)\b|人物|人脸',display):
        return v
    header=('subject_definitions:\n{{product_ref}} supplies only the product shape, color, buttons, materials and printed details. '
            'Use the exact placement and motion described in the shot.\n'+env[0]+'\n'+display+
            'summary:\nShow only the specified hands, sleeves, product and surroundings from the opening frame. '
            'Stay inside the assigned scene. No portrait, reference still or cutaway. '
            'Keep the requested physical action, object sounds and ambience without speech.\ndetailed_description:\n')
    w=dict(v,generation_prompt=header+sep+tail,use_character=False,character_file='',character_base64='',character_sha256='',character_bytes=0,character_owner_tag='',character_transport='base64')
    return visibility._without_voice(w,script,seg)
