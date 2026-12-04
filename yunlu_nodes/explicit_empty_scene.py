"""Honor an explicit empty-scene shot with its own declared visual reference list."""
import json,re
from .shot_reference_scene_route import has_grouped_shots
SHOTS=re.compile(r"(?im)^\s*\[Shot\s+(\d+)\][^\n]*$")
BIND=re.compile(r"(?im)^[ \t*]*(?:参考图绑定|本镜参考图|visual references|shot references)[* \t]*[:：]([^\n]+)")
PIC=re.compile(r"<Picture\s+(\d+)>|(?:参考图|图片|图)\s*(\d+)",re.I)
def slot(m):return int(m[1] or m[2])
EMPTY=re.compile(r"空镜|画面无人|无人出镜|unoccupied scene|empty establishing shot|no people (?:are )?(?:visible|in frame)",re.I)
OFF=re.compile(r"人物不入画|无人出镜|no on-screen presenter|no people (?:are )?(?:visible|in frame)",re.I)
# A negated empty-shot direction must leave the upstream routing decision intact.
NEGATED_EMPTY = re.compile(
    r"(?:不要|不能|不得|禁止|不可|不应|拒绝|不要再|不是|并非|取消|避免)"
    r"[^，。！？、；;：:\n]{0,10}(?:空镜|画面无人|无人出镜|人物不入画)"
    r"|(?:\b(?:not|never|avoid|without)\b|do not|don't)\s+(?:(?:an?|the|show|use|film)\s+){0,3}"
    r"(?:empty establishing shot|unoccupied scene|no people|no on-screen presenter)",
    re.I,
)


def scope(plan_text, source, segment_json):
    meta=json.loads(segment_json)
    if has_grouped_shots(meta):
        return plan_text
    plan=json.loads(plan_text)
    if meta.get('guide_enabled') or meta.get('continuation') or meta.get('first_frame_enabled') or meta.get('last_frame_enabled'):
        return plan_text
    # This route addresses native speech without externally bound voice references.
    if any(isinstance(x,dict) and x.get('voice') for x in meta.get('speaker_units',[])):
        return plan_text
    if any(plan.get(f'route_audio_slot_{i}') not in (None, 0, '0', '') for i in range(1, 4)):
        return plan_text
    marks=list(SHOTS.finditer(source))
    index=meta.get('shot')
    if not isinstance(index,int) or not 0<=index<len(marks) or int(marks[index][1])!=index+1:
        return plan_text
    body=source[marks[index].end():marks[index+1].start() if index+1<len(marks) else len(source)]
    body=re.split(r'(?im)^overall_soundscape:|^non_diegetic_music:',body,1)[0].strip()
    visual=re.sub(r'<d>.*?</d>','',body,flags=re.S)
    if NEGATED_EMPTY.search(visual):
        return plan_text
    binding=BIND.findall(visual)
    if len(binding)!=1 or not EMPTY.search(visual) or not OFF.search(visual):
        return plan_text
    slots=list(dict.fromkeys(slot(m) for m in PIC.finditer(binding[0])))
    mentioned={slot(m) for m in PIC.finditer(visual)}
    if not slots or mentioned!=set(slots) or any(not 1<=s<=9 for s in slots):
        return plan_text
    # All authored picture numbers belong to the explicit visual list. Keep the original order.
    # Decline ambiguous cuts, identity portraits, or split actions; retain the previous plan.
    if re.search(r'人物外观|人物造型|face reference|identity reference|由空镜切到人物|随后人物入画|then enters the frame',binding[0]+'\n'+visual,re.I):
        return plan_text
    prior=plan.get('prompt','')
    lines=lambda t:re.findall(r'<d>.*?</d>',t,flags=re.S)
    if not lines(body) or lines(body)!=lines(prior) or re.search(r'<Audio\s+\d+>',prior,re.I):
        return plan_text
    local={orig:i for i,orig in enumerate(slots,1)}
    parts=re.split(r'(<d>.*?</d>)',body,flags=re.S)
    for i in range(0,len(parts),2):
        parts[i]=PIC.sub(lambda m:f'<Picture {local[slot(m)]}>',parts[i])
    tail=re.search(r'(?ims)^overall_soundscape:.*$',prior)
    plan['prompt']=('subject_definitions:\nThe speaking narrator is off-screen.\nsummary:\n'
        'Film the authored scenery during the narration. The camera shows no presenter.\n'
        'detailed_description:\n' + ''.join(parts) + ('\n'+tail[0] if tail else ''))
    for i in range(1,10):
        plan[f'route_slot_{i}']=slots[i-1] if i<=len(slots) else 0
        plan[f'crop_{i}']=False
    return json.dumps(plan,ensure_ascii=False)
class PPCExplicitEmptySceneReferences:
    CATEGORY='PPC/Shot isolation'
    RETURN_TYPES=('STRING',)
    FUNCTION='apply'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'segment_json':('STRING',{'forceInput':True}),'source':('STRING',{'forceInput':True}),'shot_metadata':('STRING',{'forceInput':True})}}
    def apply(self,segment_json,source,shot_metadata):
        return (scope(segment_json,source,shot_metadata),)
NODE_CLASS_MAPPINGS={'PPCExplicitEmptySceneReferences':PPCExplicitEmptySceneReferences}
