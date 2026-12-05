"""Assign explicit shot references and inherit a uniquely identified shared scene."""
import json
import re

PIC = re.compile(r"<Picture\s*([1-9])>|(?:参考图|图片|图)\s*([1-9])(?!\d)", re.I)
TAG = re.compile(r"<Picture\s*([1-9])>", re.I)
SHOT = re.compile(r"(?im)^[ \t]*\[Shot[ \t]+(\d+)\](?:[ \t]+At[ \t]+\d+:[0-5]\d(?:\.\d+)?[ \t]*[,，])?[ \t]*")
BIND = re.compile(r"(?im)^\s*\**(?:参考图绑定|本镜参考图|visual references|shot references)\**\s*[:：]([^\n]+)")
SCENE = re.compile(r"场景|布景|环境|背景|地点|scene|setting|environment|location|backdrop|background", re.I)
OBJECT = re.compile(r"人物|人脸|外观|商品|产品|衣服|face|identity|product|wardrobe", re.I)
SHARED = re.compile(r"全片|全程|整段|整个片段|默认|所有镜头|各镜|每镜|throughout|default|all shots|every shot|following shots", re.I)
NEG = re.compile(r"不使用|不要用|禁用|不得|不出现|忽略|排除|不要.*背景|exclude|ignore|do not|never",re.I)
NO_SCENE = re.compile(r"无背景|纯色背景|白底|黑底|新场景|不用.{0,6}场景图|不使用.{0,6}场景图|plain background|new setting",re.I)
def ids(s):
    return list(dict.fromkeys(int(m[1] or m[2]) for m in PIC.finditer(s)))
def role(s):
    return bool(SCENE.search(s) and not OBJECT.search(s) and not NEG.search(s))
def sections(text):
    marks=list(SHOT.finditer(text))
    if not marks:return text,[]
    return text[:marks[0].start()],[(int(m[1]),text[m.end():marks[i+1].start() if i+1<len(marks) else None]) for i,m in enumerate(marks)]
def clauses(text):
    return re.split(r"[\n。；;]|(?<=[.!?])\s+",text)

def has_grouped_shots(meta):
    indices = meta.get("authored_shot_indices")
    return isinstance(indices, list) and len(indices) > 1

SCENE_CATALOG = re.compile(r"^(?:\s*\**)(?:场景设定|场景清单|scene settings|location list)\**\s*[:：]",re.I)
def scope_scene_catalog(text, mapping):
    lines=[]
    for line in text.splitlines(keepends=True):
        if SCENE_CATALOG.match(line):
            entries=re.split(r"(?=[①②③④⑤⑥⑦⑧⑨])",line)
            if len(entries)>2:
                selected=[e.strip().rstrip("；;。") for e in entries[1:]
                          if not TAG.search(e) or any(int(t[1]) in mapping for t in TAG.finditer(e))]
                prefix=SCENE_CATALOG.match(line)[0]
                # Retain general constraints that follow the enumeration.
                tail=re.search(r"(?<=[。.!])(?:场景内不得|所有场景|全片禁止|For all scenes).*$",line,re.I)
                extra=tail[0].strip() if tail else ""
                if extra:selected=[item.replace(extra.rstrip("。"),"").rstrip("。") for item in selected]
                line=prefix+"；".join(selected)+"。"+extra+("\n" if line.endswith("\n") else "")
        lines.append(line)
    return "".join(lines)

def route(plan_text,source,meta_text,inventory):
    plan=json.loads(plan_text); meta=json.loads(meta_text)
    if has_grouped_shots(meta):
        # The compiler already assigned local tags for every shot in the group.
        # A scene route derived from its first shot can remove a later reference.
        return plan_text
    header,shots=sections(source)
    shot=meta.get("shot")
    if not isinstance(shot,int) or [n for n,_ in shots]!=list(range(1,len(shots)+1)) or not 0<=shot<len(shots):
        return plan_text
    if meta.get('first_frame_enabled') or meta.get('last_frame_enabled') or meta.get('continuation'):
        return plan_text
    src=re.sub(r'<d>.*?</d>','',shots[shot][1],flags=re.S)
    src=re.split(r'(?im)^overall_soundscape:|^non_diegetic_music:',src,1)[0]
    listed=BIND.findall(src)
    if not listed:
        # Direct H3 prompts can begin a shot with an enumerated reference-role list.
        head=src.strip().split('\n',1)[0]
        named=re.match(r'^((?:\s*`?<Picture\s+[1-9]>`?\s*[（(][^）)\n]+[）)]\s*[、,，]?)+)',head,re.I)
        if named:listed=[named[1]]
    existing=[plan.get(f'route_slot_{i}',0) for i in range(1,10)]
    declared=set()
    defaults=set()
    for c in clauses(header):
        nums=ids(c)
        if len(nums)==1 and role(c):
            declared.update(nums)
            if SHARED.search(c):defaults.update(nums)
    for b in meta.get('bindings',[]):
        roles=' '.join(str(v) for v in [b.get('role',''),*b.get('roles',[])])
        if role(roles) and isinstance(b.get('original_slot'),int):declared.add(b['original_slot'])
    # Treat positive directives inside the current shot as more specific than global defaults.
    local=set()
    for c in clauses(src):
        nums=ids(c)
        if len(nums)==1 and role(c):local.update(nums)
    if listed:
        for group in re.split(r'[、,，]',listed[0]):
            if role(group):local.update(ids(group))
    mentioned=ids(src)
    explicit=[i for i in mentioned if i in declared or i in local]
    default=defaults if defaults else declared
    if len(listed)>1:return plan_text
    if listed:
        chosen=list(dict.fromkeys(ids(listed[0])+mentioned))
    elif explicit or len(default)==1:
        chosen=[i for i in existing if i and i not in declared]
        chosen=list(dict.fromkeys(chosen+mentioned))
    else:return plan_text
    background=explicit or ([] if NO_SCENE.search(src) or len(default)!=1 else list(default))
    chosen=list(dict.fromkeys(chosen+background))
    flags=inventory.strip().lower().split(',')
    available={i for i,f in enumerate(flags,1) if f in ('false','0')} if len(flags)==9 else set(existing)
    if not chosen or any(i not in available for i in chosen):return plan_text
    if listed and not background and len(default)>1 and not NO_SCENE.search(src):
        # Ambiguous shared scene: retain upstream scene choices without adding unrelated people/products.
        chosen+= [i for i in existing if i in declared and i not in chosen]
    # Keep upstream order and remap every local H3 picture tag, preserving dialogue, voice slots and crop flags.
    old=[(i,v) for i,v in enumerate(existing,1) if v in chosen]
    old.extend((0,v) for v in chosen if v not in existing)
    mapping={i:j for j,(i,v) in enumerate(old,1) if i}
    if not background and [v for i,v in old]==[v for v in existing if v]:return plan_text
    p=plan.get('prompt','')
    chunks=re.split(r'(<d>.*?</d>)',p,flags=re.S)
    for k in range(0,len(chunks),2):
        chunks[k]=scope_scene_catalog(chunks[k],mapping)
        chunks[k]=TAG.sub(lambda m:f'<Picture {mapping[int(m[1])] }>' if int(m[1]) in mapping else 'an unbound reference',chunks[k])
    plan['prompt']=''.join(chunks)
    if background:
        tags=', '.join(f'<Picture {j}>' for j,(_,v) in enumerate(old,1) if v in background)
        direction=f'Render this shot in the setting shown in {tags}. Use the setting as environment reference.'
        plan['prompt']=re.sub(r'(?im)^(detailed_description:|integrated_multimodal_description:)[ \t]*$',lambda m:m[0]+'\n'+direction,plan['prompt'],count=1) if re.search(r'(?im)^(detailed_description:|integrated_multimodal_description:)[ \t]*$',plan['prompt']) else direction+'\n'+plan['prompt']
    for j in range(1,10):
        plan[f'route_slot_{j}']=old[j-1][1] if j<=len(old) else 0
    crop=[plan.get(f'crop_{i}',False) for i,v in old]
    for j in range(1,10):plan[f'crop_{j}']=crop[j-1] if j<=len(crop) else False
    return json.dumps(plan,ensure_ascii=False)

class PPCShotReferenceSceneRoute:
    CATEGORY='PPC/Shot isolation'
    FUNCTION='apply'
    RETURN_TYPES=('STRING',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{key:('STRING',{'forceInput':True}) for key in ('plan','source','metadata','inventory')},
                'optional':{'scene_condition_contract':('BOOLEAN',{'default':False}),
                            'spoken_action_timing':('BOOLEAN',{'default':False}),
                            'scope_texture_labels':('BOOLEAN',{'default':False})}}
    def apply(self,plan,source,metadata,inventory,scene_condition_contract=False,spoken_action_timing=False,scope_texture_labels=False):
        result=route(plan,source,metadata,inventory)
        if scene_condition_contract:
            from .shot_scene_conditions import contract
            result=contract(result,source,metadata,inventory)
        if spoken_action_timing and not json.loads(metadata).get('raw_passthrough'):
            from .spoken_action_cues import normalize_action_cues
            compiled=json.loads(result)
            prompt=compiled.get('prompt')
            if isinstance(prompt,str):
                normalized=normalize_action_cues(prompt)
                if normalized!=prompt:
                    compiled['prompt']=normalized
                    result=json.dumps(compiled,ensure_ascii=False)
        if scope_texture_labels:
            from .texture_shot_labels import scope_texture_labels as scope_labels
            result=scope_labels(result,source,metadata)
        return (result,)
from .authored_still_presentation import PPCAuthoredStillPresentation
NODE_CLASS_MAPPINGS={'PPCShotReferenceSceneRoute':PPCShotReferenceSceneRoute,
                     'PPCAuthoredStillPresentation':PPCAuthoredStillPresentation}
