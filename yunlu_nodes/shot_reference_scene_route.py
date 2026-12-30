"""Assign explicit shot references and inherit a uniquely identified shared scene."""
import json
import re

from .shot_group_metadata import has_grouped_shots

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
# A background mentioned only to exclude it is not a setting request.
EXCLUDED_SCENE = re.compile(
    r"\b(?:is|are|was|were|should|must|shall|will|can)\s+(?:be\s+)?not\s+(?:be\s+)?"
    r"(?:copied|carried|included|used|recreated|reproduced|shown|imported|retained|brought|enter|appear|copy|use|carry|recreate|reproduce|include|show|bring)\b"
    r"|\b(?:does|did)\s+not\s+(?:enter|appear|carry|belong|apply)\b"
    r"|(?:背景|布景|场景|环境)[^。；，,\n]{0,48}(?:不(?:要|得|应|可|必|能|予|允许)?(?:带入|复制|沿用|保留|使用|采用|照搬|入镜|出镜|出现|显示|引入|移入|搬入|进入)|禁止(?:带入|复制|使用|照搬))"
    r"|(?:不(?:要|得|应|可|必|能|予)?(?:复制|照搬|带入|沿用|保留|使用|采用)|禁止(?:带入|复制|使用|照搬))[^。；，,\n]{0,48}(?:背景|布景|场景|环境)", re.I)
AFFIRM_SCENE = re.compile(
    r"\b(?:use|keep|retain|match|follow|preserve)\b.{0,52}\b(?:background|setting|environment|backdrop)\b"
    r"|\b(?:background|setting|environment|backdrop)\b.{0,50}\b(?:is|are|stays?)\s+(?:retained|used|kept|unchanged|preserved)\b"
    r"|(?:背景|场景|环境|布景)(?:保持不变|照旧|不变|保留|沿用)|(?:为|作为|是)(?:默认)?(?:背景|环境|场景|布景)"
    r"|(?:沿用|使用|采用|保留|保持|参照).{0,24}(?:背景|场景|环境|布景)", re.I)
def reference_role(text):
    if not ids(text) or not (EXCLUDED_SCENE.search(text) or NEG.search(text)):
        return role(text)
    # Keep independent affirmative scene instructions in a mixed clause.
    bits=re.split(r"[,，]|\b(?:but|while|and)\b|但是|但|同时",text,flags=re.I)
    if len(bits)<2 or (not role(text) and not NEG.search(text)):
        return False
    return any(ids(bit) and role(bit) and not EXCLUDED_SCENE.search(bit)
               and AFFIRM_SCENE.search(bit) for bit in bits)



# A shot can override an inherited scene without rejecting a product in that image.
_SCENE_NOUN = r"(?:background|setting|backdrop|environment|scene|location)\b"
_SCENE_PIC = r"(?:<Picture\s*[1-9]>|(?:参考图|图片|图)\s*[1-9])"
_SCENE_TARGET = rf"(?:(?:the|its|this|that|default|shared|original|same)\s+)*(?:{_SCENE_PIC}(?:'s)?\s+)?{_SCENE_NOUN}(?:\s+(?:of|in|from|shown in)\s+{_SCENE_PIC})?"
_SCENE_VETO = re.compile(
    rf"\b(?:do not|don't|never|must not|cannot|avoid)\s+(?:use|copy|keep|reuse|retain|recreate|import|show|bring|carry|match|using|copying)\s+(?:{_SCENE_TARGET}|{_SCENE_PIC}\s+as\s+{_SCENE_TARGET})"
    rf"|(?:{_SCENE_TARGET}|{_SCENE_PIC}(?=\s+(?:is|must|should|will)\s+not\s+(?:be\s+)?\w+\s+as\s+{_SCENE_TARGET}))\s+(?:is|must|should|will|shall)\s+not\s+(?:be\s+)?(?:used|copied|retained|included|recreated|shown|appear|enter)\b"
    rf"|(?:不(?:要|得|应|可|必|能)?|禁止)(?:再)?(?:使用|用|复制|沿用|保留|采用|照搬|引入|带入)(?:默认|原有|全片|该|此)?(?:{_SCENE_PIC}(?:的|作为|当作|做|作)?)?(?:背景|环境|布景|场景)(?!里|中|上|的)"
    rf"|(?:{_SCENE_PIC}的?)?(?:背景|环境|布景|场景)(?:不(?:要|得|应|可|必|能)?|禁止)(?:使用|复制|沿用|保留|带入|出现|入镜|照搬)",re.I)

def scene_exclusions(src):
    blocked=set()
    disable_default=False
    for part in clauses(src):
        for hit in _SCENE_VETO.finditer(part):
            # An excluded prop located in a background does not negate the setting.
            if re.search(r"\b(?:in|on|against|within|from)\s+$",part[:hit.start()],re.I):
                continue
            if re.match(r"\s+(?:music|sound|noise|audio|track|voice|score|objects?|props?)\b|音乐|音效|声音|音轨|杂音",part[hit.end():],re.I):
                continue
            slots=ids(hit[0])
            if slots:
                blocked.update(slots)
            else:
                disable_default=True
    return blocked,disable_default

def sections(text):
    marks=list(SHOT.finditer(text))
    if not marks:return text,[]
    return text[:marks[0].start()],[(int(m[1]),text[m.end():marks[i+1].start() if i+1<len(marks) else None]) for i,m in enumerate(marks)]
def clauses(text):
    return re.split(r"[\n。；;]|(?<=[.!?])\s+",text)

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
        if len(nums)==1 and reference_role(c):
            declared.update(nums)
            if SHARED.search(c):defaults.update(nums)
    for b in meta.get('bindings',[]):
        roles=' '.join(str(v) for v in [b.get('role',''),*b.get('roles',[])])
        if role(roles) and isinstance(b.get('original_slot'),int):declared.add(b['original_slot'])
    # Treat positive directives inside the current shot as more specific than global defaults.
    local=set()
    for c in clauses(src):
        nums=ids(c)
        if len(nums)==1 and reference_role(c):local.update(nums)
    if listed:
        for group in re.split(r'[、,，]',listed[0]):
            if reference_role(group):local.update(ids(group))
    mentioned=ids(src)
    blocked,disable_default=scene_exclusions(src)
    explicit=[i for i in mentioned if i not in blocked and (i in local or (i in declared and not disable_default))]
    default=defaults if defaults else declared
    if disable_default or default & blocked:
        # Do not infer an alternative from an ambiguous catalogue.
        default=set()
    if not explicit and (disable_default or blocked) and not listed:
        return plan_text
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
                            'scope_texture_labels':('BOOLEAN',{'default':False}),
                            'restore_scoped_wardrobe':('BOOLEAN',{'default':False}),
                            'scope_still_intent':('BOOLEAN',{'default':False}),
                            'preserve_scene_detail':('BOOLEAN',{'default':False}),
                            'restore_visible_wardrobe':('BOOLEAN',{'default':False}),
                            'scope_silent_references':('BOOLEAN',{'default':False}),
                            'restore_visible_identity':('BOOLEAN',{'default':False}),
                            'separate_speaker_scene':('BOOLEAN',{'default':False}),
                            'preserve_separate_detail':('BOOLEAN',{'default':False}),
                            'scope_spoken_hands':('BOOLEAN',{'default':False}),
                            'scope_continued_presenter':('BOOLEAN',{'default':False}),
                            'scope_outfit_slots':('BOOLEAN',{'default':False}),
                            'label_active_sheet':('BOOLEAN',{'default':False}),
                            'separate_overhead_cast':('BOOLEAN',{'default':False}),
                            'isolate_hands_voiceover':('BOOLEAN',{'default':False})}}
    def apply(self,plan,source,metadata,inventory,scene_condition_contract=False,spoken_action_timing=False,scope_texture_labels=False,restore_scoped_wardrobe=False,scope_still_intent=False,preserve_scene_detail=False,restore_visible_wardrobe=False,scope_silent_references=False,restore_visible_identity=False,separate_speaker_scene=False,preserve_separate_detail=False,scope_spoken_hands=False,scope_continued_presenter=False,scope_outfit_slots=False,label_active_sheet=False,separate_overhead_cast=False,isolate_hands_voiceover=False):
        result=route(plan,source,metadata,inventory)
        if scene_condition_contract:
            from .shot_scene_conditions import contract
            scoped=result
            result=contract(result,source,metadata,inventory,scope_still_intent=scope_still_intent,
                            separate_speaker_scene=separate_speaker_scene,
                            separate_overhead_cast=(scene_condition_contract is True and separate_overhead_cast is True))
            if (scene_condition_contract is True and separate_speaker_scene is True
                    and preserve_separate_detail is True):
                from .separate_detail import restore
                result = restore(plan, scoped, result, source, metadata, inventory)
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
        if restore_scoped_wardrobe is True:
            from .wardrobe import resolve
            compiled = json.loads(result)
            prompt = compiled.get('prompt')
            if isinstance(prompt, str):
                restored = resolve(prompt, source, json.loads(metadata), compiled)
                if restored != prompt:
                    compiled['prompt'] = restored
                    result = json.dumps(compiled, ensure_ascii=False)
        if preserve_scene_detail is True and scene_condition_contract is True:
            from .scene_detail import restore_detail
            result=restore_detail(plan,result,metadata,inventory)
        if restore_visible_wardrobe is True and scene_condition_contract is True:
            from .visible_wardrobe import restore
            compiled = json.loads(result)
            prompt = compiled.get("prompt")
            restored = restore(prompt, source, json.loads(metadata), compiled)
            if restored != prompt:
                compiled["prompt"] = restored
                result = json.dumps(compiled, ensure_ascii=False)
        if scope_silent_references is True and scene_condition_contract is True:
            from .silent_reference_scope import apply_scope
            result=apply_scope(plan, source, metadata, inventory, result, enabled=True)
        if restore_visible_identity is True and scene_condition_contract is True:
            from .visible_identity import restore
            result=restore(source, metadata, inventory, result)
            from .silent_identity_scope import isolate
            result=isolate(source, metadata, inventory, result)
        if scope_spoken_hands is True and scene_condition_contract is True:
            from .spoken_hand_scope import isolate
            result=isolate(source,metadata,result)
        if scope_continued_presenter is True and scene_condition_contract is True:
            from .continued_presenter import cue
            compiled = json.loads(result)
            updated = cue(source, json.loads(metadata), compiled)
            if updated is not compiled:
                result = json.dumps(updated, ensure_ascii=False)
        if scope_outfit_slots is True and scene_condition_contract is True:
            from .wardrobe_slots import isolate as isolate_outfits
            compiled = json.loads(result)
            updated = isolate_outfits(json.loads(metadata), compiled, source)
            if updated is not compiled:
                result = json.dumps(updated, ensure_ascii=False)
        if label_active_sheet is True and restore_visible_identity is True and scene_condition_contract is True:
            from .active_sheet import restore as label_sheet
            result = label_sheet(source, metadata, inventory, result)
        if isolate_hands_voiceover is True and scene_condition_contract is True:
            from .hand_narration import only_hands
            result = only_hands(source, metadata, result, True, plan=plan, inventory=inventory)
        return (result,)
from .authored_still_presentation import PPCAuthoredStillPresentation
NODE_CLASS_MAPPINGS={'PPCShotReferenceSceneRoute':PPCShotReferenceSceneRoute,
                     'PPCAuthoredStillPresentation':PPCAuthoredStillPresentation}
