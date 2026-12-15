"""Use only an unambiguous global clothing instruction referenced by this shot."""
import re

CLOTH = r'(?:polo|shirt|blouse|dress|suit|coat|jacket|sweater|uniform|t-shirt|hoodie|vest|jumpsuit)'
GARMENT = re.compile(r'\bUse <Picture ([1-9])> for (?:the |his |her )?([^;.\n<>]{0,180}\b'+CLOTH+r'\b[^;.\n<>]{0,160})(?=[.;])',re.I)
ROLE = re.compile(r'<Picture ([1-9])> and <Picture ([1-9])> only (?:for|as) (?:his |her |their )?(?:facial identity\b|face, hairline, brow, eye, and skin-tone identity references\b)',re.I)
CHANGE = re.compile(r"\b(?:changes?|changing|switches|switching|replaces?|removes?|swaps?|different|another|new|second)\b[^.\n;]{0,35}\b(?:outfit|clothes|clothing|costume|wardrobe|"+CLOTH+r")\b|换装|换衣|脱掉|更衣",re.I)
def restore(prompt,source,meta,route):
    if not all(isinstance(t,str) for t in (source,prompt)) or not isinstance(meta,dict) or not isinstance(route,dict):
        return prompt
    if meta.get('visual_only') is not False or any(meta.get(k) for k in (
        'first_frame_enabled','last_frame_enabled','continuation','raw_passthrough',
        'guide_enabled','boundary_image_inherit','carry_image','authored_shot_windows',
        'internal_split_origin','check_cut_only')):
        return prompt
    if route.get('authored_insert_enabled') or route.get('scene_condition_slot'):
        return prompt
    if prompt.count('<d>')!=prompt.count('</d>') or source.count('<d>')!=source.count('</d>'):
        return prompt
    visible=re.sub(r'<d>.*?</d>','',prompt,flags=re.S)
    if re.search(r'(?i)\b(?:no (?:people|person|people visible|presenter|human|character)(?! (?:in (?:the )?background|behind|beside|next to|other than|apart from|except))|empty scene|product only|face (?:is )?(?:hidden|obscured)|(?:with (?:his |her |their )?|his |her |their )back to (?:the )?camera|back (?:is )?(?:turned|facing)|seen only from behind)\b|(?<!背景)(?<!远处)(?:无人出镜|无人物)|人物不出镜|人物不入画|只拍手|仅拍手',visible):
        return prompt
    if re.search(r'(?i)\b(?:instead of|wears?|wearing|put on|dressed in|changes? into|changed into|wearing a different)\b[^.;\n]{0,60}\b'+CLOTH+r'\b|另穿|改穿|改为穿|换上|穿着',visible):
        return prompt
    before,sep,body=source.partition('summary:')
    if not sep or re.search(r'(?i)off[- ]?screen|voice[- ]only|never appears|narrator',before):
        return prompt
    actors=re.findall(r'<Subject (\d+)>',before)
    if len(actors)!=1 or meta.get('identity_subjects')!=actors:
        return prompt
    visual=re.sub(r'<d>.*?</d>','',prompt,flags=re.S)
    if re.search(r'(?i)\b(?:ignore|avoid|discard|exclude|do not use|without)\b[^.;\n]{0,48}\b(?:clothing|outfit|wardrobe|costume)\b|不使用服装|忽略服装|衣服不参考',visual):
        return prompt
    if CHANGE.search(re.sub(r'<d>.*?</d>','',source,flags=re.S)):
        return prompt
    if not re.search(r'(?i)\b(?:clothing|outfit|wardrobe|costume) as defined in subject_definitions\b',visual):
        return prompt
    if re.search(r'(?i)heard only in this shot|not shown|hands?[- ]only|no face|back view only',visual):
        return prompt
    if len(re.findall(r'(?m)^summary:',prompt))!=1 or prompt.find('summary:')>prompt.find('detailed_description:'):
        return prompt
    roles=ROLE.findall(visual)
    if len(set(roles))!=1:return prompt
    face_slots=[route.get('route_slot_'+str(n)) for n in roles[0]]
    if not all(face_slots) or len(set(face_slots))!=2:return prompt
    declared=ROLE.findall(before)
    if len(declared)!=1 or set(map(int,declared[0]))!=set(face_slots):return prompt
    hits=list(GARMENT.finditer(before))
    if len(hits)!=1:return prompt
    m=hits[0]
    slot,clothes=m.groups()
    if int(slot) in face_slots or int(slot) not in meta.get('original_slots',[]):return prompt
    if not re.search(r'(?:^|[.;]\s*)$',before[:m.start()].strip()):return prompt
    if re.search(r"(?i)\b(?:no|never|without|not|change|switch|avoid|except|only when|instead|if|unless|during|after|before|scene|shot|background|phone|holding|sign)\b|[\\{}]",clothes):return prompt
    if len(clothes)>190 or clothes.lower() in visual.lower():return prompt
    if re.search(r'(?i)\b(?:wears|wearing|dressed in)\b[^.;\n]{0,80}\b'+CLOTH+r'\b',visual):return prompt
    if re.search(r'(?i)\b(?:do not|never|except|unless|alternate|optional|may|only if)\b',clothes):
        return prompt
    return re.sub(r'(?m)^summary:',lambda m:'The same presenter wears the '+clothes+'.\nsummary:',prompt,count=1)

resolve = restore
