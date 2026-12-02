"""Resolve a recurring on-screen subject's location from explicit shot-level anchors."""
import re

from .shot_reference_scene_route import clauses, ids, NEG, NO_SCENE, SHARED


LOCATION = re.compile(r"\b(?:scene|setting|location|exterior|interior|backdrop|background|courtyard|studio|storefront)\b|场景|地点|外景|内景|场地|布景", re.I)
FRESH_PLACE = re.compile(r"\b(?:another|different|new|unrelated)\s+(?:room|site|place|location|setting|space|building)|(?:switch|cuts?|moves?|relocates?)\s+to\s+(?:an?\s+)?(?:new|different|another)\b|另一个地点|另一处|转到新|换到新|换场|新场地", re.I)
DEFINITION = re.compile(r"^\s*(?:[<【*]*)\s*(?:Picture|参考图|图片|图)\s*[1-9]\s*[>】*]*\s*(?:(?:is|shows|depicts|provides|defines|gives)\b|[:：为是])",re.I)
CROP_DETAIL = re.compile(r"\b(?:side face|part of (?:her|his|their) face|only (?:her|his|their) hands)\b|侧脸局部|只露出手",re.I)
ACTOR_ROLE = re.compile(r"speaker_identity|person_identity|character_identity|人物外观",re.I)


def location_anchor(header, bodies, plates, index, metadata):
    actor_slots = {b.get("original_slot") for b in metadata.get("bindings", [])
                   if ACTOR_ROLE.search(" ".join([str(b.get("role","")), *map(str,b.get("roles",[]))]))}
    if not actor_slots:
        return None
    locations = set()
    definitions = re.split(r"(?im)^summary:|^retention_analysis:|^detailed_description:",header,maxsplit=1)[0]
    for line in clauses(definitions):
        refs = ids(line)
        if len(refs)!=1 or not DEFINITION.search(line) or NEG.search(line):
            continue
        if SHARED.search(line):
            # Global defaults retain their existing per-shot precedence.
            return None
        if LOCATION.search(line):
            locations.add(refs[0])
    if not locations:
        return None
    active = None
    anchor_people = set()
    for i, body in enumerate(bodies[:index+1]):
        # Speaker names, negations and locations inside dialogue cannot route the picture.
        visual = re.sub(r"<d>.*?</d>","",body,flags=re.S|re.I)
        refs = set(ids(visual))
        if plates[i]:
            continue
        anchors = refs & locations
        if NO_SCENE.search(visual) or FRESH_PLACE.search(visual) or len(anchors)>1:
            active = None
        elif anchors:
            active = next(iter(anchors)) if not NEG.search(visual) else None
            anchor_people = refs & actor_slots
        if i==index:
            people = refs & anchor_people
            if not active or not people or CROP_DETAIL.search(visual):
                return None
            return active, people, locations
    return None
