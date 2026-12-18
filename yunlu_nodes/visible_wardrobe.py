"""Recover wardrobe from unambiguous role definitions in silent ensemble shots."""
import re

ROLE=r'Person [A-Z0-9]'
LINK=re.compile(r'\b('+ROLE+r') follows <Picture ([1-9])>')
DEF=re.compile(r'^<Subject (\d+)> is ('+ROLE+r'), [^;\n]{0,170}?\bwearing ([^,;\n<>]{1,155})(?:, [^;\n]{1,100})?; (?:his|her|their) identity and appearance follow <Picture ([1-9])>\.',re.M)
CLOTH=r'(?:blouse|dress|hoodie|suit|sweater|vest|jacket|shirt|coat|polo|uniform|jeans|skirt|trousers|pants|shorts|jumpsuit|cardigan|windbreaker|gown|sweatshirt)'
CUE=re.compile(r'\b(?:'+CLOTH+r'|sleeves?|outerwear|garments?(?! prints)|jumpsuits?|clothes|clothing(?! movement)|wardrobe|outfit|costume|wears?|wearing|swaps?|changed into|switches into|dressed|undressed|attire)\b|服装|衣着|换衣|脱掉|脱下|换装|穿着',re.I)
CONFLICT=re.compile(r'\b(?:must|should|would|might|may|could|sometimes|previously|formerly|no|neither|nor|except|unless|never|not|discard|change[sd]?|changing|swap[s]?|replace[sd]?|remove[sd]?|without|avoid|ignore|different|new|other|another|optional|either|instead|if|later|then|only|takes? off|puts? on|holding|showing|carrying|speaking|walking|standing|sitting)\b|[\[\]{}\\"]',re.I)
HIDDEN=re.compile(r'\b(?:excluded from view|concealed|missing|hidden|excluded|out of shot|not in frame|unseen|absent|invisible|no people|without people|not (?:shown|seen|visible)|off[- ](?:camera|screen)|voice[- ]?over|hands? only|no face|out of (?:view|frame)|back view only|reflection|photograph|portrait|silhouette)\b|不出镜|不露|画外|无人|仅手',re.I)
GENERIC='subject_definitions:\nUse supplied references only for their declared identity and current scene roles.\nsummary:'

UNSUPPORTED = (
    'text', 'speaker_units', 'guide_enabled', 'authored_shot_windows', 'continuation',
    'raw_passthrough', 'internal_split_origin', 'first_frame_enabled', 'last_frame_enabled',
    'carry_image', 'boundary_image_inherit', 'declared_subjects', 'identity_subjects',
    'subject_roles', 'source_blocks',
)
ROLE_TOKEN = re.compile(r'\bPerson [A-Z0-9]\b')
FRAME = re.compile(r'\b(both|all) (?:are )?visible in the same frame\b', re.I)
# Do not truncate a comma-separated list of garments. Accept only an
# unambiguous personality/expression suffix after the wardrobe description.
TRAIT = re.compile(
    r'(?:with (?:a |an )?[a-z ]{1,50} (?:expression|demeanor|facial manner)|'
    r'(?:warm|calm|quiet|kind|friendly|gentle|relaxed|cheerful|confident)'
    r'(?: and (?:approachable|friendly|calm|gentle|quiet|confident|kind))?)$', re.I
)


def _outfit(head, role, slot):
    rows = [line for line in head.splitlines() if ' is '+role+',' in line]
    if len(rows) != 1 or head.count('identity and appearance follow <Picture '+slot+'>') != 1:
        return None
    row = rows[0]
    match = DEF.match(row)
    if not match or match[2] != role or match[4] != slot:
        return None
    body = row.split(';', 1)[0]
    if ROLE_TOKEN.findall(body) != [role] or CONFLICT.search(body) or body.count('wearing ') != 1 or HIDDEN.search(body):
        return None
    if CUE.search(body.split('wearing ')[0]) or CUE.search(row[match.end():]):
        return None
    outfit, comma, rest = body.split('wearing ')[1].partition(',')
    if comma and (not TRAIT.fullmatch(rest.strip()) or CUE.search(rest)):
        return None
    if outfit != match[3] or not re.fullmatch(r"[A-Za-z '-]+", outfit):
        return None
    if not re.search(r'\b'+CLOTH+r'$', outfit, re.I):
        return None
    return role+' wears '+outfit+'.'


def _conflicts(script, slots):
    if script.count('<d>') != script.count('</d>'):
        return True
    visible = re.sub(r'<d>.*?</d>', '', script, flags=re.S)
    if re.search(r'(?i)\b(?:redress|disrobe|undress|change into|switch into|strip off)\b|换装|换衣|脱下', visible):
        return True
    for sentence in re.split(r'[.;\n]', visible):
        if not CUE.search(sentence):
            continue
        if (re.match(r'^\s*(Retain|Keep|Maintain)\b', sentence, re.I)
                and not CONFLICT.search(sentence)
                and not CUE.search(re.sub(r'\bclothing\b', '', sentence, flags=re.I))):
            continue
        # A different character may have a separate explicitly bound outfit.
        separate = re.match(r'^\s*(?:The )?[A-Za-z]+ follows <Picture ([1-9])>, wearing ', sentence)
        if (not separate or separate[1] in slots or 'Person ' in sentence
                or sentence.count('<Picture') != 1):
            return True
    return False


def restore(prompt, source, meta, route):
    """Return the original prompt unchanged when any binding is uncertain."""
    if not all(isinstance(x, str) and 0 < len(x) <= 40000 for x in (source, prompt)):
        return prompt
    if not isinstance(meta, dict) or not isinstance(route, dict) or route.get('authored_insert_enabled'):
        return prompt
    if meta.get('visual_only') is not True or any(meta.get(k) for k in UNSUPPORTED):
        return prompt
    if not prompt.startswith(GENERIC) or len(re.findall(r'(?m)^\[Shot \d+\]', prompt)) != 1:
        return prompt
    shot = meta.get('shot')
    if type(shot) != int or shot < 0:
        return prompt
    parts = re.split(r'(?im)^\[Shot (\d+)\][ \t]*\r?$', source)
    if parts[1::2] != [str(x) for x in range(1, len(parts)//2+1)] or shot >= len(parts)//2:
        return prompt
    section = parts[2*shot+2]
    if any('<d>' in x or HIDDEN.search(x) or CUE.search(x) for x in (section, prompt)):
        return prompt
    head, sep, rest = source.partition('summary:')
    if not sep or not head.startswith('subject_definitions:') or '[Shot ' in head:
        return prompt
    ids = re.findall(r'^<Subject (\d+)>', head, re.M)
    if len(set(ids)) != len(ids):
        return prompt
    refs = LINK.findall(section)
    roles = {name for name, slot in refs}
    slots = {slot for name, slot in refs}
    if len(refs) not in (2, 3) or len(roles) != len(refs) or len(slots) != len(refs):
        return prompt
    frame = FRAME.search(section)
    if re.search(r'(?i)\b(?:not|never|neither|no longer)\b[^.;\n]{0,35}\bvisible\b', section):
        return prompt
    if not frame or (len(refs) == 3 and frame[1].lower() != 'all') or _conflicts(rest, slots):
        return prompt
    first, sep, detail = prompt.partition('detailed_description:')
    local = LINK.findall(first)
    if not sep or local != LINK.findall(detail) or len(local) != len(refs):
        return prompt
    if any(set(ROLE_TOKEN.findall(x)) != roles for x in (section, first, detail)):
        return prompt
    lines = []
    for (role, slot), (name, idx) in zip(refs, local):
        mapped = route.get('route_slot_'+idx)
        if name != role or type(mapped) is not int or str(mapped) != slot:
            return prompt
        if sum(route.get('route_slot_'+str(i)) == mapped for i in range(1, 10)) != 1:
            return prompt
        line = _outfit(head, role, slot)
        if not line:
            return prompt
        lines.append(line)
    return prompt.replace('\nsummary:', '\n'+'\n'.join(lines)+'\nsummary:', 1)
