"""Suppress only unused trailing reference positions on explicitly isolated outfit shots."""
import re

import unicodedata
PIC = re.compile('<Picture ([1-9])>')
DECL = re.compile('^Declared uploaded references, with their original user roles: <Picture [1-9]>(?:, <Picture [1-9]>)*\\.$', re.M)
WARD = re.compile('(?<=\\. )Wardrobe reference from <Picture ([1-9])> for [^<>\\n.]{1,200}\\.')
GROUP = re.compile('\\b(?:all (?:looks|outfits|references)|collage|split[- ]screen|side by side|montage|compare|simultaneous|additional reference|previous outfit|background model|other model|rack of|outfit lineup|ignore|disregard)\\b|同框|并排|拼贴|对比|多套同现|参考图|图\\s*\\d', re.I)
CROP = re.compile('^Additional an unbound reference is a literal face-detail crop of the same <Subject ([1-9])>\\. Compare it with the original identity images only to preserve facial features\\. It is not a shot, keyframe, scene, costume or camera target\\. Never display the reference still or face card in the video\\.\\n?', re.M)
WEARS = re.compile('\\bwears (?:the )?[a-zA-Z -]{1,110}\\b(?:dress|jacket|trousers|puffer|suit|coat|blouse|gown|skirt|pants|shirt|sweater|jeans|outfit|hoodie|vest|shorts) from <Picture ([1-9])>\\.')
SHOT = re.compile('(?im)^\\s*\\[Shot ([1-9]\\d*)\\]')
UNCERTAIN = re.compile("\\b(?:another|other|second|third|additional|extra|two|multiple|several|background|different)\\s+(?:\\w+\\s+){0,2}(?:models?|women|men|girls?|boys?|actors?|people|persons?|person|presenters?|subjects?|characters?|figures?|guests?|friends?|customers?)\\b|\\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|\\d+(?:st|nd|rd|th))\\s+(?:\\w+\\s+){0,2}(?:references?|photos?|pictures?|images?|uploads?|slots?)\\b|\\b(?:all|each|every)\\s+(?:\\w+\\s+)?(?:shots?|frames?|scenes?)\\b|\\b(?:never|not|without|avoid|cannot|doesn't|mustn't|shouldn't|don't|no longer)\\s+(?:\\w+\\s+){0,3}(?:wears?|wearing|use|using|show|showing|include|display|retain)\\b|\\b(?:inherits?|previous|prior|same|preceding)\\s+(?:\\w+\\s+)?(?:look|outfit|wardrobe|clothes)\\b|\\b(?:global|throughout|across|background|retain|keep|preserve)\\s+(?:\\w+\\s+){0,2}REF\\b|\\b(?:slot|image|reference|picture|photo)\\s*(?:no\\.?|number|#)?\\s*[1-9]\\b|第.{1,3}(?:张|幅|个)|全片|全程|另一|第二位|同上|沿用|延续|(?:不|禁止)穿|双人|多人", re.I)
ATTRIBUTION = re.compile('\\b(?:dress|jacket|trousers|puffer|suit|coat|blouse|gown|skirt|pants|shirt|sweater|jeans|outfit|hoodie|vest|shorts|wardrobe reference|are retained) from $', re.I)
_START = re.compile('^(?:From [0-9:.]+ to [0-9:.]+,\\s*)?(?:A (?:full-body |medium |wide |long ){0,3}shot with a fixed camera\\.\\s*)?', re.I)
_BOUND = re.compile('^(?:(The (?:presenter|model|woman|man)) wears |Subject (\\d+), identity per <Picture ([1-9])>, wears |A clothing close-up (?:beginning with|belonging to) [\\w -]{1,128} from <Picture [1-9]> on Subject (\\d+), identity per <Picture ([1-9])>,)', re.I)
_OTHER = re.compile('\\b(?:woman|man|lad(?:y|ies)|men|women|models?|people|persons?|actor\\w*|presenter\\w*|guests?|friends?|sisters?|brothers?|mother|father|passers?[- ]by|customer\\w*|assistant\\w*|partner|couple|crowd|boys?|girls?|child(?:ren)?|kids?|bab(?:y|ies)|toddlers?|teens?|teenagers?|infants?|daughters?|sons?|siblings?|parents?|bystanders?|strangers?|others|another|somebody|someone|they|them|their|both|together|duo|two[- ]shot|group|hanger|rack|mannequin|comparison|compare|alongside)\\b|\\b(?:keep|include|show|display|hold|retain|preserve|bring|add|carry|wear|use|see|refer|follow|match|maintain|continue|reuse|repeat|except|exclude|instead|previous|prior|previously|same as|unchanged|identical|earlier|latter|former|next|either|neither|without changing)\\b|\\b(?:no|not|never|avoid|without|don.t|mustn.t)\\s+(?:\\w+\\s+){0,2}(?:outfits?|wardrobe|costume|chang\\w*|switch\\w*|wear\\w*|dress\\w*|swap\\w*|clothing|mix\\w*)\\b|\\b(?:shot|image|picture|photo|reference|slot|frame|look|outfit|scene|ref)\\s*(?:number\\s*|#)?(?:\\d+|one|two|three|four|five|six|seven|eight|nine)\\b|\\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\\s+(?:outfit|look|shot|image|ref\\w*)\\b|[\\u3400-\\u9fff]', re.I)

def ambiguous_context(text, tag):
    """Apply the same conflict test to shared directions and audio tails."""
    text = unicodedata.normalize('NFKC', tag.sub('PHOTO', text))
    text = re.sub('(?i)(?:<Subject \\d+> is the |one )(?:presenter|woman|man|model)(?= whose | across )', 'SUBJECT', text)
    text = re.sub("(?i)\\bthe (?:presenter|woman|man|model)['’]s (?=facial features)", 'SUBJECT ', text)
    text = re.sub('(?i)\\bfollow the designated reference image\\.', '.', text)
    text = re.sub('(?i)\\bwith no mixed wearing between them\\.', '.', text)
    text = re.sub('(?i)\\bexclude its entire outfit\\. use only the clothing references assigned to this shot\\.', '.', text)
    text = re.sub('(?i)\\bretain only user-specified physical (?:signs|package labels|garment prints|or store text)(?:, (?:signs|package labels|garment prints|or store text)){0,3} in their original physical locations\\.', '.', text)
    return bool(_OTHER.search(text) or re.search('\\b(?:outfit|look|garment|coat|dress|blouse|shirt|reference|photo|image)s?\\b[^.\\n]{0,65}\\b(?:visible|appears?|in view|on screen|in frame|on the table|in back|in front)\\b|\\b(?:wears|hanging|wearing|background character|someone else|no change)\\b', text, re.I))

def single_owner(source, cuts, subject, unused, tag, active):
    """Require a fresh positive wardrobe assignment for one consistent wearer in every shot."""
    names = set()
    for match in WEARS.finditer(source):
        if int(match[1]) in unused:
            label = match[0].split(' from <Picture')[0].split()[-1]
            names.add(re.escape(label))
    if not names:
        return False
    unassigned = re.compile('\\b(?:' + '|'.join(sorted(names)) + ')s?\\b', re.I)

    def conflict(text):
        residual = WEARS.sub('', unicodedata.normalize('NFKC', text))
        residual = re.sub('(?i)\\bsupplies identity only, not its [^\\.\\n<>]{1,90}\\.', '.', residual)
        residual = re.sub('(?i)\\bhanging belt\\b', 'belt', residual)
        return ambiguous_context(residual, tag) or unassigned.search(residual)
    header = source[:cuts[0].start()]
    if conflict(header) or set(map(int, tag.findall(header))) & unused:
        return False
    if re.search('\\b(?:all|both|every|each)\\s+(?:garments?|looks?|outfits?)\\b.{0,36}\\b(?:visible|shown|together|simultaneous)\\w*', header, re.I):
        return False
    owner = None
    for (i, mark) in enumerate(cuts):
        raw = source[mark.end():cuts[i + 1].start() if i + 1 < len(cuts) else len(source)].strip()
        (body, _, tail) = raw.partition('overall_soundscape:')
        if conflict(tail) or set(map(int, tag.findall(tail))) & unused:
            return False
        body = _START.sub('', body)
        m = _BOUND.match(body)
        if not m:
            return False
        actor = m[1].casefold() if m[1] else (m[2] or m[4], m[3] or m[5])
        if not m[1] and actor[0] != subject:
            return False
        if owner is not None and actor != owner:
            return False
        owner = actor
        rest = unicodedata.normalize('NFKC', tag.sub('PHOTO', body[m.end():]))
        rest = re.sub('\\bwith no mixed wearing(?: between them)?\\.', '.', rest, flags=re.I)
        rest = re.sub('\\bfollow(?=,| the (?:corresponding references|reference)\\.)', '', rest, flags=re.I)
        local_rest = rest
        if i == active:
            for match in re.finditer('(?i)\\b(?:the |a )?([a-z -]{1,90}) from <Picture ([1-9])>', body):
                if int(match[2]) in unused:
                    continue
                label = match[1].strip().split(' the ')[-1]
                if unassigned.search(label) and len(label.split()) >= 3:
                    local_rest = re.sub('\\b' + re.escape(label) + '\\b', 'BOUND', local_rest, flags=re.I)
        if i == active and conflict(local_rest) or _OTHER.search(rest) or re.search('\\bwears\\b', rest, re.I):
            return False
    return True

def independently_bound(source, current, required, unused, subject):
    if UNCERTAIN.search(PIC.sub('REF', source)):
        return False
    if re.search('(?i)<(?:picture|image|video|audio)', PIC.sub('', source)):
        return False
    if set(re.findall('(?i)\\bSubject\\s+(\\d+)', source)) - {subject}:
        return False
    explicit = set(map(int, WEARS.findall(current) + WARD.findall(current)))
    if not required or not required <= explicit:
        return False
    for match in PIC.finditer(source):
        if int(match[1]) not in unused:
            continue
        left = source[max(0, match.start() - 80):match.start()]
        right = source[match.end():match.end() + 160]
        if not ATTRIBUTION.search(left):
            return False
        if not re.match('(?:[.,]| for | on Subject | and stands |, passing )', right):
            return False
        next_id = re.match(' on Subject (\\d+), identity per <Picture ([1-9])>,', right)
        if next_id and next_id[1] == subject and (int(next_id[2]) not in unused):
            right = right[next_id.end():].split('<Picture ', 1)[0]
        if re.search('\\b(?:background|environment|scenery|identity|globally|always|every|throughout)\\b', re.split('[.\\n]', right, 1)[0], re.I):
            return False
    return True


def isolate(meta, route, source):
    if not isinstance(source, str) or not 0 < len(source) <= 64000:
        return route
    if not isinstance(meta, dict) or not isinstance(route, dict):
        return route
    if meta.get('visual_only') is not True or meta.get('native_audio') is not True:
        return route
    if any((k not in meta for k in ('continuation', 'guide_enabled', 'first_frame_enabled', 'text', 'speaker_units', 'source_blocks', 'carry_image', 'boundary_image_inherit'))):
        return route
    if any((meta.get(k) for k in ('continuation', 'guide_enabled', 'first_frame_enabled', 'last_frame_enabled', 'text', 'speaker_units', 'source_blocks', 'carry_image', 'boundary_image_inherit', 'reference_video', 'locked_first_frame', 'authored_insert', 'protected_frames', 'protected_ranges', 'source_video', 'authored_shot_windows', 'raw_passthrough'))):
        return route
    ids = meta.get('identity_subjects')
    if not isinstance(ids, list) or len(ids) != 1 or meta.get('declared_subjects') != ids:
        return route
    if any((route.get(k) is not False for k in ('authored_insert_enabled', 'authored_insert_needs_labels'))):
        return route
    if any((type(route.get(k)) is not int or route[k] != 0 for k in ('authored_insert_slot', 'scene_condition_slot', 'route_audio_slot_1', 'route_audio_slot_2', 'route_audio_slot_3'))):
        return route
    if any((route.get(f'{key}_{i}') is not False for i in range(1, 10) for key in ('crop', 'compose_scene'))):
        return route
    p = route.get('prompt')
    src = meta.get('prompt')
    if not all((isinstance(v, str) and 0 < len(v) < 40000 for v in (src, p))):
        return route
    if not re.search('\\boutfit sets remain separate, with no mixed wearing\\b', p, re.I) or 'supplies identity only' not in p:
        return route
    (src, n) = DECL.subn('', src)
    if CROP.findall(p) != ids or 'unbound reference' in src:
        return route
    p = CROP.sub('', p)
    monitor = p.replace('do not display a reference still, face card, collage, or additional scene.', '')
    context = src.replace('Compare all references assigned to each identity together.', '')
    if n != 1 or GROUP.search(monitor) or GROUP.search(context) or ('unbound reference' in p):
        return route
    if re.search('(?i)<(?:picture|image|video|audio)|\\b(?:picture|image|photo|ref)\\s*#?\\d', PIC.sub('', p + src)):
        return route
    used = set(map(int, PIC.findall(p)))
    garments = set(map(int, WARD.findall(p)))
    if not garments or not used or used != set(range(1, max(used) + 1)):
        return route
    if not garments <= set(map(int, PIC.findall(p.split('Wardrobe reference from')[0]))):
        return route
    slots = meta.get('original_slots')
    bindings = meta.get('bindings')
    if not isinstance(slots, list) or not isinstance(bindings, list) or (not len(used) < len(slots) == len(bindings) <= 9):
        return route
    if any((type(k) != int or not 1 <= k <= 9 for k in slots)) or len(set(slots)) != len(slots):
        return route
    positions = slots + [0] * (9 - len(slots))
    if meta.get('slot_indices') != positions or any((type(k) is not int for k in meta['slot_indices'])):
        return route
    # Use original upload numbers for the script and local numbers for compiled prompts.
    cuts = list(SHOT.finditer(source))
    idx = meta.get('shot')
    if type(idx) is not int or not 0 <= idx < len(cuts) or len(cuts) < 2:
        return route
    if any((m[1] != str(j) for (j, m) in enumerate(cuts, 1))):
        return route
    current = source[cuts[idx].end():cuts[idx + 1].start() if idx + 1 < len(cuts) else len(source)]
    originals = {slots[i - 1] for i in used}
    if not set(map(int, PIC.findall(current))) <= originals:
        return route
    if GROUP.search(current) or re.search('(?i)<(?:picture|image|video|audio)|\\b(?:picture|image|photo|ref)\\s*#?\\d', PIC.sub('', current)):
        return route
    if not independently_bound(source, current, {slots[i - 1] for i in garments}, set(slots[len(used):]), ids[0]):
        return route
    if not single_owner(source, cuts, ids[0], set(slots[len(used):]), PIC, idx):
        return route
    outfits = set(map(int, WEARS.findall(source)))
    if not {slots[i - 1] for i in garments} <= outfits or not set(slots[len(used):]) <= outfits:
        return route
    for (i, pos) in enumerate(positions, 1):
        if type(route.get(f'route_slot_{i}')) is not int or type(meta.get(f'slot_{i}')) is not int:
            return route
        if route.get(f'route_slot_{i}') != pos or meta.get(f'slot_{i}') != pos:
            return route
    if set(map(int, PIC.findall(src))) - used:
        return route
    # Never compact or renumber retained inputs.
    copy = dict(route, prompt=p)
    for (i, b) in enumerate(bindings, 1):
        if not isinstance(b, dict) or type(b.get('local_picture')) is not int or type(b.get('original_slot')) is not int or (b.get('local_picture') != i) or (b.get('original_slot') != slots[i - 1]):
            return route
        if i in used:
            continue
        if b.get('role') != 'declared_reference' or b.get('roles') != ['declared_reference'] or b.get('subject_ids') != [] or (b.get('subject_roles') != []):
            return route
        copy[f'route_slot_{i}'] = 0
    return copy
