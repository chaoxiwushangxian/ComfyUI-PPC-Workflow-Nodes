"""Opt-in framing rules. Preserve the original path for ambiguous shot contracts."""
import re, json

def _valid(script, seg, rendered):
    if not isinstance(rendered, str) or type(seg.get('visual_only')) != bool or seg.get('guide_enabled') is not False:
        return False
    if seg.get('identity_subjects') != ['1'] or seg.get('declared_subjects') != ['1'] or seg.get('subject_roles') != {'1': 'person'}:
        return False
    if not isinstance(seg.get('text', ''), str) or not isinstance(seg.get('prompt', ''), str):
        return False
    for text in (script, rendered):
        remainder = re.sub('<d>[^<>]+</d>', '', text)
        if re.search('(?i)</?d\\b', remainder):
            return False
    return True

def _display_instructions(rendered):
    """Carry through existing display controls without importing other shots."""
    pre = rendered.split('[Shot 1]')[0].split('overall_soundscape:')[0]
    lines = []
    for raw in pre.splitlines():
        line = raw.strip()
        if line.startswith(('MULTI-WINDOW SYSTEM', 'Mouth logic:', 'Generate synchronized')):
            continue
        if re.search(r'(?i)\b(?:subtitles?|captions?|watermark|package label text)\b|字幕|水印', line):
            if not any(x in line for x in ('<', '>', '{{', '}}')) and line not in lines:
                lines.append(line)
    return ''.join(line + '\n' for line in lines)


def _role(raw):
    vis = re.sub('(?is)<d\\b[^>]*>.*?</d>', '', raw).split('overall_soundscape:')[0]

    def has(p):
        return bool(re.search(p, vis, re.I))
    off = has('voice[- ]?over|off[- ]?screen (?:voice|narration)|画外音|旁白')
    absent = r'\bno (?:people|persons?) (?:or hands?|and no hands)\b|\bno hands or people\b'
    if re.search(absent, vis, re.I):
        vis = re.sub(absent, 'no person appears', vis, flags=re.I)
    hands = has('只露手|手部|双手|手指|袖口|\\bhands?\\b|\\bcuffs?\\b')
    noface = has('face (?:is |stays |remains )?(?:not in|out of|outside) (?:the )?frame|只露手|不露脸|不露出面部|仅拍双手|hands? only')
    empty = has('no (?:person|people|one) (?:appears|in frame|is on camera)|无人出镜|画面中没有人|产品单独出镜')
    face = has('face (?:visible|close-up|is visible)|visible face|face, hands|chest[- ]up|eye and the product|看向镜头|面部特写|人物正对镜头')
    explicit = has('flashback|flash frame|montage|show (?:the )?(?:reference|portrait|certificate)|freeze[- ]frame|原图展示|展示证书|闪回|蒙太奇|定格展示')
    if off and face or explicit or ((empty or noface) and face):
        role = 'review'
    elif noface and hands:
        role = 'hands'
    elif empty and (not hands):
        role = 'product_or_scene'
    elif face:
        role = 'presenter'
    else:
        role = 'review'
    return role

def _hands_header(text):
    """Limit inherited appearance notes before the local shot. Keep actions verbatim."""
    header, marker, detail = text.partition('detailed_description:')
    if not marker or not re.search(r'(?im)^\s*\[Shot 1\]', detail):
        return text
    start = header.find('summary:')
    if start < 0:
        return text
    def scoped(match):
        line = match[0]
        if any(token in line for token in ('<', '>', '{{', '}}', '"', '“', '”')):
            return line
        if not re.search(r'(?i)\b(?:hair|bangs|hairstyle|makeup|earrings|eyebrows)\b|发型|刘海|眉毛|耳环', line):
            return line
        if not re.search(r'(?i)\b(?:appearance|remain consistent|identity|locked|unchanged)\b|保持一致|造型不变', line):
            return line
        if re.search(r'(?i)\b(?:product|label|camera|moves?|turns?|push|pull|lighting|hand|hands|scene|setting|logo|text|sound|music)\b|商品|包装|镜头|场景|声音|动作|字幕|手部', line):
            return line
        garments = [part.strip() for part in re.split(r'[,，;；]', line)
                    if re.search(r'(?i)\b(?:sleeves?|cuffs?|shirt|jacket|top|coat|sweater)\b|袖口|上衣|外套', part)
                    and not re.search(r'(?i)\b(?:hair|earrings|face|makeup)\b|头发|脸', part)]
        if not garments:
            return line
        return 'Keep continuity at the wrists and cuffs only (' + ', '.join(garments) + ').'
    prefix = re.sub(r'(?m)(?:^|(?<=[.。]))[^.\n。]+[.。]', scoped, header[start:])
    return header[:start] + prefix + marker + detail


def _shot_setting(body, header, seg):
    """Locate a positive setting in visual directions only. Never import a line of speech."""
    visible = re.sub(r'(?is)<d>.*?</d>', '', body)
    if any(seg.get(k) for k in ('last_frame_enabled', 'transition', 'boundary_image_inherit',
                                'reference_video', 'source_video', 'authored_insert_windows')):
        return None
    if re.search(r'(?i)(?:(?:same|retain|original|reference) (?:background|backdrop)|use (?:the )?(?:source|reference) (?:photo|image)|on[- ]screen (?:photo|portrait)|<Video\b|<Motion\b)|keep the background|original backdrop|'
                 r'first.frame|last.frame|dissolve|cutaway|split.screen|one continuous take|'
                 r'保留背景|沿用背景|原图背景|参考图背景|首帧|尾帧|叠化|分屏|一镜到底|切换到|转场|闪切|切到|切回|切入',
                 visible + '\n' + re.sub(r'(?is)<d>.*?</d>', '', header)):
        return None
    # Match a camera location, never a destination, quoted label or ambient sound.
    loc = (r'(?i)\b(?:in|inside|at|against|on)\s+(?:(?:a|an|the|same|warm|bright|small|'
           r'cozy|sunlit|modern|home|factory|quiet|white|wooden|indoor|outdoor)\s+){0,6}'
           r'(?:kitchen|workshop|factory floor|bedroom|living room|office|shop|store|showroom|'
           r'bedside(?:/vanity)?|vanity|balcony|street|garden|studio|warehouse|countertop)\b'
           r'|(?:镜头位于|场景(?:为|在|是)|背景(?:为|是)|位于|身处|站在|坐在|在)(?:同一间|同一|温暖的|明亮的|家中|工厂|室内的)?'
           r'(?:厨房|客厅|卧室|车间|厂房|门店|展厅|仓库|办公室|床边|梳妆台前|街道|阳台|庭院)')
    visible = re.sub(r'(?i)<Subject 1>', '', visible)
    found = []
    for part in re.split(r'[.。!?！？;\n；]',visible):
        if re.search(r'(?i)[“”"‘’「」]|<[^>]+>|not\b|without\b|\bno\b|never\b|instead|'
                     r'\b(?:label|sign|poster|photo|screen|music|sound|tone|speaks|says|voice|'
                     r'walks? into|moves? to|then|later|next)\b|不|别|避免|牌子|包装|字样|屏幕|声音|接着|之后',part):
            continue
        found.extend(m.group() for m in re.finditer(loc,part))
    if len(set(found)) > 1:
        return None
    return found[0] if found else ''


def _shot_contract(rendered, script, seg, scene_slot):
    if not isinstance(script, str) or type(seg) != dict or any((seg.get(k) for k in ('visual_only', 'raw_passthrough', 'continuation', 'authored_shot_windows', 'first_frame_enabled', 'internal_split_origin'))):
        return rendered
    if seg.get('identity_subjects') != ['1'] or seg.get('declared_subjects') != ['1'] or seg.get('subject_roles') != {'1': 'person'}:
        return rendered
    units = seg.get('speaker_units')
    if not isinstance(units, list) or len(units) != 1 or (not isinstance(units[0], dict)) or (units[0].get('subject') != '1') or (seg.get('guide_enabled') is not False):
        return rendered
    if re.search('(?i)<Subject\\s+(?!1>)|\\b(?:montage|flashback|flash frame|freeze[- ]frame|crossfade|locked first frame|same background as|match the reference background|use the original background|show the reference photo|reference (?:photo|image) (?:background|setting))\\b|沿用人物背景|首帧锁定|蒙太奇|闪回|定格展示|展示证书', re.sub('(?s)<d>.*?</d>', '', script)):
        return rendered
    if not _valid(script, seg, rendered):
        return rendered
    sections = re.split('(?im)^\\s*\\[Shot\\s+(\\d+)\\]\\s*', script)
    i = seg.get('shot')
    if type(i) != int or i < 0 or 2 * i + 2 >= len(sections) or (sections[1::2] != list(map(str, range(1, len(sections) // 2 + 1)))):
        return rendered
    body = sections[2 * i + 2].split('overall_soundscape:')[0]
    tags = lambda s: re.findall('(?s)<d>.*?</d>', s)
    if not body.strip() or len(tags(body)) != 1 or tags(body) != tags(rendered) or (not body.strip().splitlines()[0][:48] in rendered):
        return rendered
    role = _role(body)
    if role not in ('hands', 'presenter') or re.search('(?i)flashback|montage|freeze[- ]frame|same background as|reference (?:photo|image) (?:background|setting)|沿用人物背景|首帧锁定|蒙太奇|闪回', sections[0]):
        return rendered
    brief = re.search('(?im)^summary:\\s*([^\\r\\n<>]{10,340}?[。.!！])(?:\\s|$)', sections[0])
    location = brief.group(1) if brief and re.search('(?i)setting|interior|outdoor|indoor|room|workshop|kitchen|scene|卧室|场景|室内|室外|车间', brief.group(1)) else ''
    env = 'No environment reference is supplied: keep the environment consistent with the character reference; do not invent a different room or add furniture, walls or windows that are not shown.'
    local = _shot_setting(body, sections[0], seg) if scene_slot is None else ''
    if scene_slot is None and (not (location or local) or env not in rendered):
        return rendered
    new = rendered.replace(env, 'The local shot location takes precedence. Use this setting where the shot leaves it unspecified: ' + location if location else env)
    if scene_slot is None and (local or location):
        setting = local or location
        if local:
            new = rendered.replace(env, 'From the first frame, the camera is already at the specified location: ' + local + '.')
        if (local is not None and new.count('\nsummary:') == 1 and not seg.get('last_frame_enabled')
                and not seg.get('transition') and not seg.get('boundary_image_inherit')
                and not re.search(r'(?i)reference background|original backdrop|dissolve|keep the background|沿用背景|原图背景|转场|首帧|尾帧|一镜到底', body + sections[0])
                and not re.search(r'(?i)subject|presenter|speaks?|voice|camera moves|changes? to|then|人像|人物|说话|转场|["“”{}<>]', setting)):
            early = ('Start directly in the described shot. Setting: ' + setting.rstrip('.。') +
                     '. Use the character asset for ' + ('the hands and sleeves' if role == 'hands' else 'identity and clothing') +
                     ' only, never as the opening composition or backdrop.')
            new = new.replace('\nsummary:', '\nsummary:\n' + early, 1)
    # The asset specifies appearance. Explicit local blocking overrides the default grip.
    direction = re.sub(r'(?is)<d>.*?</d>', '', body).split('overall_soundscape:')[0]
    placement = r'(?i)\b(?:rests? (?:one |a |the |her |his )?hand (?:beside|next to)|(?:stays?|remains?|lies?|lying|sits?|rests?) (?:flat|stationary|on|still)|flat on|puts? down|sets? down|picks? up|both hands|two hands|hands? (?:beside|next to)|on the (?:table|counter|shelf|desk))\b|平放|放下|放在桌|静置|保持不动|拿起|双手托|双手握|手放在.{0,14}旁'
    if not seg.get('last_frame_enabled') and re.search(placement, direction):
        old = '{{product_ref}} is the product held and shown by <Subject 1>. Its shape, color, buttons, materials and printed details come only from {{product_ref}} and stay unchanged; it is the only handheld object, held naturally in one hand.'
        neutral = '{{product_ref}} is the specified product. Its shape, color, buttons, materials and printed details come only from {{product_ref}} and stay unchanged. Follow the shot directions for its starting position, handling and movement from the first frame.'
        prefix, sep, rest = new.partition('\nsummary:')
        if sep and prefix.splitlines()[2:3] == [old] and prefix.splitlines().count(old) == 1:
            new = prefix.replace(old, neutral, 1) + sep + rest
    if not re.search('(?im)^MULTI-WINDOW SYSTEM CONSTRAINTS ', rendered):
        return rendered
    lines = new.splitlines(keepends=True)
    for j, line in enumerate(lines):
        if line.startswith('MULTI-WINDOW SYSTEM CONSTRAINTS'):
            frame = 'From the opening frame through the end, use the authored framing, action and environment. Character references define identity only. Keep the view inside the described scene.'
            lines[j] = line.rstrip() + ' ' + frame + '\n'
        if re.search('(?i)\\bthe sequence moves from\\b', line) and '<' not in line and ('>' not in line) and (j > 0) and (j < next((n for n, t in enumerate(lines) if t.startswith('retention_analysis:')), 0)):
            lines[j] = re.sub('(?i)The sequence moves from [^.]+\\.', '', line)
    new = ''.join(lines)
    if role == 'hands':
        if 'Mouth logic:' not in new or 'The lips are closed on the first frame;' not in new:
            return rendered
        new = re.sub('(?m)^Mouth logic: [^\\n]*$', 'Deliver the exact assigned dialogue off camera. Keep only the specified hands, sleeves, product and surroundings in frame.', new)
        new = re.sub('The lips are closed on the first frame;.*?until the window ends\\.', 'The speaker remains outside the framing except for the specified hands and sleeves.', new)
        new = re.sub('The person is exactly the supplied character reference in every window:.*?never replaced\\.', 'Use the character reference for hand appearance and sleeve continuity only.', new)
        new = re.sub('(?m)^\\{\\{person_ref\\}\\} is <Subject 1>,[^\\n]*$', '{{person_ref}} identifies the off-camera speaker <Subject 1> and the hands and sleeves only.', new)
        new = new.replace('Generate synchronized native voice and mouth motion', 'Generate the exact assigned off-camera voice')
        new = _hands_header(new)
        new = new.replace('Preserve the same person, facial proportions, age, hair, clothing and accessories.', 'Preserve hand and sleeve appearance.')
    if role == 'hands' and re.search('(?i)clearly visible mouth|the lips are closed|synchronized native voice and mouth|mouth logic:', new):
        return rendered
    markers = lambda s: re.findall('<(?:Picture|Video|Audio|Subject) \\d+>|\\{\\{(?:person|product)_ref\\}\\}', s)
    if set(markers(new)) != set(markers(rendered)):
        return rendered
    return new if tags(new) == tags(rendered) else rendered

def _silent_insert(block, rendered, script, scene_slot):
    """Match the planner's silent-hold rewrite and a single bound scene only."""
    if type(scene_slot) != int or not 1 <= scene_slot <= 9:
        return False
    scene = re.findall(r'<Scene ([1-4])>', block)
    if len(scene) != 1 or set(re.findall(r'<Scene ([1-4])>', script)) != set(scene):
        return False
    if not re.fullmatch(
        r'Hold for [1-4](?:\.\d+)? seconds?\.\s*(?:(?:extreme |macro )?close[- ]up|macro shot) of [^.!?<>]+<Scene [1-4]>\.\s*'
        r'No (?:(?:people|persons?) (?:or hands?|and no hands)|hands or people)\.\s*'
        r'No (?:dialogue|speech|talking|spoken words|voiceover or dialogue|dialogue or voiceover)\.\s*'
        r'(?:Only quiet room tone|Quiet room tone only)\.', block, re.I):
        return False
    local = rendered.partition('[Shot 1]')[2].partition('overall_soundscape:')[0]
    normal = lambda t: ' '.join(t.lower().split())
    return normal(local).removeprefix('silent ').startswith(normal(block))


def _native_narrator(script, header, seg, rendered, units):
    if (units[0].get('voice') is not None or seg.get('last_frame_enabled')
            or re.search(r'(?i)<(?:Audio|Sound)\b|original audio|audio passthrough|原声直通|参考音频', script + '\n' + rendered)):
        return ''
    # Preserve the speaker's own timbre sentence without importing portrait cues.
    head = header.partition('summary:')[0]
    defs = re.findall(r'(?im)^<Subject 1>[ \t]*(?:\(S1\))?[ \t]*[:,：][ \t]*([^\r\n<>]{1,500})$', head)
    if len(defs) != 1 or defs[0] not in rendered:
        return ''
    tones = [part.strip() for part in re.split(r'[.。！？!?\n]', defs[0])
             if re.search(r'(?i)\b(?:voice|timbre|pitch)\b|声线|音色|嗓音', part)]
    if len(tones) != 1 or len(tones[0]) > 120 or re.search(
            r'(?i)\b(?:wears?|suit|hair|face|mouth|eyes?|camera|shirt|visible|holding|jacket|dress|looks?|standing|clothing|scene)\b|穿|发型|眼|镜头|衣|脸|出镜|画面|[{}]', tones[0]):
        return ''
    return ('<Subject 1> (S1) is heard only as the off-camera narrator. '
                + tones[0] + '. Keep the same voice. Speak the assigned words once, exactly as written.\n')


def _product_scene(rendered, script, seg, scene_slot, *, native_voice=False):
    if not isinstance(script, str) or not isinstance(seg, dict) or any((seg.get(q) for q in ('continuation', 'guide_enabled', 'raw_passthrough', 'authored_shot_windows', 'first_frame_enabled', 'internal_split_origin'))):
        return rendered
    if any((re.search(p, script, re.I) for p in ['<(?:Video|Motion|Picture)\\b', '<Subject\\s+(?!1>)', 'flashback|montage|locked first frame|freeze[- ]frame|one continuous shot|same background as|一镜到底|闪回|展示证书|定格|首帧锁定'])):
        return rendered
    if not _valid(script, seg, rendered):
        return rendered
    sections = re.split('(?im)^\\s*\\[Shot\\s+(\\d+)\\]\\s*', script)
    i = seg.get('shot')
    if type(i) != int or i < 0 or 2 * i + 2 >= len(sections) or (sections[1::2] != list(map(str, range(1, len(sections) // 2 + 1)))):
        return rendered
    block = sections[2 * i + 2].split('overall_soundscape:')[0].split('non_diegetic_music:')[0].strip()
    insert = seg.get('visual_only') is True and _silent_insert(block, rendered, script, scene_slot)
    if not block or (not insert and block.splitlines()[0][:48] not in rendered) or _role(block) != 'product_or_scene':
        return rendered
    if not insert and not re.search('(?i)\\bproduct\\b|商品|产品', re.sub('(?s)<d>.*?</d>', '', block)):
        return rendered
    if re.search('(?i)\\b(?:model|host|presenter|lifting|touching|holding|fingers?|reflect(?:ed|ion))\\b|主持人|倒影|拿起|指尖|人物入镜', re.sub('(?s)<d>.*?</d>', '', block)):
        return rendered
    tags = lambda t: re.findall('(?s)<d>.*?</d>', t)
    silent = seg.get('visual_only') is True
    if tags(block) != tags(rendered):
        return rendered
    if silent:
        silence_check = re.sub(r'(?i)\bno (voiceover or dialogue|dialogue or voiceover|talking)\b', 'no speech', block) if insert else block
        if seg.get('speaker_units') or seg.get('text') or seg.get('source_blocks') or tags(block) or (not re.search('(?i)no (?:speech|dialogue|spoken words)|无口播|无对白', silence_check)) or re.search('(?i)off[- ]?screen|voice[- ]?over|旁白|画外音|<Audio', silence_check):
            return rendered
    else:
        units = seg.get('speaker_units')
        if not re.search('(?i)off[- ]?screen|voice[- ]?over|旁白|画外音', re.sub('(?s)<d>.*?</d>', '', block)) or len(tags(block)) != 1 or (not isinstance(units, list)) or (len(units) != 1) or (not isinstance(units[0], dict)) or (units[0].get('subject') != '1') or (not seg.get('text')) or (seg['text'] not in tags(block)[0]):
            return rendered
    if '{{product_ref}}' not in rendered or '{{person_ref}}' not in rendered or 'MULTI-WINDOW SYSTEM CONSTRAINTS' not in rendered:
        return rendered
    subject = 'subject_definitions:\n{{product_ref}} is the only product. Preserve the exact shape, colour, packaging and label throughout.\n'
    if not silent:
        tags_audio = re.findall('<Audio \\d+>', rendered)
        if set(tags_audio) == {'<Audio 1>'}:
            subject += '<Subject 1> (S1) is heard only as the off-camera narrator. Voice identity from <Audio 1> only. Speak the assigned words once, exactly as written.\n'
        elif native_voice is True and not tags_audio:
            narration = _native_narrator(script, sections[0], seg, rendered, units)
            if not narration:
                return rendered
            subject += narration
        else:
            return rendered
    if scene_slot is not None:
        subject += '<Picture %d> supplies only the setting and lighting. Exclude people in the reference.\n' % scene_slot
    if set(re.findall('<Picture \\d+>', subject)) != set(re.findall('<Picture \\d+>', rendered)):
        return rendered
    sound = rendered.partition('\noverall_soundscape:')[2]
    if not sound:
        return rendered
    sound = re.sub('(?m)^Generate synchronized native voice and mouth motion[^\\n]*\\n?', '', sound)
    if silent:
        sound = sound.replace('Keep the subject silent, with no speech-related lip movement, narration, words or background conversation.', 'No human voice or background conversation.')
    if silent and re.search('(?i)<Audio|narration|voice[- ]?over|画外音|旁白', sound):
        return rendered
    if insert:
        block = re.sub(r'<Scene [1-4]>', 'the supplied environment', block)
    note = 'Only the requested ambience and music. No speech.' if silent else 'Preserve the off-camera dialogue timing and timbre.'
    new = subject + _display_instructions(rendered) + 'summary:\nShow the specified product directly in the authored setting from the opening frame. No portrait, person, hand or cutaway.\nretention_analysis:\n' + note + '\ndetailed_description:\n[Shot 1]\n' + block + '\noverall_soundscape:' + sound
    if tags(new) != tags(rendered) or '{{person_ref}}' in new:
        return rendered
    return new

def _isolated_photo(values, script, seg, scene_slot):
    if not isinstance(script, str) or not isinstance(seg, dict) or scene_slot is not None or (not values.get('use_character')):
        return values
    if any((seg.get(k) for k in ('continuation', 'raw_passthrough', 'guide_enabled', 'first_frame_enabled', 'authored_shot_windows', 'internal_split_origin'))):
        return values
    if any((values.get('video_' + str(i)) for i in range(1, 4))) or re.search('(?i)<Subject\\s+(?!1>)|<Video|<Motion|montage|freeze[- ]frame|flashback|locked first frame|continuous single take|闪回|一镜到底|定格展示|保留人物背景|展示证书', script):
        return values
    if not _valid(script, seg, values.get('generation_prompt')):
        return values
    blocks = re.split('(?im)^\\s*\\[Shot\\s+(\\d+)\\]\\s*', script)
    idx = seg.get('shot')
    if type(idx) != int or idx < 0 or 2 * idx + 2 >= len(blocks) or (blocks[1::2] != list(map(str, range(1, len(blocks) // 2 + 1)))):
        return values
    body = re.split('(?im)^\\s*(?:overall_soundscape|non_diegetic_music):', blocks[idx * 2 + 2])[0].strip()
    if not body or _role(body) != 'product_or_scene':
        return values
    vision = re.sub('(?is)<d>.*?</d>', '', body)
    if re.search('(?i)\\b(?:host|presenter|model|hand|hands|fingers?|(?:a|the) person appears|show the certificate|holding|reflection|portrait|touching)\\b|倒影|露脸|伸手|指尖|人物入镜', vision):
        return values
    slots = set(re.findall('<Picture ([1-9])>', vision))
    if len(slots) != 1 or not re.search('(?i)product|商品|产品', vision):
        return values
    slot = next(iter(slots))
    slots = seg.get('original_slots')
    if type(slots) != list or any((type(x) != int or not 1 <= x <= 9 for x in slots)) or int(slot) not in slots:
        return values
    head = blocks[0].split('summary:')[0]
    defs = re.findall('(?im)^[ \\t]*<Picture ' + slot + '>:[^\\n]+', head)
    if len(defs) != 1 or not re.search('(?i)\\bproduct\\b|商品|产品', defs[0]) or defs[0].count('<') != 1:
        return values
    tag = '<Picture ' + slot + '>'
    rendered = values['generation_prompt']
    if defs[0].strip() not in rendered:
        return values
    mentioned = set(re.findall(r'<Picture (\d+)>', rendered))
    if mentioned != {slot}:
        # A native narration plan can carry other shots' declarations in its header.
        # Accept only an explicitly self-contained product environment and exact local binding.
        if (seg.get('visual_only') is not False or scene_slot is not None
                or any(values.get('audio_' + str(i)) for i in range(1, 4))
                or re.search(r'(?i)<Audio|<Scene|<Video|<Motion', script + rendered)
                or not re.search(r'(?i)\bonly\b[^.\n<>]{0,140}' + re.escape(tag)
                                 + r'[^.\n<>]{0,100}\b(?:display environment|background|setting)\b'
                                 + r'|仅用' + re.escape(tag) + r'(?:作为|的)(?:展示环境|背景|场景)', vision)):
            return values
        local = rendered.partition('[Shot 1]')[2]
        if (not local or local.count('[Shot ') or set(re.findall(r'<Picture (\d+)>',local)) != {slot}
                or set(map(str, slots)) != mentioned or len(slots) != len(mentioned)
                or any(len(re.findall(r'(?im)^[ \t]*<Picture ' + n + r'>:', head)) != 1 for n in mentioned)):
            return values
    if body.splitlines()[0].strip() not in rendered:
        return values
    audio_tags = set(re.findall('<Audio \\d+>', rendered))
    tags = lambda t: re.findall('(?s)<d>.*?</d>', t)
    if tags(body) != tags(rendered) or tags(body) != tags(seg.get('prompt', '')):
        return values
    try:
        b = json.loads(values.get('input_bindings_json'))
    except (TypeError, ValueError):
        return values
    if type(b) != dict or not all((type(v) == dict for v in b.values())):
        return values
    key = 'image_' + slot
    if key not in b or not values.get(key) or b[key].get('filename') != values.get(key):
        return values
    silent = seg.get('visual_only') is True
    if silent:
        if tags(body) or seg.get('speaker_units') or seg.get('source_blocks') or seg.get('text') or audio_tags or (not re.search('(?i)no (?:speech|dialogue)|无口播|无对白', body)):
            return values
        identity = ''
    else:
        units = seg.get('speaker_units')
        if not re.search('(?i)off[- ]?screen|voice[- ]?over|旁白|画外音', vision) or len(tags(body)) != 1 or (not seg.get('text')) or (seg['text'] not in tags(body)[0]):
            return values
        if not isinstance(units, list) or len(units) != 1 or (not isinstance(units[0], dict)) or (units[0].get('subject') != '1'):
            return values
        if audio_tags == {'<Audio 1>'} and 'audio_1' in b:
            identity = '<Subject 1> (S1) is an off-camera narrator. Use <Audio 1> for vocal identity only. Speak the exact line once, without adding any words.\n'
        elif (not audio_tags and not any(k.startswith('audio_') for k in b)
              and not any(values.get('audio_' + str(i)) for i in range(1, 4))
              and not any(seg.get(k) for k in ('boundary_image_inherit', 'transition',
                                               'reference_video', 'source_video', 'authored_insert_windows'))):
            identity = _native_narrator(script, blocks[0], seg, rendered, units)
            if not identity:
                return values
        else:
            return values
    if re.search('(?s)<d>.*?<Picture ', body):
        return values
    sound = rendered.partition('\noverall_soundscape:')[2]
    if not sound:
        return values
    sound = re.sub('(?m)^Generate synchronized native voice and mouth motion[^\\n]*\\n?', '', sound)
    sound = sound.replace('Keep the subject silent, with no speech-related lip movement, narration, words or background conversation.', 'No human voice or background conversation.')
    clean = defs[0].strip().replace(tag, '<Picture 1>')
    new = 'subject_definitions:\n' + identity + clean + '\n' + _display_instructions(rendered) + 'summary:\nThe product fills the assigned shot from the first frame. Stay in the specified display environment without people or hands.\nretention_analysis:\nPreserve the original product details and authored camera move.\ndetailed_description:\n[Shot 1]\n' + body.replace(tag, '<Picture 1>') + '\noverall_soundscape:' + sound
    if tags(new) != tags(rendered) or set(re.findall('<Picture \\d+>', new)) != {'<Picture 1>'} or '{{character_ref}}' in new:
        return values
    result = dict(values)
    result.update(generation_prompt=new, use_character=False, character_base64='', character_file='', character_sha256='', character_bytes=0, character_transport='base64')
    for j in range(1, 10):
        result['image_' + str(j)] = ''
    result['image_1'] = values[key]
    selected = {k: v for k, v in b.items() if k.startswith('audio_')}
    selected['image_1'] = b[key]
    result['input_bindings_json'] = json.dumps(selected, separators=(',', ':'))
    return _without_voice(result, script, seg)


def _without_voice(values, script, segment):
    """Detach an unambiguous speaker-only reference from an isolated silent insert."""
    if not isinstance(segment, dict) or segment.get('visual_only') is not True:
        return values
    if any(segment.get(key) for key in ('speaker_units','source_blocks','text','guide_enabled',
                                         'continuation','first_frame_enabled','raw_passthrough')):
        return values
    if (not isinstance(script, str) or values.get('use_character') is not False
            or not values.get('audio_1') or values.get('audio_2') or values.get('audio_3')):
        return values
    if len(re.findall(r'(?i)<Audio\b', script)) != 1 or not re.search(
        r'(?im)^[ \t]*<Subject 1> \(S1\), voice identity referenced by <Audio 1>\.[ \t]*\r?$', script
    ):
        return values
    if re.search(r'(?i)\b(?:source audio|original audio|soundtrack reference|audio reference|use the recording)\b|原声直出|参考音效|保留原声', script):
        return values
    prompt = values.get('generation_prompt')
    if not isinstance(prompt, str) or re.search(r'(?i)<Audio\b|</?d\b|voice[- ]?over|旁白|画外音', prompt):
        return values
    shot = prompt.partition('[Shot 1]')[2].partition('overall_soundscape:')[0]
    if not re.search(r'(?i)\bno (?:speech|dialogue)\b|无口播|无对白', shot):
        return values
    try:
        bindings = json.loads(values.get('input_bindings_json'))
    except (TypeError, ValueError):
        return values
    if type(bindings) is not dict or {k for k in bindings if k.startswith('audio_')} != {'audio_1'}:
        return values
    ref = bindings['audio_1']
    if not isinstance(ref, dict) or ref.get('filename') != values['audio_1']:
        return values
    del bindings['audio_1']
    return dict(values, audio_1='', input_bindings_json=json.dumps(bindings, separators=(',', ':')))
