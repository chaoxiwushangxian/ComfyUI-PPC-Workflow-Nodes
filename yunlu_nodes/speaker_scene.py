"""Keep both local pictures for an unambiguous speaker and setting."""
import re

CONFLICT = re.compile(
    r"split[ -]?screen|picture[ -]?in[ -]?picture|collage|composit(?:e|ing)|"
    r"superimpos|green[ -]?screen|cut[ -]?out|overlay|silhouette|off[ -]?screen|"
    r"voice[ -]?over|<Video\s|贴图|画中画|合成图|分屏|拼贴|抠图|画外音|旁白", re.I)
PROTECTED = (
    "carry_image guide_enabled first_frame_enabled last_frame_enabled raw_passthrough "
    "continuation authored_insert_windows authored_insert_enabled internal_split_origin "
    "boundary_image_inherit local_cut_frames submitted_authored_cut_group "
    "protect_explicit_offscreen_narration visual_only"
).split()


def _declared_setting(source, visual, scene):
    """Require matching source and local setting definitions and a shot-local use."""
    def declaration(text, number):
        head, marker, _ = text.partition("summary:")
        if not marker or "[Shot " in head:
            return None
        prefix = f"<Picture {number}>"
        rows = [line.strip() for line in head.splitlines() if line.strip().startswith(prefix)]
        if len(rows) != 1:
            return None
        value = rows[0][len(prefix):].strip()
        if not re.fullmatch(
                r"is the (?:[\w-]+ ){0,5}(?:background|scene|setting) (?:anchor|reference)"
                r"(?:[.:,].*)?", value, re.I):
            return None
        if re.search(r"<|\b(?:not|never|no|except|without|ignore|product|actor|person|identity)\b", value, re.I):
            return None
        return value

    original = declaration(re.sub(r"<d>.*?</d>", "", source, flags=re.S), scene)
    if not original or original != declaration(visual, 2) or visual.count("[Shot ") != 1:
        return False
    shot = visual.split("[Shot ", 1)[1].split("overall_soundscape:", 1)[0]
    return bool(re.search(r"\b(?:from|with|in|against|of) +<Picture 2>", shot, re.I)
                and not re.search(r"\b(?:not|never|ignore|exclude|without|avoid)\b[^.\n]*<Picture 2>", shot, re.I))


def _solo_location(visual, slots, bindings):
    if not _solo_shot(visual):
        return False
    if not slots[2]:
        return True
    extra = slots[2]
    matches = [b for b in bindings if b.get("original_slot") == extra or b.get("local_picture") == 3]
    if len(matches) != 1:
        return False
    b = matches[0]
    if (type(b.get("original_slot")) is not int or b["original_slot"] != extra
            or type(b.get("local_picture")) is not int or b["local_picture"] != 3
            or b.get("subject_ids") != [] or b.get("role") != "declared_reference"
            or b.get("roles") != ["declared_reference"]):
        return False
    shot = visual.split("[Shot ", 1)[1].split("overall_soundscape:", 1)[0]
    return bool(re.search(
        r"\b(?:people|figures|persons) (?:inside|in) <Picture (2|3)> and <Picture (?!\1>)[23]> "
        r"are replaced by (?:her|him|the speaker)\b", shot, re.I))


def _solo_shot(visual):
    if visual.count("[Shot ") != 1:
        return False
    shot = visual.split("[Shot ", 1)[1].split("overall_soundscape:", 1)[0]
    return bool(re.search(r"\b(?:is|remains) the only person in (?:the )?frame\b", shot, re.I)
                and not re.search(r"\b(?:product|package|logo|poster|mirror|reflection|back view|hands only|not true|additional speaker)\b", shot, re.I))



# The binding table may still name one speaker when a visual instruction
# adds a second person or removes the speaker from view.
_CAST_CHANGE = re.compile(
    r"\b(?:a second|another|one more|additional|two|three|multiple|other)\s+"
    r"(?:presenters?|speakers?|hosts?|actors?|persons?|people|man|woman|men|women|adults?|child(?:ren)?|guests?|figures?)\b|"
    r"\b(?:no|without)\s+(?:the\s+)?(?:presenter|speaker|host|actor|person|people|one)\b|"
    r"\b(?:presenter|speaker|host|actor)\s+(?:is |remains )?(?:absent|not visible|out of (?:the )?frame)\b|"
    r"\b(?:hands? only|only (?:the |his |her )?hands?|back view|seen from behind|"
    r"reflection of (?:the )?(?:presenter|speaker|actor|host))\b|"
    r"(?:两|二|三|多)人(?:一起|同时)?(?:同框|入画|出镜|出场)|"
    r"第[二三23]人(?!称)|(?:另一个|第二[个位名]|另一[位名])(?:孩子|儿童|小孩|男孩|女孩)|"
    r"(?:另一名|另一位|第二名|第二位)(?:男子|女子|男士|女士|男生|女生|演员|嘉宾)|"
    r"(?:另[一两]?位|另一个|第二[个位名]|多位|两位|三位|其他)(?:讲解员|主持人|人物|人|演员|嘉宾|主播)|"
    r"(?:只|仅)(?:出现|露出|展示|拍摄)(?:一只|双)?手(?:部)?|双人同框|多人同框|无人出镜|不露脸|人物不入画|只[露见拍]双?手|仅双?手(?:入画|出镜)|背影入画|背对镜头|人物倒影",
    re.I,
)


# Honor layout instructions in the global header and the current visual shot.
_LAYOUT_LOCK = re.compile(
    r"\b(?:pre[- ]?composed|(?:do not|never) (?:split|separate) (?:the |these )?(?:images|references)|"
    r"(?:keep|preserve|retain) (?:the )?original (?:framing|composition)|"
    r"(?:merge|combine) (?:both|the two) (?:references|images) into (?:one|a single) (?:image|frame))\b|"
    r"(?:不(?:要|得|可)|禁止|请勿|勿)分图|(?:保留|保持|沿用|锁定)原(?:始|有|图)?构图|"
    r"(?:合成|合并)(?:为|成)?(?:一张|一幅|同一张|单张)(?:图|画面|照片)",
    re.I,
)


def _cast_conflict(source, visual, meta):
    from .shot_cast_scope import authored_sections

    # Dialogue and unrelated scenes must not veto a valid single-speaker shot.
    clean = re.sub(r"<d>.*?</d>", "", source, flags=re.I | re.S)
    header, parts = authored_sections(clean)
    if _LAYOUT_LOCK.search(header) or _LAYOUT_LOCK.search(visual):
        return True
    index = meta.get("shot")
    local = [text for number, text in parts if type(index) is int and number == index + 1]
    if len(local) > 1:
        return True
    visual = re.split(r"\[Shot\s+\d+\]", visual, flags=re.I)[-1]
    for text in [visual, *local]:
        body = re.split(r"(?im)^overall_soundscape:|^non_diegetic_music:", text, maxsplit=1)[0]
        body = re.sub(
            r"\b(?:no|without) (?:other|additional|second) (?:people|persons?|speakers?|presenters?|man|woman|adults?|child(?:ren)?)\b|"
            r"\bno one else\b|(?:不要|禁止|不允许)(?:两|三)人同框|(?:不要|禁止|不允许|不)(?:出现|加入|新增|添加|让)?(?:其他|第二位|第[二三23])(?:人(?:物)?|主持人|讲解员)",
            "", body, flags=re.I,
        )
        if _CAST_CHANGE.search(body) or _LAYOUT_LOCK.search(body):
            return True
    return False



def _single_identity_line(plan, source, meta):
    """Remove only an adjacent duplicate created by local picture remapping."""
    prompt = plan["prompt"]
    header, separator, body = prompt.partition("summary:")
    original, marker, _ = source.partition("summary:")
    if not separator or not marker or "<d>" in header.lower() or "<d>" in original.lower():
        return plan
    actor = plan["route_slot_1"]
    subject, = meta["identity_subjects"]
    lines = header.splitlines(keepends=True)
    for i, line in enumerate(lines[:-1]):
        text = line.rstrip("\r\n")
        if (line != lines[i + 1] or not text.startswith("<Picture 1> ")
                or text.count("<") != 2 or f"<Subject {subject}>" not in text
                or not re.search(r"\bidentity\b", text, re.I)):
            continue
        declared = text.replace("<Picture 1>", f"<Picture {actor}>", 1)
        if original.splitlines().count(declared) != 1 or header.splitlines().count(text) != 2:
            continue
        return dict(plan, prompt="".join(lines[:i] + lines[i + 1:]) + separator + body)
    return plan


def keep_separate(source, meta, plan, job, *, location=False):
    if not isinstance(source, str) or not isinstance(meta, dict) or not isinstance(plan, dict):
        return False
    if not isinstance(job, (tuple, list)) or len(job) != 3:
        return False
    scene, actors, _ = job
    if not isinstance(actors, (tuple, list)) or len(actors) != 1:
        return False
    actor = actors[0]
    if scene == actor or not all(type(v) is int and 1 <= v <= 9 for v in (actor, scene)):
        return False
    slots = [plan.get(f"route_slot_{i}") for i in range(1, 10)]
    if any(type(v) is not int for v in slots):
        return False
    if location and slots[2]:
        if not 1 <= slots[2] <= 9 or slots[2] in (actor, scene) or slots != [actor, scene, slots[2]] + [0] * 6:
            return False
    elif slots != [actor, scene] + [0] * 7:
        return False
    if plan.get("crop_used") or any(plan.get(f"crop_{i}") for i in range(1, 10)):
        return False
    if any(meta.get(k) for k in PROTECTED):
        return False
    ids = meta.get("identity_subjects")
    if not isinstance(ids, list) or len(ids) != 1 or not isinstance(ids[0], str):
        return False
    if not re.fullmatch("[1-9][0-9]*", ids[0]) or meta.get("subject_roles") != {ids[0]: "person"}:
        return False
    units = meta.get("speaker_units")
    if not isinstance(units, list) or len(units) != 1 or not isinstance(units[0], dict):
        return False
    if str(units[0].get("subject")) != ids[0]:
        return False
    bindings = meta.get("bindings")
    if not isinstance(bindings, list) or not all(isinstance(b, dict) for b in bindings):
        return False
    relevant = [b for b in bindings if b.get("original_slot") in (actor, scene)
                or b.get("local_picture") in (1, 2)]
    if len(relevant) != 2:
        return False
    for i, (slot, subjects, role) in enumerate(
            [(actor, ids, "speaker_identity"), (scene, [], "declared_reference")], 1):
        if not any(type(b.get("original_slot")) is int and b["original_slot"] == slot
                   and type(b.get("local_picture")) is int and b["local_picture"] == i
                   and b.get("subject_ids") == subjects and b.get("role") == role
                   and b.get("roles") == [role] for b in relevant):
            return False
    text = plan.get("prompt")
    if not isinstance(text, str) or text.count("<d>") != 1 or text.count("</d>") != 1:
        return False
    visual = re.sub(r"<d>.*?</d>", "", text, flags=re.S)
    visual = visual.replace("Do not add subtitles, captions, dialogue text, or graphic text overlays.", "")
    if _cast_conflict(source, visual, meta):
        return False
    if location:
        return (not CONFLICT.search(source) and not CONFLICT.search(visual)
                and set(re.findall(r"<Picture\s+(\d+)>", visual, re.I)) == ({"1", "2", "3"} if slots[2] else {"1", "2"})
                and _declared_setting(source, visual, scene)
                and _solo_location(visual, slots, bindings))
    return (not CONFLICT.search(source) and not CONFLICT.search(visual)
            and set(re.findall(r"<Picture\s+(\d+)>", visual, re.I)) == {"1", "2"}
            and ("Render this shot in the setting shown in <Picture 2>." in visual
                 or _declared_setting(source, visual, scene)))
