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
    if location:
        return (not CONFLICT.search(source) and not CONFLICT.search(visual)
                and set(re.findall(r"<Picture\s+(\d+)>", visual, re.I)) == ({"1", "2", "3"} if slots[2] else {"1", "2"})
                and _declared_setting(source, visual, scene)
                and _solo_location(visual, slots, bindings))
    return (not CONFLICT.search(source) and not CONFLICT.search(visual)
            and set(re.findall(r"<Picture\s+(\d+)>", visual, re.I)) == {"1", "2"}
            and ("Render this shot in the setting shown in <Picture 2>." in visual
                 or _declared_setting(source, visual, scene)))
