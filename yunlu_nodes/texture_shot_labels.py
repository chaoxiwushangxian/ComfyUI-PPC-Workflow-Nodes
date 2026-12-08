"""Scope inherited wrapper lettering on explicitly referenced product cross-sections."""
import json
import re

LETTERING = re.compile(
    r"caption|lettering|print|wrapper|packag|label|logo|signage|specification|ingredient panel|"
    r"\b(?:text|words?|brand name)\b|文字|字样|品名|品牌名|字幕|印字|包装|配料表|标签|招牌", re.I)
ALL_SHOTS = re.compile(
    r"\b(?:each|every|all) (?:shots?|frames?|(?:product )?close[- ]?ups?)\b|"
    r"全片|全程|(?:所有|各)(?:镜头|镜|特写)|每(?:一个|个|一)?(?:镜头|镜|帧|特写)", re.I)
DIRECTIVE = re.compile(
    r"^Retain the user-specified readable texts: the physical package label "
    r"(?P<label>“[^”<>\n]+”|\"[^\"<>\n]+\") printed on the (?P<wrapper>[\w -]{1,65}wrapper) "
    r"in its original position(?P<end>\.[ \t]*$|, and the closing on-screen )", re.M)
SOUND = re.compile(r"(?im)^overall_soundscape:|^non_diegetic_music:")
DIALOGUE = re.compile(r"<\s*/?\s*d\b", re.I)


def texture_slot(body, ids):
    body = SOUND.split(body, maxsplit=1)[0]
    refs = ids(body)
    if len(refs) == 1 and re.search(r"cross[- ]section|切面|截面", body, re.I):
        if not DIALOGUE.search(body) and not LETTERING.search(body):
            return refs[0]
    return None


def scope_group(plan_text, source_shots, meta):
    from .shot_reference_scene_route import SHOT, ids, sections

    indices = meta["authored_shot_indices"]
    if (not meta.get("submitted_authored_cut_group")
            or any(type(index) is not int or not 0 <= index < len(source_shots) for index in indices)
            or indices != list(range(indices[0], indices[0] + len(indices)))
            or meta.get("speaker_units") or meta.get("text")):
        return plan_text
    plan = json.loads(plan_text)
    prompt = plan.get("prompt", "")
    heading, compiled = sections(prompt)
    if [number for number, _ in compiled] != list(range(1, len(indices) + 1)) or DIALOGUE.search(prompt):
        return plan_text
    matches = list(DIRECTIVE.finditer(heading))
    if len(matches) != 1 or len(list(DIRECTIVE.finditer(prompt))) != 1:
        return plan_text
    match = matches[0]
    routed = [plan.get(f"route_slot_{i}") for i in range(1, 10)]
    targets = []
    for original_index, (local_shot, compiled_body) in zip(indices, compiled):
        slot = texture_slot(source_shots[original_index][1], ids)
        refs = ids(SOUND.split(compiled_body, maxsplit=1)[0])
        if slot and len(refs) == 1 and routed[refs[0] - 1] == slot and texture_slot(compiled_body, ids):
            targets.append(local_shot)
    if not targets or len(targets) == len(compiled):
        return plan_text

    body = prompt[len(heading):]
    label, wrapper = match["label"], match["wrapper"]
    only_where_requested = "only in shots that explicitly call for readable packaging text"
    heading = heading[:match.start("end")] + " " + only_where_requested + heading[match.start("end"):]
    label, wrapper = re.escape(label), re.escape(wrapper)
    heading = re.sub(rf"(, wrapped in (?:a|an) {wrapper} printed with {label} in its original position on the packaging)",
                     rf"\1 {only_where_requested}", heading, count=1)
    heading = re.sub(rf"(, {wrapper} with {label})(?=,)", rf"\1 {only_where_requested}", heading, count=1)
    note = ("Render the referenced cross-section material in this shot. "
            "Do not add overprinted packaging lettering to the cut surface.")
    shot_marks = list(SHOT.finditer(body))
    shot_texts = []
    for index, shot in enumerate(shot_marks):
        end = shot_marks[index + 1].start() if index + 1 < len(shot_marks) else len(body)
        shot_text = body[shot.start():end]
        if int(shot[1]) in targets:
            sound = SOUND.search(shot_text)
            before_sound = shot_text[:sound.start()] if sound else shot_text
            shot_content = before_sound.rstrip()
            newline = "\r\n" if "\r\n" in before_sound else "\n"
            shot_text = shot_content + newline + note + shot_text[len(shot_content):]
        shot_texts.append(shot_text)
    plan["prompt"] = heading + "".join(shot_texts)
    return json.dumps(plan, ensure_ascii=False)


def scope_texture_labels(plan_text, source, metadata):
    from .shot_group_metadata import has_grouped_shots
    from .shot_reference_scene_route import clauses, ids, sections

    meta = json.loads(metadata)
    if any(meta.get(k) for k in ("first_frame_enabled", "last_frame_enabled",
                                "continuation", "guide_enabled", "carry_image")):
        return plan_text
    header, shots = sections(source)
    if [n for n, _ in shots] != list(range(1, len(shots) + 1)):
        return plan_text
    if any((ALL_SHOTS.search(c) and LETTERING.search(c)) or
           (re.search(r"\bthroughout\b", c, re.I) and re.search(
               r"\b(?:text|words?|labels?|lettering|logos?|readable|legible)\b", c, re.I))
           for c in clauses(header)):
        return plan_text
    if has_grouped_shots(meta):
        return scope_group(plan_text, shots, meta)
    index = meta.get("shot")
    if (meta.get("raw_passthrough") or meta.get("submitted_authored_cut_group")
            or type(index) is not int or not 0 <= index < len(shots)):
        return plan_text
    slot = texture_slot(shots[index][1], ids)
    if not slot:
        return plan_text
    plan = json.loads(plan_text)
    if [plan.get(f"route_slot_{i}") for i in range(1, 10) if plan.get(f"route_slot_{i}")] != [slot]:
        return plan_text
    prompt = plan.get("prompt", "")
    # Anchor the edit to an explicit physical-label instruction and the same wrapper/label pair.
    matches = list(DIRECTIVE.finditer(prompt))
    if len(matches) != 1 or DIALOGUE.search(prompt):
        return plan_text
    match = matches[0]
    wrapper, label = map(re.escape, (match["wrapper"], match["label"]))
    revised = DIRECTIVE.sub("" if match["end"].startswith(".") else "Retain the closing on-screen ", prompt)
    revised = re.sub(rf", wrapped in (?:a|an) {wrapper} printed with {label} in its original position on the packaging", "", revised)
    revised = re.sub(rf", {wrapper} with {label}(?=,)", "", revised)
    plan["prompt"] = revised
    return json.dumps(plan, ensure_ascii=False)
