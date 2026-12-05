"""Scope inherited wrapper lettering on explicitly referenced product cross-sections."""
import json
import re

LETTERING = re.compile(
    r"caption|lettering|print|wrapper|packag|label|logo|signage|specification|ingredient panel|"
    r"\b(?:text|words?|brand name)\b|文字|字样|品名|品牌名|字幕|印字|包装|配料表|标签|招牌", re.I)
ALL_SHOTS = re.compile(
    r"\b(?:each|every|all) (?:shots?|frames?|(?:product )?close[- ]?ups?)\b|"
    r"全片|全程|(?:所有|各)(?:镜头|镜|特写)|每(?:一个|个|一)?(?:镜头|镜|帧|特写)", re.I)


def scope_texture_labels(plan_text, source, metadata):
    from .shot_reference_scene_route import clauses, has_grouped_shots, ids, sections

    meta = json.loads(metadata)
    if has_grouped_shots(meta) or any(meta.get(k) for k in (
        "raw_passthrough", "submitted_authored_cut_group", "first_frame_enabled",
        "last_frame_enabled", "continuation", "guide_enabled", "carry_image",
    )):
        return plan_text
    header, shots = sections(source)
    index = meta.get("shot")
    if type(index) is not int or not 0 <= index < len(shots) or [n for n, _ in shots] != list(range(1, len(shots) + 1)):
        return plan_text
    body = re.split(r"(?im)^overall_soundscape:|^non_diegetic_music:", shots[index][1], maxsplit=1)[0]
    refs = ids(body)
    if len(refs) != 1 or not re.search(r"cross[- ]section|切面|截面", body, re.I):
        return plan_text
    if "<d>" in body.lower() or LETTERING.search(body):
        return plan_text
    if any((ALL_SHOTS.search(c) and LETTERING.search(c)) or
           (re.search(r"\bthroughout\b", c, re.I) and re.search(
               r"\b(?:text|words?|labels?|lettering|logos?|readable|legible)\b", c, re.I))
           for c in clauses(header)):
        return plan_text
    plan = json.loads(plan_text)
    if [plan.get(f"route_slot_{i}") for i in range(1, 10) if plan.get(f"route_slot_{i}")] != list(refs):
        return plan_text
    prompt = plan.get("prompt", "")
    # Anchor the edit to an explicit physical-label instruction and the same wrapper/label pair.
    directive = re.compile(
        r"^Retain the user-specified readable texts: the physical package label "
        r"(?P<label>“[^”<>\n]+”|\"[^\"<>\n]+\") printed on the (?P<wrapper>[\w -]{1,65}wrapper) "
        r"in its original position(?P<end>\.[ \t]*$|, and the closing on-screen )", re.M)
    matches = list(directive.finditer(prompt))
    if len(matches) != 1 or "<d>" in prompt:
        return plan_text
    match = matches[0]
    wrapper, label = map(re.escape, (match["wrapper"], match["label"]))
    revised = directive.sub("" if match["end"].startswith(".") else "Retain the closing on-screen ", prompt)
    revised = re.sub(rf", wrapped in (?:a|an) {wrapper} printed with {label} in its original position on the packaging", "", revised)
    revised = re.sub(rf", {wrapper} with {label}(?=,)", "", revised)
    plan["prompt"] = revised
    return json.dumps(plan, ensure_ascii=False)
