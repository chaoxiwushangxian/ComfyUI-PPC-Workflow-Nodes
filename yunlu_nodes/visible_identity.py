"""Keep explicitly assigned identity references after shot timing is fixed."""
import json
import re

from .shot_group_metadata import has_grouped_shots


_SUBJECT = re.compile(r"^<Subject (\d+)>[, :\t]+(?:is )?the (?:sole|only|single) (?:on[- ]screen|visible) (?:woman|man|person|speaker|presenter)\b", re.I | re.M)
_SHEET = re.compile(
    r"^<Picture ([1-9])> is one (?:woman|man|person)['’]s multi-angle reference sheet, "
    r"used for (?:her|his|their) identity only(?: and never split into several people)?\.[ \t]*$",
    re.I | re.M,
)
_EXPLICIT = re.compile(
    r"^[ \t]*<Picture ([1-9])>(?:[ \t]*:[ \t]*|[ \t]+is[ \t]+)"
    r"(?:the )?(?:facial |face )?identity reference for "
    r"(?:<Subject ([1-9]\d*)>|Subject ([1-9]\d*)) only[.]?[ \t]*$",
    re.I | re.M,
)
_CONFLICT = re.compile(
    r"\b(?:no (?:visible )?(?:human|presenter|speaker|actor|one)|nobody|empty scene|"
    r"(?:product|object|landscape|scenery)[ -]only|(?:her|his|their) back (?:is )?to (?:the )?camera|"
    r"(?:face|head) (?:is |remains )?(?:fully |partially )?(?:hidden|occluded|covered|cropped|"
    r"obscured|outside|not (?:shown|visible|in frame))|"
    r"(?:two|multiple|other|additional) (?:people|persons|speakers|women|men)|"
    r"not (?:a )?(?:frontal|front[- ]facing))\b|不入镜|仅拍手|不拍脸|背对|只拍产品", re.I,
)


_EXCLUDE = re.compile(
    r"\b(?:back[- ]view|from behind|rear view|behind (?:her|him|them)|only (?:his|her|their) back|"
    r"away from the camera|face (?:hidden|obscured|covered|concealed|not visible|out of)|"
    r"(?:no|hidden|covered|obscured|cropped) face|unseen|out of view|only hands|hands? only|"
    r"without showing|body double|turns? away|(?:second|another|different) (?:woman|man|person)|"
    r"no (?:woman|man|person|people|visible person)|mirror|silhouette|off[- ](?:screen|camera)|"
    r"voice[- ]?over|out of frame|change clothes|new outfit|replace\w* (?:her|his) face|"
    r"avoid (?:using )?(?:the )?(?:face|portrait|reference)|do not (?:show|use)|"
    r"never (?:show|use)|instead of|masked|face mask|turned away|not in frame)\b"
    r"|不露脸|背影|画外音|无人|不出镜|只拍手|换人|遮脸|换装", re.I
)


# A frontal camera angle can describe a product, even with a named narrator.
# Test the current shot after removing quoted speech, not the global cast.
_UNSEEN = re.compile(
    r"(?:<Subject [1-9]\d*>|(?:^|[.!?。！？;；])\s*(?:she|he|the presenter|the host|主持人|主角))"
    r"\s*(?:"
    r"(?:(?:is|remains|stays)\s+)?(?:not (?:visible|seen|shown|in view|on screen)|unseen|"
    r"only (?:heard|audible)|heard but not seen|outside the frame|out of shot|completely absent|"
    r"absent from view|not part of this shot|the narrator, unseen by the audience|"
    r"behind the camera|(?:audio|voice|narration|narrator)[ -]only)|"
    r"(?:never|does not|doesn't) (?:appear|enter)s?|"
    r"(?:provides|supplies) (?:audio|voice|narration) only|narrates with no humans|"
    r"only narrates|仅(?:有)?(?:声音|旁白|配音)|只(?:闻其声|提供(?:声音|旁白|配音))|"
    r"不露面|不现身|不入画|不出现|不可见|不在画面中"
    r")(?=\s*(?:[.!?。！？;；]|$))",
    re.I | re.M,
)


# A separate background exclusion can coexist with a visible foreground subject.
# Ignore only a complete clause in the eligibility check. Preserve the rendered prompt.
_EMPTY_BACKGROUND = re.compile(
    r"(?:^|(?<=[.!?。！？;；\n]))[ \t]*(?:"
    r"no (?:(?:other |visible )?(?:people|persons?|humans?|human figures?)|one is visible)"
    r" (?:in the background|behind (?:her|him|the presenter|the host))|"
    r"(?:the )?background is an empty scene|(?:背景中?|身后|后方)无人)"
    r"(?=[ \t]*(?:[.!?。！？;；\n]|$))",
    re.I,
)


def restore(source, metadata, inventory, result):
    if not all(isinstance(s, str) for s in (source, metadata, inventory, result)):
        return result
    try:
        return _restore(source, json.loads(metadata), inventory, json.loads(result), result)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return result


def _restore(source, meta, inventory, route, result):
    head, sep, _ = source.partition("\nsummary:")
    head = head.replace("\r\n", "\n").rstrip("\r")
    subjects = _SUBJECT.findall(head)
    refs = _SHEET.findall(head)
    explicit = _EXPLICIT.findall(head)
    if explicit:
        if refs or len(explicit) != 1:
            return result
        picture, tagged, plain = explicit[0]
        if subjects != [tagged or plain]:
            return result
        # Reject competing identity sources even if written in a different style.
        for line in head.splitlines():
            if "<picture " in line.lower() and not _EXPLICIT.fullmatch(line) and re.search(
                    r"\b(?:identity|facial|face|portrait|appearance|likeness|wardrobe)\b", line, re.I):
                return result
        refs = [picture]
    if not sep or len(subjects) != 1 or len(refs) != 1 or source.count("subject_definitions:") != 1:
        return result
    subject, ref = subjects[0], int(refs[0])
    if (set(re.findall(r"<Subject (\d+)>", source)) != {subject}
            or meta.get("identity_subjects") != [subject] or meta.get("declared_subjects") != [subject]
            or meta.get("subject_roles") != {subject: "person"}):
        return result
    if has_grouped_shots(meta) or meta.get("last_frame_enabled"):
        return result
    if any(meta.get(k) for k in ("raw_passthrough", "continuation", "guide_enabled", "carry_image",
                                  "boundary_image_inherit", "crop_source", "first_frame_enabled")):
        return result
    if any(v for k, v in route.items() if k.startswith(("crop_", "compose_scene_", "authored_insert", "scene_condition"))):
        return result
    available = [flag.strip().lower() for flag in inventory.split(",")]
    if len(available) != 9 or set(available) - {"true", "false"} or available[ref - 1] != "false":
        return result
    if (head.count(f"<Picture {ref}>") != 1 or meta["original_slots"].count(ref) != 1
            or meta["slot_indices"].count(ref) != 1):
        return result
    prompt = route["prompt"]
    if (prompt.count("[Shot ") != 1 or prompt.count("\nsummary:") != 1
            or prompt.count("detailed_description:") != 1 or "<Video " in prompt):
        return result
    body = prompt.split("[Shot ", 1)[1].split("overall_soundscape:", 1)[0]
    body = re.sub(r"<d>[^<>]*</d>", "", body)
    # A speaker label may name a different voice slot. Strip it only for visibility checks.
    body = re.sub(rf"(<Subject {subject}>)[ \t]*(?:\(S[1-9]\d*\)|（S[1-9]\d*）)[ \t]*",
                  r"\1 ", body, flags=re.I)
    if re.search(rf"<Subject {subject}>\s+(?:(?:微笑|正对镜头|面对镜头)(?=[。！？；\s]|$)|"
                 r"(?:stands|sits|walks|smiles|faces|beside|"
                 r"remains visible|is visible|looks at the camera)\b)", body, re.I):
        body = _EMPTY_BACKGROUND.sub("", body)
    if _UNSEEN.search(body):
        return result
    if _EXCLUDE.search(body) or _CONFLICT.search(body) or set(re.findall(r"<Subject (\d+)>", prompt)) - {subject}:
        return result
    if "<d>" in body or "</d>" in body:
        return result
    tag = f"<Subject {subject}>"
    if tag not in body and not (meta.get("visual_only") is True and
                                re.search(r"\b(?:She|He) (?:walks|stands|looks|smiles|faces|sits)\b", body)):
        return result
    if not re.search(r"\b(?:frontal|front[- ]facing|side-front|face toward the camera|faces the camera|her face|his face)\b", body, re.I):
        return result
    slots = [route[f"route_slot_{i}"] for i in range(1, 10)]
    if any(type(n) is not int or not 0 <= n <= 9 for n in slots):
        return result
    active = [n for n in slots if n]
    if (not active or len(active) >= 9 or ref in active or len(set(active)) != len(active)
            or slots != active + [0] * (9 - len(active))
            or any(available[n - 1] != "false" for n in active)):
        return result
    if any(not 1 <= int(n) <= len(active) for n in re.findall(r"<Picture (\d+)>", prompt)):
        return result
    index = len(active) + 1
    route[f"route_slot_{index}"] = ref
    cue = (f"\n<Picture {index}> supplies only the identity of {tag}. "
           "Keep the specified clothing and scene. Show one person, never a reference sheet.")
    route["prompt"] = prompt.replace("\nsummary:", cue + "\nsummary:", 1)
    return json.dumps(route, ensure_ascii=False)
