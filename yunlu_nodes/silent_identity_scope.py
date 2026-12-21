"""Conservative isolation for an inherited identity sheet in a silent insert."""

import json
import re
from .visible_identity import _SHEET, _SUBJECT
from .shot_group_metadata import has_grouped_shots

_NEG = re.compile(
    r"(?:provides narration only|is (?:not visible|audio only|outside the frame|completely absent|"
    r"absent from view|not part of this shot|heard but not seen|the narrator, unseen by the audience|"
    r"not on screen|behind the camera)|narrates with no humans|never appears|remains out of shot|"
    r"仅旁白|不出镜|不入画|只闻其声|不露面|不出现|不可见|不在画面中)[.。]?",
    re.I,
)
_PIC = re.compile(r"<Picture ([1-9])>")
_LIST = "Declared uploaded references, with their original user roles: "


def isolate(source, metadata, inventory, result):
    try:
        return _scope(
            source, json.loads(metadata), inventory, json.loads(result), result
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        RecursionError,
    ):
        return result


def _scope(source, m, inventory, q, original):
    if not all(isinstance(x, str) for x in (source, inventory, original)):
        return original
    if m.get("visual_only") is not True or has_grouped_shots(m):
        return original
    if any(
        m.get(k)
        for k in (
            "raw_passthrough",
            "text",
            "speaker_units",
            "continuation",
            "crop_source",
            "first_frame_enabled",
            "last_frame_enabled",
            "guide_enabled",
            "carry_image",
            "boundary_image_inherit",
            "authored_insert_windows",
            "internal_split_origin",
        )
    ):
        return original
    if any(
        v
        for k, v in q.items()
        if k.startswith(
            ("crop_", "compose_scene_", "authored_insert_", "scene_condition")
        )
    ):
        return original
    header, sep, _ = source.replace("\r\n", "\n").partition("\nsummary:")
    people, photos = _SUBJECT.findall(header), _SHEET.findall(header)
    if (
        not sep
        or len(people) != 1
        or len(photos) != 1
        or set(re.findall(r"<Subject (\d+)>", source)) != set(people)
    ):
        return original
    actor, ref = people[0], int(photos[0])
    if (
        m["identity_subjects"] != people
        or m["declared_subjects"] != people
        or m["subject_roles"] != {actor: "person"}
        or header.count(f"<Picture {ref}>") != 1
    ):
        return original
    slots = [q[f"route_slot_{j}"] for j in range(1, 10)]
    active = [v for v in slots if v]
    inv = inventory.lower().split(",")
    if (
        any(type(v) != int or not 0 <= v <= 9 for v in slots)
        or len(inv) != 9
        or set(inv) - {"true", "false"}
        or len(active) < 2
        or len(set(active)) != len(active)
        or ref not in active
        or slots != active + [0] * (9 - len(active))
        or slots != m["slot_indices"]
        or active != m["original_slots"]
        or any(inv[v - 1] != "false" for v in active)
    ):
        return original
    if len(m["bindings"]) != len(active) or any(
        b["roles"] != ["declared_reference"]
        or b["original_slot"] != v
        or b["local_picture"] != i
        or b.get("subject_ids")
        for i, (v, b) in enumerate(zip(active, m["bindings"]), 1)
    ):
        return original
    prompt = q["prompt"]
    if (
        prompt.count("[Shot ") != 1
        or prompt.count("[Shot 1]") != 1
        or "<d>" in prompt
        or "<Video " in prompt
        or prompt.count("summary:") != 1
    ):
        return original
    tag = f"<Subject {actor}>"
    body = prompt.split("[Shot 1]")[1].split("Follow the chosen")[0].strip()
    if body.count(tag) != 1 or not body.startswith("This shot has no dialogue,"):
        return original
    if (
        body not in m["prompt"]
        or prompt.count("detailed_description:") != 1
        or prompt.count("Follow the chosen total duration,") != 1
        or prompt.count("<Picture") != len(_PIC.findall(prompt))
        or set(re.findall(r"<Subject (\d+)>", prompt)) != {actor}
    ):
        return original
    scene, negative = body.split(tag)
    if not re.search(
        r"(?i)\b(?:close[- ]?up|detail|macro|landscape|still life|insert)\b|特写|空镜",
        scene,
    ):
        return original
    if not _NEG.fullmatch(negative.strip()) or not _PIC.search(scene):
        return original
    if re.search(
        r"(?i)\b(?:he|she|his|her|person|woman|man|face|hands?|body|children|people|child|girl|boy|feet|fingers?|arms?|crowd|staff|visitors?|passersby|shadow|legs?|hair|wearing|voice|host|human|portrait|actor|presenter|mirror|reflection|silhouette)\b|人物|人脸|手部|背影|倒影|<Subject",
        scene,
    ):
        return original
    pos = active.index(ref) + 1
    pic = f"<Picture {pos}>"
    if pic in scene or not 2 <= prompt.count(pic) <= 4 or prompt.count(_LIST) != 1:
        return original
    lines = prompt.splitlines(keepends=True)
    new = []
    found = 0
    role_rows = set()
    for index, line in enumerate(lines):
        if line.startswith("[Shot "):
            new.extend(lines[index:])
            break
        if re.search(r"(?i)\b(?:woman|man|person|presenter|host|speaker)\b", line):
            line = re.sub(
                r"\bappears throughout\b", "appears in presenter shots only", line
            )
            line = line.replace("keeps, in every shot,", "keeps, when visible,")

        if pic in line:
            if line.startswith("Declared visual reference: ") and _SHEET.fullmatch(
                line.split(": ", 1)[1].strip()
            ):
                found += 1
                continue
            if re.fullmatch(
                re.escape(pic)
                + r" fixes that one (?:woman|man|person)['’]s identity and appearance and is never treated as several people\.",
                line.strip().removeprefix("Declared visual reference: "),
            ):
                if line.strip() in role_rows:
                    return original
                role_rows.add(line.strip())
                continue
            if not line.startswith(_LIST) or not line.rstrip().endswith("."):
                return original
            refs = line.rstrip()[len(_LIST) : -1].split(", ")
            if sorted(refs) != sorted(
                f"<Picture {i}>" for i in range(1, len(active) + 1)
            ):
                return original
            refs.remove(pic)
            line = _LIST + ", ".join(refs) + "." + line[len(line.rstrip()) :]
        new.append(line)
    if (
        found != 1
        or len(role_rows) != prompt.count(pic) - 2
        or any(int(x) > len(active) for x in _PIC.findall(prompt))
    ):
        return original
    q["prompt"] = _PIC.sub(
        lambda a: f"<Picture {int(a[1]) - 1}>" if int(a[1]) > pos else a[0],
        "".join(new),
    )
    if any(int(v) >= len(active) for v in _PIC.findall(q["prompt"])):
        return original
    q["prompt"] = q["prompt"].replace(
        "detailed_description:",
        "detailed_description:\nThis insert overrides global cast visibility. Keep the presenter entirely off screen.",
        1,
    )
    slots.pop(pos - 1)
    for j, v in enumerate(slots + [0], 1):
        q[f"route_slot_{j}"] = v
    return json.dumps(q, ensure_ascii=False)
