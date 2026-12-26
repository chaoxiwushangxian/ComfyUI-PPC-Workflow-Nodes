"""Conservative per-shot image selection for explicitly scoped, independent cuts."""
import re

_LABEL = re.compile(r"<Picture ([1-9])>")
_DECL = re.compile(r"^<Picture ([1-9])>: (scene|object) reference for "
                   r"\[Shot (\d{1,2}(?:, *(?:Shot )?\d{1,2})*)\](?=,|\.| *$)", re.M)
_CUT = re.compile(r"^\[Shot (\d{1,2})\]", re.M)
_SPOKEN = re.compile(r"<d>.*?</d>", re.S)
_FORBID = re.compile(r"(?i)another angle|same room|same location|same space|"
                     r"same scene|single take|all shots|across shots|同一房间|另一角度|"
                     r"连续长镜头|每一镜|全程|<Video |<Motion |<Subject (?!1>)|@图片")
_HOLD = re.compile(r"(?i)\b(?:holds?|holding|supports?|cradles?|lifts?|raises?|presents?)\b|"
                   r"托住|托起|手持|捧着|拿着")
_NEG = re.compile(r"(?i)\b(?:never|not|without|no|avoid|cannot|don't|doesn't)\b|禁止|不要|不能|避免")


def _tags(s):
    return {int(v) for v in _LABEL.findall(s)}


def _clear(s, source=True):
    return (not _FORBID.search(s)
            and not (source and re.search(r"(?i)continuous shot|every shot", s))
            and not re.search(r"(?i)<\s*picture\b", _LABEL.sub("", s))
            and s.count("<d>") == s.count("</d>") == len(_SPOKEN.findall(s))
            and not any(_LABEL.search(x) for x in _SPOKEN.findall(s)))


def _action(body, item):
    for line in re.split(r"[.\n;。；!?！？]", _SPOKEN.sub("", body)):
        if (item in _tags(line) and _HOLD.search(line) and not _NEG.search(line)
                and not line.lstrip().startswith("<Picture ")):
            return True
    return False


def select(authored, segs, imgs, scenes, separate):
    """Return (object ids, scene id) per cut, or None to preserve the entire route."""
    count = len(segs)
    if (not isinstance(authored, str) or not 2 <= count <= 10 or len(scenes) < 2
            or [k for k, _ in imgs] != list(range(1, len(imgs) + 1))
            or not _clear(authored)):
        return None
    parts = _CUT.split(authored)
    if any(_CUT.search(v) or _DECL.search(v) for v in _SPOKEN.findall(authored)):
        return None
    if parts[1::2] != [str(i) for i in range(1, count + 1)]:
        return None
    specs = _DECL.findall(parts[0])
    if len(re.findall(r"(?im)^<Picture [1-9]>: (?:object|scene) reference", authored)) != len(specs):
        return None
    if (len(specs) != len(imgs) or {int(x[0]) for x in specs} != {k for k, _ in imgs}
            or _tags(parts[0]) != {k for k, _ in imgs}):
        return None
    active = [dict() for _ in segs]
    for tag, kind, shots in specs:
        for number in map(int, re.findall(r"\d+", shots)):
            if not 1 <= number <= count or int(tag) in active[number - 1]:
                return None
            active[number - 1][int(tag)] = kind
    result = []
    pictures = [v for _, v in imgs]
    if any(getattr(v, "ndim", None) != 4 or v.shape[0] != 1 for v in pictures + list(scenes)):
        return None
    for i, (seg, body, roles) in enumerate(zip(segs, parts[2::2], active)):
        if (not isinstance(seg, dict) or seg.get("shot") != i or seg.get("source_blocks") != [i]
                or seg.get("declared_subjects") != ["1"] or any(seg.get(k) for k in (
                    "raw_passthrough", "visual_only", "continuation", "guide_enabled",
                    "first_frame_enabled", "grouped_shots", "authored_shot_windows", "internal_split"))):
            return None
        prompt = seg.get("prompt")
        if (not isinstance(prompt, str) or not _clear(prompt, source=False)
                or _tags(prompt) != set(roles) or _tags(body) != set(roles)):
            return None
        for tag, kind, shots in _DECL.findall(prompt):
            if roles.get(int(tag)) != kind or i + 1 not in map(int, re.findall(r"\d+", shots)):
                return None
        scene = [t for t in roles if roles[t] == "scene"]
        objects = sorted(t for t in roles if roles[t] == "object")
        settings = re.findall(r"(?im)^Setting:.*", body)
        local = re.findall(r"(?im)^Setting:.*", prompt)
        if (len(scene) != 1 or len(objects) > 1 or len(settings) != 1 or len(local) != 1
                or _tags(settings[0]) != set(scene) or _tags(local[0]) != set(scene)):
            return None
        if objects and not (_action(body, objects[0]) and _action(prompt, objects[0])):
            return None
        if not separate(authored, prompt, pictures, scenes[i % len(scenes)],
                        scenes[(i + 1) % len(scenes)], i + 1, count, False):
            return None
        result.append((objects, scene[0]))
    return result
