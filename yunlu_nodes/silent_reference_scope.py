"""Opt-in isolation for structured silent shots. Leave ambiguous routing unchanged."""

import copy
import json
import re

protect = r"(?i)\b(?:flashback|flash frame|portrait|montage|jump cut|hard cut|split.screen|picture.in.picture|title card|illustration|certificate|freeze.frame|poster|logo|intertitle|billboard|opening (?:frame|image)|first.frame|photograph|selfie|collage|memory|cutaway|strobe)\b|[\u4e00-\u9fff]"
actor = r"(?i)\b(?:he|she|man|men|woman|women|child|children|boy|girl|farmer|actor|model|person|people|crowd|figure|human|host|speaker|presenter|hands?|faces?|fingers?|him|her|his|they|them|their|someone|smil\w*|family|visitor|bystander|silhouette|eyes?|reflection|tourist|dancers?|passersby)\b|<(?:subject|picture|video)\b"


pic = re.compile(r"<Picture ([1-9])>", re.IGNORECASE)
exposure = re.compile(
    r"(?i)\b(?:portrait|passenger|worker|customer|driver|performer|pedestrian|adult|kid|parent|chef|athlete|singer|operator|owner|audience|cast|human|character|arm|mouth|skin tone|foot|feet|wearing|shadow of|display screen|crowd|group|pair of|camera cuts?|transition|fade|cut to|enters?|holding|waving|speaking|steps? into|grips?|wears?)s?\b|<[^>]+>"
)


def scope(s, q):
    """Remove only positively identified unused portraits from a single object shot."""
    if "<d>" in q["prompt"] or re.search(protect, s["prompt"]):
        return q

    def body(p):
        if p.count("[Shot 1]") != 1:
            return ""
        return (
            p.split("[Shot 1]")[1]
            .split("Follow the chosen")[0]
            .split("overall_soundscape:")[0]
            .strip()
        )

    if not re.search(
        r"(?i)\b(?:macro|close.up|tracking|fills the frame|lands|spins|rotates|flies|floats|rolls|glides|moves|unfolds|settles)\b",
        body(s["prompt"]),
    ):
        return q
    bodies = [body(p) for p in [s["prompt"], q["prompt"]]]
    if any(not b or re.search(actor, b) or exposure.search(b) for b in bodies):
        return q
    slots = [q["route_slot_" + str(i)] for i in range(1, 10)]
    if not slots[0] or len(set(filter(bool, slots))) != sum(map(bool, slots)):
        return q
    if slots != s.get("slot_indices"):
        return q
    defs = q["prompt"].split("summary:")[0].splitlines()
    if defs[0] != "subject_definitions:":
        return q
    people = set()
    item = []
    for l in defs[1:]:
        if not l.strip():
            continue
        ids = pic.findall(l)
        if len(ids) != 1 or not re.match(r"<Subject [0-9]+>", l):
            return q
        i = int(ids[0])
        if not slots[i - 1]:
            return q
        if re.search(
            r"(?i)facial identity|face identity|facial appearance", l
        ) and re.search(actor, re.sub(r"<[^>]+>", "", l)):
            if i in people:
                return q
            people.add(i)
        elif (
            i == 1
            and not re.search(actor, re.sub(r"<[^>]+>", "", l))
            and re.search(r"(?i)texture|material|product|object|shape|surface", l)
        ):
            item.append(l)
        else:
            return q
    if 1 in people or not people or len(item) != 1:
        return q
    subject = re.split("(?i)referenced by|from <Picture", item[0])[0].split(">")[-1]
    terms = [
        w
        for w in re.findall("[a-z]+", subject.lower())
        if len(w) > 3
        and w
        not in (
            "same",
            "only",
            "main",
            "with",
            "single",
            "consistent",
            "this",
            "that",
            "other",
        )
    ]
    if not terms or any(
        not re.search(r"\b" + terms[-1] + r"s?\b", b, re.IGNORECASE) for b in bodies
    ):
        return q

    def clean(p):
        if p.count("retention_analysis:") != 1 or p.count("detailed_description:") != 1:
            return None
        front, rest = p.split("retention_analysis:")
        keep, tail = rest.split("detailed_description:")
        lines = []
        for sentence in re.split(r"(?<=[.!?])\s+", keep.strip()):
            ids = set(map(int, pic.findall(sentence)))
            if ids & people:
                if ids - people or not re.search(
                    r"(?i)facial identit|facial appearance", sentence
                ):
                    return None
                continue
            lines.append(sentence)
        out = (
            "subject_definitions:\n"
            + item[0]
            + "\nsummary:"
            + front.split("summary:", 1)[1]
            + "retention_analysis:\n"
            + " ".join(lines)
            + "\ndetailed_description:"
            + tail
        )
        if any(i != "1" for i in pic.findall(out)) or body(out) != body(p):
            return None
        return out

    a = clean(q["prompt"])
    if not a:
        return q
    z = copy.deepcopy(q)
    z["prompt"] = a
    retained = [v for j, v in enumerate(slots, 1) if j not in people]
    for i, v in enumerate(retained + [0] * len(people), 1):
        z["route_slot_" + str(i)] = v
    return z


PERSON = re.compile(
    r"\b(?:boys?|girls?|children|child|men|women|woman|man|hands?|mouths?|wrists?|fingers?|lips?|faces?|arms?|person|people|farmer|host|presenter|model|actor|actress|characters?|sellers?|clerks?|guests?|visitors?|speakers?|customers?|grandparents?|mothers?|fathers?|daughters?|sons?|babies|baby|chef|cook|waiter|waitress|doctor|nurse|teacher|students?|couple|crowd|audience|shoppers?|owners?|workers?|operators?|viewers?|influencers?|performers?|runners?|tourists?|passersby|passenger|driver|she|he|his|her|they|them|their)\b",
    re.IGNORECASE,
)
RATIO = re.compile(
    r"(?P<subject>The [a-zA-Z -]{2,55}'s (?:size|scale|proportions?)) relative to (?P<refs>[^.!?\n]+?) (?P<end>(?:remain|remains|stay|stays) (?:natural and consistent|consistent|natural|realistic))\."
)


def clean_ratio(prompt):
    if (
        prompt.count("retention_analysis:") != 1
        or prompt.count("detailed_description:") != 1
    ):
        return prompt
    front, rest = prompt.split("retention_analysis:")
    keep, tail = rest.split("detailed_description:")

    def replace(m):
        refs = m["refs"]
        if not PERSON.search(refs) or not re.fullmatch("[a-zA-Z ',’-]+", refs):
            return m[0]
        if re.search(
            r"(?i)\b(?:must|shall|do|not|never|except|only|always|exactly|same|twice|half|larger|smaller|bigger|above|below|between|left|right|before|after|while|one|two|three|double|triple|without|no)\b",
            refs,
        ):
            return m[0]
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", refs)
        if not all(
            re.fullmatch(r"(?:the |a |an )[a-zA-Z '’-]{2,50}", part) for part in parts
        ):
            return m[0]
        keep = [part for part in parts if not PERSON.search(part)]
        return (
            m["subject"]
            + (" relative to " + " and ".join(keep) if keep else "")
            + " "
            + m["end"]
            + "."
        )

    keep = RATIO.sub(replace, keep)
    return front + "retention_analysis:" + keep + "detailed_description:" + tail


"""Private candidate. Keep only unambiguous physical references across a fade."""
TAG = re.compile(r"<Picture ([1-9])>")
CUT = re.compile(
    r"(?i)\b(?:through (?:the )?black transition|after (?:the )?(?:fade to black|blackout|black transition))\b"
)
SET = "Render this shot in the setting shown in <Picture 1>. Use the setting as environment reference."


def slots(x):
    return [x.get(f"route_slot_{i}", 0) for i in range(1, 10)]


def _repair(old, source, m, result, r):
    """Restore the opening object when a post-fade portrait displaced it."""
    s = slots(old)
    new = slots(r)
    who = new[0]
    if (
        not who
        or any(new[1:])
        or s[0] != who
        or len(set(filter(bool, s))) != sum(map(bool, s))
    ):
        return result
    chunks = re.split(r"(?m)^\[Shot (\d+)\]", source)
    i = m["shot"]
    if (
        type(i) != int
        or i < 0
        or i != m["segment_index"]
        or chunks[1::2] != list(map(str, range(1, len(chunks) // 2 + 1)))
    ):
        return result
    body = chunks[2 * i + 2].split("overall_soundscape:")[0].strip()
    parts = CUT.split(body)
    if (
        re.search(protect, body)
        or len(parts) != 2
        or not re.search("(?i)to black", parts[0])
        or TAG.findall(body) != [str(who)]
        or TAG.search(parts[0])
    ):
        return result
    if PERSON.search(parts[0]) or re.search(
        r"(?i)\b(?:person|man|woman|child|hands?|face|she|he|they|crowd|actor|host|people|boy|girl|figure|presenter|model|portrait|human|someone|fingers?|reflection|silhouette)\b",
        parts[0],
    ):
        return result
    if re.search(
        r"(?i)\b(?:exclude|never|without|except|not|explicit|foreground|poster|only reference|first frame|last frame|collage|flashback|cutaway|split.screen|montage)\b|<d>|[\u4e00-\u9fff]",
        body,
    ):
        return result
    if not re.search(r"(?i)with a (?:softly )?blurred background\b", parts[1]):
        return result
    if re.search(
        r"(?i)\b(?:background|setting|environment|backdrop|location|scene)\b",
        re.sub("(?i)with a (?:softly )?blurred background", "", body),
    ):
        return result
    p = r["prompt"]
    if (
        "subject_definitions:" not in p
        or p.count(SET) != 1
        or p.count("[Shot 1]") != 1
        or set(TAG.findall(p)) != {"1"}
    ):
        return result
    defs = old["prompt"].split("summary:")[0].splitlines()
    objects = []
    people = []
    for line in defs[1:]:
        if not line.strip():
            continue
        hit = re.fullmatch(
            r"<Subject \d+> (.+?) referenced by <Picture ([1-9])>, (.+)", line
        )
        if not hit or len(TAG.findall(line)) != 1:
            return result
        title, j, detail = hit.groups()
        if "facial identity" in detail:
            if j == "1":
                people.append(line)
        elif re.search(r"(?i)\b(?:texture|material|product|shape|surface)\b", detail):
            noun = title.split()[-1]
            if not re.fullmatch("[a-zA-Z]{3,}", noun):
                return result
            if not re.search(
                r"(?i)\b(?:the |same )" + noun + r" fills the frame\b", parts[0]
            ) or not re.search(r"(?i)\bsame " + noun + r"\b", parts[1]):
                return result
            objects.append((line, int(j), noun))
        else:
            return result
    if len(objects) != 1 or len(people) != 1 or people[0] not in p:
        return result
    line, j, noun = objects[0]
    item = s[j - 1]
    if not item or item == who:
        return result
    for text, n in ((line, item), (people[0], who)):
        if TAG.sub(f"<Picture {n}>", text) not in chunks[0]:
            return result
    if not re.match(r"^From [0-9:.]+ to [0-9:.]+,\n", body):
        return result
    action = body.split("\n", 1)[1].replace(f"<Picture {who}>", "<Picture 1>")
    if re.search(
        r"(?i)\b(?:setting|background|location|scene)\b[^.\n]*<Picture", chunks[0]
    ):
        return result
    if p.count(action) != 2 or old["prompt"].count(action) != 2:
        return result
    remaining = p.split("summary:", 1)[1]
    if remaining.count("<Picture 1>") != 3:
        return result
    remaining = remaining.replace(
        SET,
        "Show only the object from <Picture 1> before the fade to black. The person from <Picture 2> appears only after black. Keep the same object throughout.",
    ).replace(action, action.replace("<Picture 1>", "<Picture 2>"))
    r["prompt"] = (
        "subject_definitions:\n"
        + TAG.sub("<Picture 1>", line)
        + "\n"
        + TAG.sub("<Picture 2>", people[0])
        + "\nsummary:"
        + remaining
    )
    r.update(route_slot_1=item, route_slot_2=who)
    return json.dumps(r, ensure_ascii=False)


def apply_scope(plan, source, metadata, inventory, result, *, enabled=False):
    """Return the original serialized route on disabled, conflicting or malformed input."""
    if enabled is not True:
        return result
    try:
        r = result
        m = json.loads(metadata)
        q = json.loads(result)
        raw = json.loads(plan)
        if (
            m.get("visual_only") is not True
            or m.get("raw_passthrough")
            or m.get("speaker_units")
            or m.get("text")
        ):
            return result
        if any(
            m.get(k)
            for k in (
                "last_frame_enabled",
                "first_frame_enabled",
                "authored_insert_windows",
                "guide_enabled",
                "continuation",
                "carry_image",
                "authored_shot_windows",
                "source_blocks",
                "action_provenance",
            )
        ):
            return result
        available = inventory.lower().split(",")
        if len(available) != 9:
            return result
        for obj in (raw, q):
            vals = slots(obj)
            if any(
                type(n) != int
                or not 0 <= n <= 9
                or (n and available[n - 1].strip() not in ("false", "0"))
                for n in vals
            ):
                return result
            if any(
                v
                for k, v in obj.items()
                if k.startswith(
                    (
                        "guide_",
                        "protect_",
                        "first_frame_",
                        "last_frame_",
                        "compose_scene_",
                        "crop_",
                        "authored_insert_",
                        "route_audio_slot_",
                        "scene_condition_",
                    )
                )
            ):
                return result
        if any(b.get("roles") != ["declared_reference"] for b in m.get("bindings", [])):
            return result
        if SET in source or SET in raw.get("prompt", ""):
            return result
        z = _repair(raw, source, m, result, q)
        if z != r:
            return z
        if slots(raw) != slots(q):
            return r
        action = (
            q["prompt"]
            .split("[Shot 1]")[-1]
            .split("overall_soundscape:")[0]
            .replace(
                "Follow the chosen total duration, the authored actions, their exact lines and the intentional pauses.",
                "",
            )
        )
        if PERSON.search(action):
            return r
        x = scope(m, q)
        if x == q:
            return r
        x["prompt"] = clean_ratio(x["prompt"])
        return json.dumps(x, ensure_ascii=False)
    except (
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        ValueError,
        RecursionError,
    ):
        return result
