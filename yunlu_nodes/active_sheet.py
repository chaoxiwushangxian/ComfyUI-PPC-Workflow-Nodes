"""Restore an authored identity label on an already active, unlabelled reference."""
import hashlib
import json
import re

from .shot_group_metadata import has_grouped_shots
from .visible_identity import _CONFLICT, _EXCLUDE, _SHEET, _SUBJECT, _UNSEEN


def _number(x):
    return type(x) is int and x >= 0


_SCENERY = frozenset("""
    a an the is are provides supplies of at for in on with and or to from by as only
    space view background scene setting place reference anchor framing height width
    placement ground position front standing side back horizontal vertical angle
    depth perspective composition left right central lighting light daylight natural
    desk table shelf floor ceiling office home house room wall books window door
    observation deck railing fence posts walkway balcony bridge courtyard garden
    kitchen counter empty interior exterior outdoors indoors park street cafe
    path trees mountains hills sky lake cliffs water bay valley river sea coast
    layered layers layering surface distant near far open wide low high clear
    yellow emerald blue red brown green gray grey white black dark stone faux
    wood wooden metal rope net slab glass paving paved concrete steel sun clouds
""".split())


def _clear_cast(head, overview, detail, voice):
    # A talk or a similar neutral summary is safe only with a simple cast and
    # no unscoped staging directions. Do not infer visibility from agreement.
    first, role, *others = head.strip().splitlines()
    if first != "subject_definitions:":
        return False
    match = _SUBJECT.match(role)
    if not match:
        return False
    declared = re.findall(r"\(S([1-3])\)|<Audio ([1-3])>", head)
    if declared and declared != [(str(voice), ""), ("", str(voice))]:
        return False
    suffix = re.sub(r"\. (?:Her|His|Their) fixed speaking source is \(S[1-3]\), "
                    r"with voice identity referenced by <Audio [1-3]>\.$", ".", role[match.end():])
    if not re.fullmatch(r"(?:(?: in| with) [a-zA-Z, -]{1,300})?\.", suffix):
        return False
    attire = set("""
        a an the in with and short long straight dark light hair black brown white red
        blue round frame glasses gray grey gold silver green pink navy clean plain
        casual dark smart simple jacket shirt sweatshirt blazer dress hoodie top scarf
        sweater sleeve sleeves coat pants jeans trousers slacks skirt shoes sneakers
        sandals flat wide leg neck off polka dot button check striped patterned denim cotton
        yellow cream beige purple orange soft smooth leather collar collared thin
        framed neat curly wavy blond blonde tied ponytail bob cropped small large
    """.split())
    if set(re.findall("[a-z]+", suffix.lower())) - attire:
        return False
    for row in others:
        if _SHEET.fullmatch(row) or row == "The recording supplies voice timbre only, never source dialogue.":
            continue
        if not re.fullmatch(r"<Picture [1-9]> (?:provides|supplies|is) [^<>.!?\n]+\.", row):
            return False
        scene = row.split("> ", 1)[1]
        if (not re.fullmatch(r"[a-zA-Z ,:-]+\.", scene)
                or not set(re.findall("[a-z]+",scene.lower())).issubset(_SCENERY)):
            return False
        if re.search(r"\b(?:human|people|person|woman|man|actor|people|guest|family|child|character|"
                     r"girl|boy|son|daughter|speaker|narrator|she|he|her|his|their|hands?|faces?|"
                     r"walks?|enters?|joins?|hide|hidden|covers?|obscure\w*|profile|facing|no|not|only)\b",
                     row, re.I):
            return False
    if detail.strip() and not re.fullmatch(
            r"All assigned spoken language is heard only, never rendered as new readable graphic text in the image\. "
            r"Retain only user-specified physical signs, package labels, garment prints, or store text in their "
            r"original physical locations\.", detail.strip()):
        return False
    if "\nretention_analysis:" not in overview:
        return bool(re.fullmatch(
            r"(?:(?:a|an|the|one) )?(?:(?:short|simple|single|solo|direct|quiet|indoor|outdoor|"
            r"brief|personal|informal|natural|friendly|casual|spoken) ){0,3}"
            r"(?:talk|monologue|address|portrait|speech|presentation|introduction|greeting|message)\.",
            overview.strip(), re.I))
    # Protect explicit directions on another take. Only a separate closing
    # sequence may include back-view framing outside the current dialogue.
    global_text = re.sub(r"(?i)\bthe closing shots (?:open out|cut|move) [^.\n]{1,115}"
                         r"back view before a final (?:close )?smile\.", "", overview)
    global_text = re.sub(r"\bis never treated as several people\.", "", global_text, flags=re.I)
    global_text = re.sub(r"\bback-view composition in the shots that use it\.", "", global_text, flags=re.I)
    if re.search(r"\b(?:no|not|neither|without|another|also|additional|two|several|pair|duo|group|"
                 r"hands?|fingers?|palms?|facing|occlu\w*|cover\w*|obscur\w*|obstruct\w*|profile|"
                 r"hidden|absent|alone with|behind|away|back[- ]view|the back|turned|turns|sideways|"
                 r"child\w*|daughter|son|companion|friend|assistant|guest|joins?|enters?|stands?|sits?|"
                 r"walking|walks?|passes|appears beside|together|they|their|she|he|her|his|father|mother|"
                 r"screen only|voice[- ]over|only voice|only audio|off[- ]screen)\b|[\u3400-\u9fff]",
                 global_text, re.I):
        return False
    return True


def _source_projection(source, raw, action, line, head, voice):
    """Rebuild the shot envelope. Shared changes to both compiled strings are not evidence."""
    def lines(s):
        return [x.strip() for x in s.splitlines() if x.strip()]

    start, summary = raw.split("\nsummary:")
    if not head.startswith(start+"\n") or len(lines(start)) != 2:
        return False
    short, detailed = summary.split("\ndetailed_description:")
    pre, take = detailed.split("[Shot 1]\n")
    intro = source.split("\nsummary:")[1].split("\ndetailed_description:")[0]
    raw_pre = source.split("\ndetailed_description:")[1].split("[Shot 1]\n")[0]
    if not _clear_cast(head, intro, pre, voice) or lines(pre) != lines(raw_pre):
        return False
    if not take.startswith(action + line):
        return False
    after = take[len(action+line):]
    if not after.strip():
        return lines(short) == lines(intro) and len(lines(intro)) == 1
    intro, keep = intro.split("\nretention_analysis:")
    summary_text, retention = short.split("\nretention_analysis:")
    expected = "One continuous shot, already established from the first frame. " + action
    if not summary_text.strip().startswith(expected.rstrip()):
        return False
    rest = summary_text.strip()[len(expected.rstrip()):].strip()
    if rest and (not intro.strip().endswith(rest) or rest not in intro.strip().split(". ", 1)):
        return False
    kept = " ".join(v for v in lines(keep) if "<Picture " not in v)
    chunks = lines(retention)
    # Fixed, public compiler guidance only. Unknown variants retain original output.
    if len(chunks) != 2 or kept != chunks[0] or chunks[1] != (
            "Do not insert reference stills or detail cards as shots. The first frame already shows the current "
            "described location and physical state. Preserve the same person, facial proportions, age, hair, clothing "
            "and accessories. Compare all references assigned to each identity together. Scene references supply "
            "scenery only. Maintain continuous motion within each authored take."):
        return False
    post, sound = after.split("\noverall_soundscape:")
    if post.strip() != ("Perform each described action with its adjacent exact spoken line, preserving authored "
                        "silent holds and emotional pauses. The complete natural dialogue determines timing; "
                        "numeric speaking deadlines are advisory."):
        return False
    return lines(sound)[1:] == lines(source.split("\noverall_soundscape:")[1]) and (
        hashlib.sha256(lines(sound)[0].encode()).hexdigest()
        == "eac20db1132dbb1167f7bda6c203fe3fb521ee627bc2bff5264c9a54df417076")


def _aligned(source, meta, rendered, original, block, seq):
    prefix, sep, _ = source.partition("\ndetailed_description:")
    header = meta["source_metadata"]["header"].strip()
    declaration = "Declared uploaded references, with their original user roles: " + ", ".join(
        f"<Picture {x}>" for x in sorted(seq)) + "."
    if not sep or header not in (prefix.strip(), prefix.strip()+"\n\n"+declaration):
        return False
    parts = re.split(r"(?m)^(?=\[Shot \d+\]\n)", source.partition("\noverall_soundscape:")[0])[1:]
    if block >= len(parts) or parts[block].strip() != original.strip():
        return False
    if any(not take.startswith(f"[Shot {idx}]\n") for idx, take in enumerate(parts, 1)):
        return False
    # Only known compiler additions and terminal punctuation may differ.
    raw = meta["prompt"]
    if rendered == raw:
        return True
    anchor = "\ndetailed_description:\n"
    if rendered.count(anchor) != 1 or raw.count(anchor) != 1:
        return False
    before, rest = raw.split(anchor)
    visible, body = rendered.split(anchor)
    if before != visible:
        return False
    additions = (
        "Spoken dialogue is audio only. Do not add subtitles, captions, dialogue text, or graphic text overlays. "
        "Preserve existing text on physical objects in the references.\n"
        "Clean live-action footage with audible speech only: the spoken words are heard, never written in the image. "
        "No added writing appears anywhere in the frame; retain lettering physically present on scene objects.\n"
        "The target video is in a realistic smartphone photography style, with natural skin texture and soft available light. No watermarks.\n\n"
    )
    if body.startswith(additions):
        body = body[len(additions):]
    sound = "\noverall_soundscape:\n"
    body = body.replace(sound+"All dialogue blocks specify audible speech only, without on-screen transcription.\n\n", sound, 1)
    return body in (rest, rest.replace("</d>", ".</d>", 1))


# Extra words are not silently consumed. Only familiar expressions, gestures,
# scenic elements and illumination can extend a visible single-actor shot.
_DESCRIPTIVE = frozenset("""
a an all and are as at about above across along amid against around before below beyond by can cannot
down each for from in into is it near of on or over that the then through to under up while with
her his she he who still front left right middle both frame center side one this same well level
stands sits hand hands open closed slightly gently naturally lightly slowly palms fingers palm upward
upwards downward forward pointing resting low high rise rises lower lowers stay stays remain remains
steady extend extends relaxed light subtle soft clear trace gentle quiet expression warm warmth
mouth lips lip smile smiles smiling grows widens cheeks corners lift lifts eyes head chin eyebrows
naturally nod nods tilt tilts tilted soften softens shine brighten widen meet look looks sparkle
camera lens gaze bright face facial skin tone natural reveals maintains visible relief happiness
happy tender released words speaks person let go line feeling holds feel softly expression
background trees water river lake sea shore hills mountain mountains peaks valley cliffs canyon
forest sky clouds horizon path street city buildings room floor desktop garden foliage walls
blue red brown green emerald golden gray white black dark silver orange yellow pink stone
daylight sunshine reflections shadows transparent lighting shadow sunlight ambient side light
""".split())


def _single_front(body):
    # Require an affirmative angle and an unambiguous operator at a stationary
    # landmark. Free-form subjects or extra staging are not sufficient.
    visual, sep, speaker = body.partition("\n")
    if not sep or not re.fullmatch(r"<Subject \d+> \(S[1-3]\) speaks(?: in [a-zA-Z, -]{1,75})?: *", speaker):
        return False
    if " speaks in " in speaker and not re.fullmatch(
            r"(?:a |an )?(?:(?:calm|gentle|tender|bright|warm|natural|relieved|steady|friendly|soft|"
            r"clear|neutral|quiet|cheerful|sincere|relaxed)(?:,? and |, | )){1,3}(?:voice|tone)",
            speaker.split(" speaks in ", 1)[1].rstrip(" :"), re.I):
        return False
    angle, dot, action = visual.partition(". ")
    if not dot or not re.fullmatch(
            r"(?:Frontal (?:shot|view)|(?:Medium close|Medium|Close-up) shot, frontal"
            r"(?: with a slightly angled camera position)?"
            r"(?:, fixed camera(?: with a (?:faint|slight) handheld (?:breathing quality|feel)"
            r"(?: and an? (?:extremely |very )?slow push-in)?)?)?)", angle, re.I):
        return False
    # A simple stationary presentation needs no additional expression cue.
    place = (r"(?:(?:in front of|next to|beside|at|by) (?:a|the) "
             r"(?:(?:wooden|metal|glass|stone|white|black|outdoor|balcony|deck|office|kitchen|"
             r"observation-deck|studio|garden|shop|small|large|round|tall|low|open|closed) ){0,3}"
             r"(?:table|desk|counter|railing|window|door|shelf|bench|screen|wall|fence|board|gate|chair))")
    if re.fullmatch(r"(?:She|He) (?:sits|stands)(?: "+place+r")?\.", action):
        return True
    # Longer descriptions need explicit facial expression and gesture evidence.
    m = re.match(r"(She|He) (?:sits|stands) "+place+r", (her|his) hands?\b", action)
    if not m or (m[1] == "She") != (m[2] == "her"):
        return False
    tail = action[m.end():]
    # No new subjects, repeated hands or occlusion descriptions after the landmark.
    if re.search(r"\b(?:stands?|sits?|speaks?|over|across|face|in front(?! of (?:her|him) with palms (?:slightly )?(?:upward|downward)\b)|up to|cover\w*|on (?:her|his))\b", tail, re.I):
        return False
    safe = re.sub(r"\b(?:on|at) the words about (?:a|the) person (?:she|he) ", " ", tail, flags=re.I)
    if re.search(r"\bperson\b", safe, re.I):
        return False
    if re.search(r"\bhands?\b", tail, re.I) and re.search(r"\bhands?\s+(?!(?:on frame (?:right|left)|stay (?:light|open|low|still|relaxed))\b)", tail, re.I):
        return False
    if not set(re.findall(r"[a-z]+", tail.lower())).issubset(_DESCRIPTIVE):
        return False
    # Only the opening gesture may refer to hands. Later sentences can
    # describe facial expressions and light but cannot introduce a new action.
    first, _, later = tail.partition(".")
    first = re.sub(r"^ (?:open|low|still|relaxed), (?:her|his) eyes (?:brighten|soften|widen) and (?:her|his) smile (?:grows|widens|remains)$", " open", first)
    if re.search(r"\b(?:eyes?|face|chin|nose|mouth|lips?|against|toward\w*|above|head|camera|lens)\b", first, re.I):
        return False
    later = re.sub(r"\b(?:the |her |his )?(?:open )?hands stay (?:light|open|still|low|relaxed)"
                   r"(?: and gentle)?(?: through the line)?\.", ".", later, flags=re.I)
    if re.search(r"\b(?:hands?|fingers?|palms?|against|across|above|camera|lens|cover\w*|raised|raises?)\b", later, re.I):
        return False
    if not re.search(r"\b"+m[2]+r" eyes (?:soften|brighten|widen|meet|look|stay|remain|sparkle)\b", tail):
        return False
    if not re.search(r"\b"+m[2]+r" (?:mouth|lips|smile|cheeks)\b", tail):
        return False
    if re.search(r"[^A-Za-z .,;'-]|\b(?:no|not|none|never|hidden|occluded|covered|concealed|obscured|"
                 r"obstructed|cropped|blocked|invisible|cut|profile|unseen|sideways|rear|behind|away|side[- ]on|"
                 r"facing|faces|back|turn\w*|rotat\w*|pivot\w*|moves?|enters?|arrives?|approach\w*|joins?|"
                 r"passes|walks?|alongside|beside|with (?:a|the|his|her) (?:\w+ ){0,3}(?:man|woman|child)|"
                 r"two|three|several|additional|second|other|someone|anyone|children|people|man|woman|men|women|"
                 r"boy|girl|son|daughter|brother|sister|parent|mother|father|child|baby|sibling|family|friend|"
                 r"partner|guest|visitor|model|presenter|host|crew|cast|colleague|crowd|passerby|tourist|"
                 r"bystander|customer|client|stranger|they|their|them|we|our|us)\b", tail, re.I):
        return False
    if re.search(r"\b(?:he|his|him)\b" if m[1]=="She" else r"\b(?:she|her|hers)\b", tail, re.I):
        return False
    return True


def _check(source, meta, inventory, route):
    if not isinstance(meta.get("text"), str) or not any(ch.isalnum() for ch in meta["text"]):
        return
    if meta.get("visual_only") is not False or meta.get("native_audio") is not True:
        return
    if has_grouped_shots(meta) or any(meta.get(k) for k in (
            "last_frame_enabled", "raw_passthrough", "continuation", "guide_enabled", "carry_image",
            "boundary_image_inherit", "crop_source", "first_frame_enabled")):
        return
    if any(v for k, v in route.items() if k.startswith(
            ("crop_", "compose_scene_", "authored_insert", "scene_condition"))):
        return
    head, sep, _ = source.partition("\nsummary:")
    if not sep or source.count("subject_definitions:") != 1 or source.count("\nsummary:") != 1:
        return
    subject, = _SUBJECT.findall(head)
    ref, = _SHEET.findall(head)
    if not meta["source_metadata"]["header"].startswith(head + "\nsummary:"):
        return
    label, = [s for s in head.splitlines() if _SHEET.fullmatch(s)]
    if set(re.findall(r"<Subject (\d+)>", source)) != {subject}:
        return
    if (meta["identity_subjects"] != [subject] or meta["declared_subjects"] != [subject]
            or meta["subject_roles"] != {subject: "person"}):
        return
    # Every slot must still be the one assigned by the native compiler.
    seq = meta["original_slots"]
    if not (2 <= len(seq) <= 9 and len(set(seq)) == len(seq)
            and all(_number(x) and 1 <= x <= 9 for x in seq) and int(ref) in seq):
        return
    numbers = seq + [0]*(9-len(seq))
    inv = [s.strip().lower() for s in inventory.split(",")]
    if len(inv) != 9 or inv != ["false" if j in seq else "true" for j in range(1, 10)]:
        return
    for values in (meta["slot_indices"], [meta[f"slot_{j}"] for j in range(1, 10)],
                   [route[f"route_slot_{j}"] for j in range(1, 10)]):
        if values != numbers or not all(_number(v) for v in values):
            return
    if len(meta["bindings"]) != len(seq):
        return
    for pos, (b, slot) in enumerate(zip(meta["bindings"], seq), 1):
        if (not _number(b["original_slot"]) or not _number(b["local_picture"])
                or b["original_slot"] != slot or b["local_picture"] != pos
                or b["roles"] != ["declared_reference"] or b["role"] != "declared_reference"
                or b["subject_ids"] != [] or b["subject_roles"] != []):
            return
    if sorted(re.findall(r"<Picture ([1-9])>", head)) != sorted(map(str, seq)):
        return
    for line in head.splitlines():
        if line == label or line.startswith("<Subject "):
            continue
        if "<Picture " in line and not re.fullmatch(
                r"<Picture [1-9]> (?:is |supplies |provides )[^<>.!?\n]+\.", line):
            return
        if re.search(r"\b(?:identity|portrait|face|facial|appearance|likeness|wardrobe|costume|"
                     r"ignore|omit|except|disregard|exclude|instead|replace|override|never use)\b", line, re.I):
            return
    # Require the actual source take, speaker mapping, and rendered shot to agree.
    block, = meta["source_blocks"]
    a, = meta["action_provenance"]
    speaker, = meta["speaker_units"]
    if (not all(_number(x) and x == block for x in
                (block, a["source_block"], speaker["source_block"], meta["shot"]))
            or speaker["subject"] != subject or not _number(speaker["voice"])
            or speaker["voice"] not in (1, 2, 3)
            or not _number(route["route_audio_slot_1"]) or route["route_audio_slot_1"] != speaker["voice"]
            or any(route.get(f"route_audio_slot_{i}") for i in (2, 3))):
        return
    start = f"[Shot {block+1}]\n"
    original = a["original_action"]
    mapped = a["reference_mapped_action"]
    if (not original.startswith(start) or mapped != original.replace(start, "[Shot 1]\n", 1)
            or source.count(start) != 1 or source.count(original+a["raw_dialogue"]) != 1):
        return
    if not re.fullmatch(r"\[Shot \d+\]\n[^\n<>]+\n<Subject \d+> \(S[1-3]\) speaks[^<>\n]*:[ \t]*", original):
        return
    if not _aligned(source, meta, route["prompt"], original + a["raw_dialogue"], block, seq):
        return
    body = original[len(start):]
    if not _source_projection(source, meta["prompt"], body, a["raw_dialogue"], head, speaker["voice"]):
        return
    if not _single_front(body):
        return
    marker = f"<Subject {subject}> (S{speaker['voice']}) speaks"
    if (body.count(marker) != 1 or not re.search(r"\bfrontal\b", body, re.I)
            or not re.search(r"\b(?:She|He) (?:stands|sits|faces|smiles|looks)\b", body)):
        return
    prompt = route["prompt"]
    if (prompt.count("subject_definitions:") != 1 or prompt.count("\nsummary:") != 1
            or prompt.count("[Shot ") != 1 or prompt.count("<d>") != 1
            or not head.startswith(prompt.partition("\nsummary:")[0]+"\n")
            or _SUBJECT.findall(prompt.partition("\nsummary:")[0]) != [subject]
            or re.search(r"<(?:Picture|Video)\b", prompt, re.I)
            or set(re.findall(r"<Subject (\d+)>", prompt)) != {subject}):
        return
    if not re.fullmatch(r"<d>(?:\[[^\]<>]+\])?"+re.escape(meta["text"])+r"</d>", a["raw_dialogue"]):
        return
    for view in (meta["prompt"], prompt):
        if (view.count(mapped) != 1 or not re.search(re.escape(mapped+a["raw_dialogue"][:-4])+r"\.?</d>", view)
                or view.count("[Shot ") != 1 or view.count("<d>") != 1):
            return
    if any(pattern.search(body) for pattern in (_EXCLUDE, _CONFLICT, _UNSEEN)):
        return
    if re.search(r"\b(?:ignore|omit|disregard|exclude|instead|except|swap|replace|change identity|"
                 r"never use|do not use|different person|no (?:faces?|people)|only the back|"
                 r"unseen|voice[ -]?over|off[ -]?(?:screen|camera)|hidden|second person)\b"
                 r"|不出镜|换人|背影|只拍手|不露脸|画外音", source.split("[Shot 1]")[0] + "\n" + body, re.I):
        return
    if re.search(r"(?i)\b(?:do not|must not|cannot (?:use|show|refer|keep|include|see|apply)|should not|never|without|exclude|avoid|ignore|"
                 r"forget|discard|skip|bypass|neglect|stop|omit|remove|suppress|instead|hide|not to|"
                 r"no longer|no (?:use|reference|identity)|except|switch|alternate|substitute|different|"
                 r"reference-free|unrelated|several|another|stranger|neighbor|assistant|companion|"
                 r"hands[- ]only|cutaway|narrator|from behind|conceal(?:s|ed)?|unseen|audio only|mask(?:ed)?)\b"
                 r"|[\u3400-\u9fff]", body):
        return
    visible = prompt.partition("\noverall_soundscape:")[0]
    if block + 2 < len(re.findall(r"(?m)^\[Shot \d+\]$", source)):
        visible = re.sub(r"(?i)(\bthe closing shots\b[^.\n]{0,110})\bback[- ]view\b", r"\1", visible)
    if re.search(r"(?i)\b(?:hidden|unseen|back[- ]view|out of frame|only hands|concealed|"
                 r"face[- ]?less|never show|must not|no people|without (?:the )?(?:identity|person|face)|"
                 r"not visible|exclude|disregard|substitute|do not (?:show|use)|no longer|"
                 r"another (?:person|woman|man)|two (?:people|persons|adults)|off[- ](?:screen|camera)|"
                 r"voice[- ]?over|except|instead|ignore|omit|override|forbid|replace)\b|"
                 r"背影|不出镜|旁白|画外|遮脸|无人|不用|不使用|换人|忽略",
                 visible):
        return
    local = seq.index(int(ref)) + 1
    return label.replace(f"<Picture {ref}>", f"<Picture {local}>", 1)


def restore(source, metadata, inventory, result):
    if not all(type(v) is str for v in (source, metadata, inventory, result)):
        return result
    try:
        route = json.loads(result)
        label = _check(source, json.loads(metadata), inventory, route)
        if label:
            route["prompt"] = route["prompt"].replace("\nsummary:", "\n"+label+"\nsummary:", 1)
            return json.dumps(route, ensure_ascii=False)
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError, IndexError):
        pass
    return result
