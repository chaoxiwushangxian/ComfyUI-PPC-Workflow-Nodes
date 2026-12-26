"""Keep an explicitly unoccupied ambient closing shot separate from presenter references."""
import json
import re

from .missing_ambience_bed import _eligible, _unambiguous, _VISUAL
from .shot_group_metadata import has_grouped_shots


_STYLE = (
    "The target video is in a realistic smartphone photography style, with natural skin texture "
    "and soft available light. The video frames remain entirely clean, with NO subtitles, captions, "
    "dialogue transcription, translated text, title cards, lower thirds, speech bubbles, overlay text, "
    "or watermarks at any time."
)
_CROP = (
    "Additional an unbound reference is a literal face-detail crop of the same <Subject {}>. "
    "Compare it with the original identity images only to preserve facial features. "
    "It is not a shot, keyframe, scene, costume or camera target. Never display the reference "
    "still or face card in the video."
)
_PERSON = re.compile(
    r"(?i)\b(?:he|she|they|their|his|her|them|him|adult|child|children|cast|boy|girl|"
    r"family|man|men|woman|women|person|people|human|presenter|host|speaker|actor|model|boss|"
    r"installer|worker|owner|customer|subject|hands?|face|head|eyes?|hair|body|clothing|"
    r"crowd|portrait|someone|figures?|silhouette|passerby|visitor|reflection|shadow of)s?\b"
)
_ABSENT = re.compile(
    r"(?i)(?:(?:the )?(?:person|presenter|host|actor|subject|boss|woman|man) is not in frame"
    r"|no (?:people|persons) (?:are )?(?:visible|shown))(?=[.,;]|$)"
)
_PROTECTED = re.compile(
    r"(?i)\b(?:throughout|every shot|always|all shots|appears?|returns?|enters?|"
    r"cut back|reappears?|remains? visible|stays? visible|in the background(?! during the spoken shots))\b"
)


def _norm(s):
    return " ".join(s.split())



# A scene cut cannot remove unparsed directions. The accepted grammar
# covers complete local descriptions, not a leading framing keyword.
_LOCAL_WORDS = frozenset("""
a an the in on at to for from over under near behind front into toward of by
his her he she it they their him them and are is with as that its has have
already only very this small amount position left right back natural naturally
brisk pace slow slight slightly smoothly subtle extremely steadily stabilized
camera frontal wide full medium close waist up upper body fixed push follow
view angle framing eye level headroom foreground background wall vertical
depth panel base glass ground canopy hedge doorway door window shelf table
counter building street room park field landscape lamp garden stone place
red gold black white green brown blue yellow shirt dark light clean thick
straight short facial features brows nose bridge round face square clear
clearly readable sturdy build identity hair reference picture faces builds
outdoor clothing plain work brand marks two distinct other hand palm open
right left arm hands head index finger gaze expression weight edge edges
area surface side gesture diagonal limited range one empty letter seam seams
character characters three dimensional upper signboard sign storefront
facade installation installer installers worker workers installed display
advertisement service standards passage control scope horizontal sign
diagonal flat product box package container book cup bag clothing jacket
indication sweep surface edge lower raised motion smooth moderate gentle
backward rightward upward downward horizontal vertical shorter thin
center centre desk sitting shelf shelves chair couch wall cushion vase
bottle label bowl window store garden path tree trees wood leaves blue
brighter plants park interior exterior room building street door glass
sleeve sleeve buttons expression softly light moderate upright balance
smiling detail trim print handle cup rim wheel cabinet floor poster sign
stable stable upright aligned place part nearby individual against printed
steady illuminated power visibly visible without slowly subtly fully softly
briefly forward lens drawn waiting individual mounted physical
""".split())
_ACTOR = r"(?:(?:the )?(?:host|actor|speaker|presenter|boss|man|woman)|he|she)"
_ACTION = frozenset("""
starts raises leans lifts glances looks drops hands shows makes moves brings
sweeps rests settles hangs lowers turns smiles nods stands sits opens closes
keeps points gestures touches reaches walks standing seated tilts opens
""".split())


def _description(text, number):
    """Each entire sentence needs a known local subject, predicate and scope."""
    if re.fullmatch(r"a (?:wide|medium|close|full|establishing) shot", text):
        return True
    if re.fullmatch(r"(?:at the end of the sentence )?" + _ACTOR + r" (?:smiles|nods)", text):
        return True
    if not re.fullmatch(r"[a-z0-9<>,;' -]+", text):
        return False
    # Named local motions and timings are consumed as units. A different
    # time span, continuation clause or unbound cast direction cannot pass.
    text = re.sub(r"<picture [1-9]>", "picture", text)
    def compare(m):
        return "slightly closer" if 0 < int(m[1]) < number else m[0]
    text = re.sub(r"slightly closer than shot ([1-9]\d?)\b", compare, text)
    if re.search(r"[0-9<>]", text):
        return False
    text = text.replace("-", " ")
    first = re.match(r"^(?:during the spoken line, when the speech reaches the [a-z ]{1,52}, "
                     r"|at the (?:start of the shot|end of the sentence), )", text)
    if first:
        if not set(re.findall("[a-z]+", first[0])) <= _LOCAL_WORDS | {
                "during", "spoken", "line", "when", "speech", "reaches", "start", "shot", "end", "sentence"}:
            return False
        text = text[first.end():]
    phrases = (
        "at the end of the sentence", "to the end of the shot", "stable stop at the end",
        "slightly closer", "after completing the final alignment", "after one character is completed",
        "the next character", "when the speech reaches", "on his speech", "on her speech",
        "with no change of camera position", "no change of camera position",
        "with limited range and no waving", "no other", "are not enlarged", "is not enlarged",
        "is introduced", "all been fixed in place", "are awaiting power",
        "still awaiting individual fixing", "stays steady", "continuing their positions",
        "may naturally occlude", "then returns his gaze to the lens", "then returns her gaze to the lens",
        "returns to the lens", "returns from the letter edge", "returns in front of",
        "returns the hand in front of", "referenced by picture", "continue from picture",
        "holds a three dimensional character upright", "presses it into place",
        "they turn to", "while the other", "then", "is fixed", "position is fixed",
        "was fixed", "is drawn back", "is framed", "medium shot", "full shot", "wide shot", "close shot",
    )
    # Restrict the kinds of statements, including after semicolons. In
    # particular an actor staying "on camera" has no local end boundary.
    if not (re.match(_ACTOR + r" (?:starts |is framed in |remains in (?:a |an |the near foreground))", text)
            or (first and re.match(_ACTOR + r" (?:raises|leans|lifts|looks|moves|smiles|nods|gestures|points|turns)\b", text))
            or re.match(r"(?:his|her) (?:identity|expression|gaze|palm|hand|arm|right hand|left hand)\b", text)
            or re.match(r"the camera (?:position )?is fixed\b", text)
            or re.match(r"two (?:workers|installers) with distinct faces and builds (?:are visible in the background in|remain in plain)\b", text)
            or re.match(r"(?:the |no other |on the )(?:[a-z]+ ){0,3}(?:background|wall|surface|panel|characters|counter|"
                        r"table|door|shelf|window|facade|product|package|advertisement|building|street)\b", text)):
        return False
    if re.search(r"\b(?:on camera|in view|in frame|on screen|in sight|on display|stays? in|"
                 r"visible (?!in the background in )|remains? (?!in (?:a |an |plain |the near foreground)))\b", text):
        return False
    # No statement may introduce another actor as an unparsed subordinate
    # clause, even when the sentence begins with an allowed camera cue.
    text = re.sub(r"^" + _ACTOR + r" ", "", text)
    for phrase in phrases:
        text = re.sub(r"\b" + phrase + r"\b", " ", text)
    text = re.sub(r"\bremains? in (?:a |an |plain |the near foreground)", " ", text)
    return set(re.findall(r"[a-z]+", text)) <= _LOCAL_WORDS | _ACTION | {"s", "line"}


def _spoken_shot(previous, number, actor):
    parts = re.fullmatch(r"(?s)([^<>]*(?:<(?:Subject|Picture) [1-9]\d?>[^<>]*)*)<d>[^<>]+</d>([^<>]*)", previous)
    if not parts:
        return False
    suffix = _norm(parts[2]).lower().lstrip(".!?").strip()
    if suffix and not re.fullmatch(r"a (?:wide|medium|close) shot\.|at the end of the sentence "
                                   r"(?:she|he|the presenter) (?:smiles|nods)\.", suffix):
        return False
    text = _norm(parts[1]).lower()
    speaker = re.search(
        r"(?:^|(?<=[.!?]) )<subject " + re.escape(actor) + r"> (?:"
        r"(?:at|in) <picture [1-9]> (?:says|speaks)|"
        r"\(s[1-9]\) speaks, pace: (?:brisk|normal|slow|steady):|(?:says|speaks):?)$", text)
    if not speaker:
        return False
    prefix = text[:speaker.start()].strip()
    if not prefix:
        return True
    if not prefix.endswith("."):
        return False
    return all(_description(line, number) for line in re.split(r"\.\s+", prefix[:-1]))


def _filter(source, live, plan):
    if not _eligible(source, live) or not isinstance(plan, str) or len(plan) > 500000:
        return
    m = json.loads(live, object_pairs_hook=_unambiguous)
    before = json.loads(plan, object_pairs_hook=_unambiguous)
    if not isinstance(before, dict) or has_grouped_shots(m) or not m.get("prompt"):
        return
    if any(m.get(k) for k in ("carry_image", "boundary_image_inherit", "last_frame_enabled",
                             "authored_insert_windows", "first_frame_enabled")):
        return
    if type(before.get("crop_used")) is not bool:
        return
    bindings = m["bindings"]
    if len(bindings) != 2:
        return
    actor, scene = sorted(bindings, key=lambda b: b.get("role") != "speaker_identity")
    if (actor["role"] != "speaker_identity" or actor["roles"] != ["speaker_identity"]
            or actor["subject_roles"] != ["person"] or len(actor["subject_ids"]) != 1
            or actor["subject_ids"] != m["identity_subjects"] or m["identity_subjects"] != m["declared_subjects"]
            or scene["role"] != "declared_reference" or scene["roles"] != ["declared_reference"]
            or scene["subject_ids"] or scene["subject_roles"]):
        return
    uid = actor["subject_ids"][0]
    if not re.fullmatch(r"[1-9]\d?", uid) or m["subject_roles"] != {uid: "person"}:
        return
    if m.get("crop_source") and (m.get("crop_is_suggestion_only") is not True
                                 or type(m["crop_source"]) is not int
                                 or m["crop_source"] != actor["original_slot"]):
        return
    for i in range(1, 10):
        slot = before[f"route_slot_{i}"]
        if type(slot) is not int or slot != m[f"slot_{i}"]:
            return
        if before[f"crop_{i}"] is not False or before[f"compose_scene_{i}"] is not False:
            return
    if any(type(before[k]) is not int or before[k] != 0 for k in ("authored_insert_slot", "scene_condition_slot")):
        return
    if before["authored_insert_enabled"] is not False or before["authored_insert_needs_labels"] is not False:
        return
    if before["reference_audio_route_v1"].get("applied") is not False:
        return
    voices = [before[f"route_audio_slot_{i}"] for i in range(1, 4)]
    if any(type(v) is not int or not 0 <= v <= 3 for v in voices) or any(voices[1:]):
        return

    # Compare both the source and the selected plan. Do not silently discard
    # extra instructions introduced after the segment compiler ran.
    keep = f"<Picture {scene['original_slot']}>"
    local = f"<Picture {scene['local_picture']}>"
    who = f"<Picture {actor['original_slot']}>"
    parts = re.split(r"(?im)^\[shot \d+\]", source.partition("overall_soundscape:")[0])
    header, body = parts[0], parts[-1].strip()
    if not all(_spoken_shot(text, n, uid) for n, text in enumerate(parts[1:-1], 1)):
        return
    if not _ABSENT.search(_norm(body)) or set(re.findall(r"<Picture \d>", body)) != {keep}:
        return
    rest = _ABSENT.sub("", _norm(body))
    rest = re.sub(r"(?i)\bno new people are introduced\b|\bno human (?:action|movement)(?: or expression)? (?:is|are) (?:staged|shown)\b", "", rest)
    if _PERSON.search(re.sub(r"(?i)\beye[ -]level\b", "", rest)) or _PROTECTED.search(body):
        return
    if re.search(r"(?i)\b(?:not|never|avoid|without)\s+(?:the\s+)?(?:no|not)\b", _norm(body)):
        return
    if _PROTECTED.search(re.sub(r"(?i)\btext appears?\b", "text", _norm(header))):
        return
    declarations, sep, remainder = header.partition("summary:")
    if not sep or not declarations.strip().startswith("subject_definitions:"):
        return
    lines = [line.strip() for line in declarations.splitlines() if line.strip()]
    owners = [line for line in lines if line.startswith(f"<Subject {uid}> is ")]
    settings = [line for line in lines if line.startswith(keep + " is ")]
    if (len(owners) != 1 or len(settings) != 1 or who not in owners[0] or keep in owners[0]
            or "identity" not in owners[0].lower() or _PERSON.search(settings[0])
            or not re.search(r"(?i)\b(?:setting|location|scene|environment|background|facade|landscape|room|view)\b", settings[0])
            or re.findall(r"<Picture \d>", settings[0]) != [keep]):
        return
    # A location reference is a single visual declaration, never a list of
    # additional staging instructions. Check its nouns even after a comma.
    place = settings[0].removeprefix(keep + " is ").strip()
    if not re.fullmatch(r"[A-Za-z][a-zA-Z, -]*\.", place):
        return
    words = set(re.findall("[a-z]+", place.lower()))
    if not words <= (_VISUAL | {"uploaded", "setting", "location", "environment", "scene"}):
        return
    if words & {"present", "seated", "standing", "stands", "sits", "visible", "shows", "holds",
                "person", "people", "actor", "model", "worker", "subject", "hands", "head", "body"}:
        return
    # Each discarded line must be a role profile. Unknown sentences, even
    # after a valid identity or voice sentence, may specify other people.
    profile = re.compile(
        r"(?i)<Subject [1-9]\d?> is (?:the |a |an )?(?:on-camera )?(?:host|actor|boss|woman|man|presenter|speaker|person), "
        r"with identity(?:, facial features, and build)? (?:referenced by|from) <Picture [1-9]>\."
    )
    intro, *more = re.split(r"(?<=[.!?])\s+", owners[0])
    if not profile.fullmatch(intro):
        return
    for phrase in more:
        if re.fullmatch(r"(?i)(?:he|she) speaks with a (?:native )?(?:(?:mandarin |cantonese )?chinese|english|"
                        r"spanish|french|japanese|german) (?:male|female) voice, directly on camera\.", phrase):
            continue
        if re.fullmatch(r"(?i)the (?:indoor |outdoor |bookshelf |room )*background, (?:black |dark |white )?(?:suit|shirt|jacket), and (?:tie|scarf) from <Picture [1-9]> are not carried over\.", phrase):
            continue
        if re.fullmatch(r"(?i)(?:he|she) (?:has|wears) [a-z, -]+\.", phrase) and set(
                re.findall("[a-z]+", phrase.lower())) <= set("""
                    he she has wears short long hair a square round face thick brows straight nose bridge
                    clean and sturdy build the user specified white shirt dark light black brown eyes glasses
                    jacket red yellow blue cotton trousers tall grey gray facial features slim plain
                """.split()):
            continue
        return
    for line in lines[1:]:
        if line in (owners[0], settings[0]):
            continue
        if not re.fullmatch(r"<Subject [1-9]\d?> is the (?:first|second|third) [a-z]+, a newly added "
                            r"visual role with no reference image; (?:he|she) has a face and build distinct "
                            r"from <Subject [1-9]\d?>, wears plain (?:outdoor |indoor )?work clothing, "
                            r"has no added brand marks, and has no dialogue\.", line):
            return
    # The excluded role must refer to the bound person, not a bystander.
    mention = re.search(r"(?i)\b(person|presenter|host|actor|subject|boss|woman|man) is not in frame\b", _norm(body))
    if mention and not re.search(r"(?i)\b" + mention[1] + r"\b", owners[0].partition(".")[0]):
        return
    if any(not re.match(r"<(?:Subject [1-9]\d?|Picture [1-9])> is ", line) for line in lines[1:]):
        return
    if any(re.search(r"(?i)\b(?:last|final|closing|end|shot \d+)\b", line) for line in lines[1:]):
        return
    if any(re.search(r"(?i)\b(?:visible|standing|present|stands?|sits?|foreground|seated|walking|walks?|behind|returns?|alongside|next to|with (?:the|a) (?:man|woman|person))\b", line)
           for line in lines[1:] if line != settings[0]):
        return
    if any(t in remainder for t in ("<Subject ", "<Audio ", "<Video ")):
        return
    if re.search(r"(?i)\b(?:actor|host|presenter|woman|man|boss|person|people|worker|girl|boy|child|adult|model)s?\b", settings[0]):
        return
    # Do not erase a cast direction for a specific time or an unscoped
    # person in a summary. Accept prior-shot character descriptions only.
    summary, _, rules = remainder.partition("retention_analysis:")
    # Unattributed prose may hide another actor. Accept visual descriptions
    # only from a bounded set of camera, place, and appearance terms.
    if not summary.isascii():
        return
    visual_words = set("""
        a an the with of at and is in on full wide simple still static clean close
        dark light setting room park building street city scene visual view background
        natural outdoor indoor vertical horizontal realistic studio commercial framing
        camera sharp soft crisp color high end contrast lens detailed image texture
        construction site transparent imaging moderate tech grade even daylight premium
        oral presentation pace brisk forward moving no intercut advertisements for
        other composition daylight bright neutral realistic style cinematic
        photograph photography portrait location frame shot closeup establishing
        stationary fixed stable macro product landscape
    """.split())
    for sentence in re.split(r"(?<=[.!?;])\s+", _norm(summary)):
        if not _PERSON.search(sentence):
            subjectless = re.sub(r"(?i)\b(?:shops?|stores?|facades?|shopfronts?|streets?|parks?|buildings?)\b", "", sentence)
            if not set(re.findall(r"[a-z]+", subjectless.lower())) <= visual_words:
                return
            continue
        # Restrict both sides of the time span. A final reveal must
        # explicitly describe a place or an object, never an unknown noun.
        match = re.fullmatch(
            r"(?i)(?:the (?:host|speaker|presenter|boss|actor|man|woman) (?:is|appears) in the "
            r"|(?:the sequence stays on the (?:installation|display|product|(?:signboard|product) installation) "
            r"at the " + re.escape(keep) + r" (?:storefront|location|room|building), )?"
            r"with the (?:host|speaker|presenter|boss|actor|man|woman) in "
            r"(?:waist-up |frontal )?(?:medium|wide|close)(?: and close)? shots for the )"
            r"first (one|two|three|four|five|six|seven|eight|nine|[1-9][0-9]?) shots?"
            r"(?: and a final (?:full-front |wide |full |static |close |fixed )?"
            r"(?:(?:storefront|facade|building|product|room|scene|setting|landscape|object) reveal"
            r"(?: of the (?:illuminated |three-dimensional |large |small )*"
            r"(?:characters|product|building|room|scene|setting))?"
            r"|reveal of the (?:product|building|room|scene|setting)))?[.;]?", sentence)
        if match:
            n = match[1].lower()
            count = int(n) if n.isdecimal() else "zero one two three four five six seven eight nine".split().index(n)
            if not 1 <= count <= m["shot"]:
                return
        elif not re.fullmatch(r"(?i)(?:(?:the |two |one )?(?:visually distinct )?"
                              r"(?:installers?|workers?|presenters?|speakers?|hosts?) "
                              r"(?:remain|remains|stand|stands|stay|stays) in the background "
                              r"during the spoken shots\.)", sentence):
            return
    physical = (_VISUAL - {"standing", "sits", "stands", "person", "people", "human", "presenter",
                           "model", "actor", "worker", "owner", "boss", "subject", "sitting"}) | set("""
        s no not case remain remains source unchanged enlarged scale depth only additional brand provided user
        prices marks names price stickers appear claims qualifications construction introduced
        free readable overlays subtitles cards ui watermarks retain specified signs labels garment
        prints store their original physical locations existing identity real background title
    """.split())
    # Project out only role continuity, never a visible copy of an
    # identity reference (for example a framed photograph or a poster).
    role = re.search(r"(?i)\b(host|actor|boss|woman|man|presenter|speaker|person), with identity", intro)
    if not role or not rules.isascii():
        return
    identity = re.compile(
        r"(?i)the " + re.escape(role[1]) + r"'s identity"
        r"(?:, (?:and )?(?:(?:short|long|black|brown|dark) hair|(?:square-round|round|oval) face|"
        r"(?:thick|thin) brows|straight nose bridge|(?:clean )?facial features|(?:sturdy|slim) build|"
        r"the (?:user-specified )?(?:white|dark|black|red|blue) (?:shirt|jacket))){0,12}"
        r" (?:remain|remains) consistent and (?:is|are) referenced by " + re.escape(who) + r"\.")
    cleaned = []
    for sentence in re.split(r"(?<=[.!?])\s+", _norm(rules.replace("detailed_description:", ""))):
        if not sentence:
            continue
        if re.search(r"(?i)\b(?:final|last|closing|end|present|shots?|also|across|throughout|visible|behind|walk\w*|foreground person)\b", sentence):
            return
        if _PERSON.search(sentence.replace("their original physical locations", "")) or who in sentence:
            if identity.fullmatch(sentence):
                continue
            if re.fullmatch(r"(?i)(?:the )?(two|three) (?:installers|workers|assistants) remain \1 distinct people with "
                            r"different faces and builds(?:, in plain (?:outdoor |indoor )?work clothing"
                            r"(?: without added brand marks)?)?\.", sentence):
                continue
            return
        if re.fullmatch(r"(?i)(?:no (?:uploaded |reference )?audio(?: recording)? is (?:used|included)"
                        r"(?: or interpreted)?(?: for (?:voice|ambience|source sound)"
                        r"(?:(?:,? (?:or )?)(?:voice|ambience|source sound)){0,3})?"
                        r"|all assigned spoken language is heard only, never rendered as new readable graphic text in the image)\.", sentence):
            continue
        if (any(t != keep for t in re.findall(r"<Picture \d>", sentence))
                or not set(re.findall(r"[a-z]+", sentence.lower())) <= physical):
            return
        cleaned.append(sentence)
    if any("<Subject " in line or who in line for line in cleaned):
        return
    setting = f"Render this shot in the setting shown in {local}. Use the setting as environment reference."
    added = {_CROP.format(uid), setting, _STYLE}
    original = _norm(m["prompt"])
    routed = before["prompt"]
    stripped = []
    for line in routed.splitlines():
        if line.strip() in added:
            added.remove(line.strip())
        else:
            stripped.append(line)
    if _norm("\n".join(stripped)) != original:
        return
    if owners[0].replace(who, f"<Picture {actor['local_picture']}>") not in m["prompt"]:
        return
    if settings[0].replace(keep, local) not in m["prompt"]:
        return
    # Keep original staging, camera, timing and physical appearance. Use a
    # single local label for the sole scene reference, irrespective of slot.
    output = [
        "subject_definitions:", settings[0], "summary:",
        "One continuous view of the established location. Preserve the complete framing and duration.",
        "retention_analysis:", *cleaned, "detailed_description:", "[Shot 1]", body,
    ]
    if _STYLE not in added:
        output.append(_STYLE)
    output.extend(["overall_soundscape:", "This authored visual interval has no dialogue. "
                   "Preserve requested ambience without inventing speech.", m["source_metadata"]["tail"].strip()])
    before["prompt"] = "\n".join(output).replace(keep, "<Picture 1>")
    for i in range(1, 10):
        before[f"route_slot_{i}"] = scene["original_slot"] if i == 1 else 0
    for i in range(1, 4):
        before[f"route_audio_slot_{i}"] = 0
    before["crop_used"] = False
    return json.dumps(before, ensure_ascii=False)


class PPCUnoccupiedScenePlan:
    CATEGORY = "PPC/Shot isolation"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "BOOLEAN")
    RETURN_NAMES = ("plan", "isolated")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("STRING", {"forceInput": True}),
            "source": ("STRING", {"forceInput": True}),
            "live": ("STRING", {"forceInput": True}),
            "enabled": ("BOOLEAN", {"default": False}),
        }}

    def run(self, plan, source, live, enabled=False):
        if enabled is True:
            try:
                result = _filter(source, live, plan)
                if result:
                    return result, True
            except (TypeError, ValueError, KeyError, AttributeError, IndexError, RecursionError, OverflowError):
                pass
        return plan, False


NODE_CLASS_MAPPINGS = {"PPCUnoccupiedScenePlan": PPCUnoccupiedScenePlan}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCUnoccupiedScenePlan": "PPC Unoccupied Scene Plan"}
