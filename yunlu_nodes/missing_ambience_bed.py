"""Fill a missing quiet location bed in an isolated closing shot before concatenation."""

import json
import re

import numpy as np
import torch


_SOUND = re.compile(
    r"(?:low|soft|quiet),?\s+non-?verbal\s+(?:location\s+|room\s+)?ambience"
    r"(?:\s+only|,?\s+(?:kept\s+)?beneath\s+(?:the\s+)?(?:assigned\s+)?dialogue)?"
    r"(?:[.,]?\s+(?:with\s+)?no\s+(?:intelligible\s+or\s+)?(?:speech-like\s+)?"
    r"background voices)?\.?\s+non_diegetic_music:\s*(?:none|n/a)\.?",
    re.I,
)
_BLOCK = re.compile(
    r"(?i)<(?:audio|video)\b|[\u4e00-\u9fff]|\b(?:mute\w*|silently|silent|silence|"
    r"volume|soundtrack|hiss\w*|decibels?|level zero|zero level|no background|"
    r"tick\w*|chime\w*|tock\w*|drum\w*|tap(?:s|ping)?|ringtones?|engines?|"
    r"percussion|rumble\w*|rumbles?|echo\w*|breathing|muffled|pings?|tunes?|"
    r"noises?|quiet\w*|zero[- ]level|deafening|no\s+(?:bed|track|atmosphere)|"
    r"whoosh\w*|waves?|honks?|horns?|siren\w*|rattle\w*|whistl\w*|beep\w*|"
    r"voice note|ding\w*|bark\w*|tweet\w*|chatter\w*|murmur\w*|drips?|"
    r"unvoiced|gasp\w*|cough\w*|clatter\w*|slam\w*|crash\w*|thud\w*|"
    r"no\s+(?:ambience|ambient)|noiseless|soundless|sfx|music\w*|score|"
    r"record\w*|foley|audio|sounds?|room tone|fade out|without sound|no (?:extra|added|background) (?:tracks?|layers?|beds?|noise|atmosphere)|ambien\w*|"
    r"voice[- ]?over|narrat\w*|off[- ]?screen voice|whisper\w*|"
    r"knock\w*|clink\w*|bell\w*|rain|thunder|wind|chirp\w*|footsteps?|"
    r"hum(?:s|ming)?|breath\w*|sigh\w*|clap\w*|applause|chant\w*|"
    r"singing|shout\w*|click\w*|buzz\w*|splash\w*|rustl\w*|audible|hear)\b"
)


# A visual keyword does not license an arbitrary sentence. Accept a closed
# vocabulary of composition, appearance and spatial relations. Unknown nouns,
# instructions, scripts or punctuation leave the existing mix untouched.
_VISUAL = frozenset("""
a an the all and or as at by this of on under in from for with inside within so
is are has have be keeps stays stay remains remain shown appears appear looks
only exactly clearly fully entirely partly slightly gently directly same original
view camera shot lens angle wide medium close up detail still static composition
frame framed framing fixed stable steady locked frontal front side back full
complete whole eye level high low overhead top bottom upper lower left right
environment foreground background center centered middle above below behind between near
far across along edge corner depth focus soft sharp vertical horizontal portrait
landscape macro long closeup straight natural subtle shallow visible seen
light lights lighting daylight daytime night evening sky sun sunlight shade
shadows shadow lit warm cool bright dark pale neutral red yellow orange
green blue black purple gold silver brown grey gray white pink beige cream
color colours colors colour reflected reflection reflections surface texture
illuminated darkened washed powered off existing installed three dimensional
picture reference referenced identity physical real image photo detail details
person people human woman man presenter actor subject host owner boss worker
hands hand face head body action expression clothing eyes hair standing seated
floor ceiling wall walls room desk table shelf window door path park tree trees
leaf leaves flower flowers field garden hedge grass rock rocks river mountain
hills lake water ground horizon clouds cloud pavement road lane street building
outdoor plaza bridge canopy skyline landscape facade storefront entrance shop
sign signs poster board banner panel side strip base glass roller shutter metal
wood stone plastic paper counter fabric tile chair air conditioner unit plant
parking area neighboring bicycle car scooter streetlight display screen label
letter letters lettering characters text logo read readable printed subtitle
advertisement advertising graphic design product package packaging jar container
item bottle box bowl cup handle bag pouch object objects food fruit plate book
small large narrow round square shape thin solid clear transparent smooth line
lines size height position placement alignment shadowed colored detailed shape
presented visible aligned focus blurred arranged kept stands rests sits visible
""".split())
_NEGATIVE = re.compile(
    r"(?:no (?:push|pull|pan|tilt|zoom|camera movement)"
    r"|(?:push|pull|pan|tilt|zoom|or tilt|or zoom)"
    r"|no (?:new |other )?(?:people|persons|characters|objects|signs?|"
    r"(?:(?:shop|storefront|product|outdoor|printed) )?advertisements?)(?: (?:is|are) (?:introduced|shown|visible))?"
    r"|no human (?:action|movement)(?: or expression)? (?:is|are) (?:staged|shown)"
    r"|(?:the )?(?:person|presenter|host|actor|subject|boss|woman|man) is not in frame"
    r"|are not presented as advertising)"
)
_TIMING = re.compile(r"(?:(?:this |the )?shot has )?no dialogue")
_HOLD = re.compile(r"hold for (?:\d{1,2}(?:\.\d{1,3})?) seconds?")


def _visual_tail(text, slot):
    text = text.replace("<Picture " + slot + ">", "picture").lower()
    if re.search(r"[^a-z0-9\s,;.\-]", text):
        return False
    parts = re.split(r"[,;\r\n]+|(?<!\d)\.|\.(?!\d)", text)
    timing = 0
    visual = False
    no_pan = False
    for part in parts:
        part = " ".join(part.replace("-", " ").split()).removeprefix("and ")
        if not part:
            continue
        if _TIMING.fullmatch(part):
            timing += 1
            continue
        if _HOLD.fullmatch(part) and timing == 1:
            continue
        # Treat conjunctions as clause boundaries too. A negative camera
        # direction cannot license a trailing sound or relocation request.
        for phrase in re.split(r"\s+(?:and|with(?=\s+no\b))\s+", part):
            if _NEGATIVE.fullmatch(phrase):
                if phrase.startswith("no "):
                    no_pan = phrase in ("no pan", "no push", "no tilt", "no pull", "no zoom")
                elif re.fullmatch(r"(?:or )?(?:push|pull|pan|tilt|zoom)", phrase) and not no_pan:
                    return False
                continue
            no_pan = False
            if phrase.startswith(("only ", "just ", "without ", "no ")):
                return False
            if not set(phrase.split()).issubset(_VISUAL):
                return False
            if "picture" in phrase.split():
                visual = True
    return timing == 1 and visual


def _unambiguous(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("Duplicate segment field")
    return result


_HEADER_WORDS = _VISUAL | frozenset("""
added additional girl boy kitchen bedroom studio bathroom dining hall library adults advertisements analysis away bookshelf brand brisk brows build
builder builds cards carried case ceramic child cinematic claims clean commercial
consistent construction contrast cotton crisp customer day definitions description
different dishes distinct documentary dress during edges editorial employee end enlarged
even faces facial facing family features final first format forward free furniture
garment glasses grade handheld he her his holds illustration imaging indoor information
installation installer installers intercut introduced its jacket keep key labels last
leather location locations look looking market marks material materials matte minimal
model moderate movement moving names never new newly no nose not oral other over
overlays pace palette pants photographic photography plain premium present presentation
price prices prints products provided qualifications realistic references rendered
retail retain retention reveal role roles s salesperson scale scenery second sequence
setting she shirt shopfronts shopping short shots show signboard simple site sizes skin
skirt smiling source sourced specified stickers store stores sturdy style subtitles suit
summary tabletop tech textile their them they thick third tie title toward tracking
tripod trousers turns two ui unchanged uploaded used user visual visually waist walks
watermarks wear wears without word words work
""".split())


def _visual_header(text):
    """Accept a voice profile only inside its role declaration or spoken shots."""
    speaker = (
        r"(?:he|she|they|the (?:host|presenter|speaker)) speaks? with a "
        r"(?:native )?(?:(?:mandarin |cantonese )?chinese|english|spanish|french|japanese|german) "
        r"(?:male|female) voice, directly on camera\."
    )
    words = []
    in_roles = False
    for section in re.split(
        r"(?m)^(subject_definitions:|summary:|retention_analysis:|detailed_description:)[ \t]*\r?$",
        text.lower(),
    ):
        if section in ("subject_definitions:", "summary:", "retention_analysis:", "detailed_description:"):
            in_roles = section == "subject_definitions:"
            continue
        section = " ".join(section.split())
        role = False
        for sentence in re.split(r"(?<=[.!?])\s+", section):
            if re.match(r"<(?:subject|picture) ", sentence):
                role = bool(in_roles and re.match(r"<subject [1-9]\d?> is ", sentence))
            if re.fullmatch(r"during the spoken shots,? " + speaker, sentence):
                continue
            if role and re.fullmatch(speaker, sentence):
                continue
            if re.search(r"\b(?:shots?|scenes?|last|final|first|next|closing|end|only|after|before)\b", sentence):
                role = False
            if re.fullmatch(
                r"no (?:uploaded |reference )?audio(?: recording)? is (?:used|included)"
                r"(?: or interpreted)?(?: for (?:voice|ambience|source sound)"
                r"(?:(?:,? (?:or )?)(?:voice|ambience|source sound)){0,3})?\."
                r"|all assigned spoken language is heard only, never rendered as new readable "
                r"graphic text in the image\."
                r"|(?:the (?:person|presenter|host)|he|she) never (?:sings|speaks|talks)\.",
                sentence,
            ):
                continue
            visual = re.sub(r"\b(?:during the spoken shots|has no dialogue)\.$", ".", sentence)
            if re.search(r"[^a-z0-9_\s<>,;:.'()\-/]", visual):
                return False
            words.extend(re.findall(r"[a-z]+", visual))
    return set(words) <= _HEADER_WORDS


def _compiled_matches(q, original_header, body, sound):
    """Compare an actual closing-shot record before adding any location sound."""
    if not _visual_header(original_header):
        return False
    meta = q["source_metadata"]
    if "prompt" not in q:
        # Legacy minimal records contain no compiled prompt or routing data.
        return ("header" not in meta and not any(k in q for k in (
            "original_slots", "slot_indices", "bindings", "model_frames", "output_start",
        )) and not any(k.startswith("slot_") for k in q))

    prompt = q["prompt"]
    header = meta.get("header", "")
    if (not isinstance(prompt, str) or not prompt.strip() or not isinstance(header, str)
            or not 1 <= len(prompt) <= 131072):
        return False
    slots = q.get("original_slots")
    if (type(slots) is not list or not 1 <= len(slots) <= 9
            or any(type(s) is not int or not 1 <= s <= 9 for s in slots)
            or len(set(slots)) != len(slots)):
        return False
    order = slots + [0] * (9 - len(slots))
    indices = q.get("slot_indices")
    if (indices != order or any(type(s) is not int for s in indices)
            or any(type(q.get(f"slot_{i}")) is not int or q[f"slot_{i}"] != s
                   for i, s in enumerate(order, 1))):
        return False
    bindings = q.get("bindings")
    if type(bindings) is not list or len(bindings) != len(slots):
        return False
    for i, item in enumerate(bindings, 1):
        if (type(item) is not dict or type(item.get("local_picture")) is not int
                or type(item.get("original_slot")) is not int
                or item["local_picture"] != i or item["original_slot"] != slots[i - 1]):
            return False

    def norm(text):
        return " ".join(text.split())

    label = r"<Picture ([1-9])>"
    if (any(int(s) not in slots for s in re.findall(label, body))
            or any(int(s) > len(slots) for s in re.findall(label, prompt))
            or re.search(r"(?i)<(?:picture|audio|video|d)\b", re.sub(label, "", prompt))):
        return False
    restored = re.sub(label, lambda m: f"<Picture {slots[int(m[1]) - 1]}>", prompt)
    shots = re.split(r"(?m)^\[Shot 1\][ \t]*\r?$", restored)
    if len(shots) != 2 or restored.count("overall_soundscape:") != 1 or "\x00" in prompt or "\x00" in header:
        return False
    visual, _, mix = shots[1].partition("overall_soundscape:")
    timing = (
        "Perform each described action with its adjacent exact spoken line, preserving authored "
        "silent holds and emotional pauses. The complete natural dialogue determines timing; "
        "numeric speaking deadlines are advisory."
    )
    ambient = (
        "This authored visual interval has no dialogue. "
        "Preserve requested ambience without inventing speech."
    )
    if (norm(visual) not in (norm(body), norm(body + " " + timing))
            or norm(mix) not in (norm(sound), norm(ambient + " " + sound))):
        return False

    # Only whole original statements in their original order can survive
    # projection. Strip the compiler's exact, optional boilerplate once.
    identity = (
        "Do not insert reference stills or detail cards as shots. The first frame already "
        "shows the current described location and physical state. Preserve the same person, "
        "facial proportions, age, hair, clothing and accessories. Compare all references "
        "assigned to each identity together. Scene references supply scenery only. "
        "Maintain continuous motion within each authored take."
    )
    repeated = "One continuous shot, already established from the first frame. " + norm(body)
    declared = (r"Declared uploaded references, with their original user roles: "
                r"(<Picture [1-9]>(?:, <Picture [1-9]>){0,8})\.")

    def statements(text):
        # A line wrap can separate a negation from its object. Only true
        # sentence boundaries and complete field labels delimit assertions.
        text = re.sub(
            r"(?m)^(subject_definitions|summary|retention_analysis|detailed_description):[ \t]*\r?$",
            r"\000\1:.\000", text,
        )
        owner = None
        heading = None
        for phrase in re.split(r"\x00|(?<=[.!?])\s+", text):
            statement = norm(phrase)
            if not statement:
                continue
            if statement in (
                "subject_definitions:.", "summary:.", "retention_analysis:.", "detailed_description:."
            ):
                heading, owner = statement, None
            elif re.match(r"(?i)<(?:subject|picture) ", statement):
                owner = None
                if heading == "subject_definitions:." and re.match(r"(?i)<subject [1-9]\d?> is ", statement):
                    owner = statement
            # A voice description is scoped to the complete original role,
            # never to an adjacent role exposed by deleting declarations.
            profile = re.match(r"(?i)(?:he|she|they|the (?:host|presenter|speaker)) speaks? with ", statement)
            yield statement, (heading, owner) if profile else None

    def matches(text, compiled):
        if compiled:
            for known in (repeated, identity):
                literal = r"\s+".join(map(re.escape, known.split()))
                text = re.sub(r"(?m)(?<!\S)" + literal + r"(?!\S)", "\n", text, count=1)
        source = iter(statements(original_header))
        seen = False
        for statement, scope in statements(text):
            if scope is not None and (scope[0] != "subject_definitions:." or not scope[1]):
                return False
            refs = re.fullmatch(declared, statement)
            if refs and not seen:
                pictures = [int(i) for i in re.findall(label, refs[1])]
                if len(pictures) != len(set(pictures)) or any(i not in slots for i in pictures):
                    return False
                seen = True
            elif (statement, scope) not in source:
                return False
        return True

    return matches(header, False) and matches(shots[0], True)


def _eligible(source, segment):
    if not isinstance(source, str) or not 1 <= len(source) <= 65536:
        return False
    if not isinstance(segment, str) or not 1 <= len(segment) <= 500000:
        return False
    try:
        q = json.loads(segment, object_pairs_hook=_unambiguous)
    except (ValueError, RecursionError):
        return False
    if not isinstance(q, dict) or q.get("visual_only") is not True or q.get("native_audio") is not True:
        return False
    if q.get("text") != "" or q.get("speaker_units") != [] or q.get("source_blocks") != []:
        return False
    if any(q.get(k) for k in (
        "guide_enabled", "continuation", "raw_passthrough", "action_provenance",
        "internal_split_origin", "local_cut_frames", "first_frame_enabled", "last_frame_enabled",
    )):
        return False
    if source.count("overall_soundscape:") != 1 or source.count("non_diegetic_music:") != 1:
        return False
    script, _, sound = source.partition("overall_soundscape:")
    meta = q.get("source_metadata")
    if not _SOUND.fullmatch(sound.strip()) or not isinstance(meta, dict) or meta.get("tail") != sound:
        return False
    shots = re.split(r"(?im)^\[shot (\d{1,3})\]", script)
    count = len(shots) // 2
    if len(re.findall(r"(?i)\[shot\b", script)) != count or count < 2 or shots[1::2] != list(map(str, range(1, count + 1))):
        return False
    if any(type(q.get(k)) is not int or q[k] != count - 1 for k in ("shot", "segment_index")):
        return False
    previous, tail = shots[-3], shots[-1]
    if not re.search(r"(?i)<d>[^<>]+</d>", previous) or not re.search(r"(?i)\bno dialogue\b", tail):
        return False
    if re.search(r"(?i)<(?:d|subject)\b|\b(?:except|until|unless|speaks?|talk\w*|voices?|vocal\w*|says?|speech|laugh\w*|dialogue)\b", re.sub(r"(?i)\bno dialogue\b", "", tail)):
        return False
    slots = set(re.findall(r"<Picture ([1-9])>", tail))
    if len(slots) != 1 or not slots.issubset(re.findall(r"<Picture ([1-9])>", previous)):
        return False
    if re.search(r"(?i)\b(?:aside|however|later|only for|only at|yet|at first|initially|followed by|murmur\w*|gasp\w*|exclaim\w*|giggl\w*)\b", tail):
        return False
    if not re.search(r"(?i)\bno dialogue(?:[.,;!\r\n]|\s*$)", tail):
        return False
    # A reused picture is not proof of a continuous location. A relocation
    # instruction or competing sound request takes precedence over metadata.
    if re.search(
        r"(?i)\b(?:different|another|elsewhere|other (?:room|location|site|scene)|"
        r"(?:new|next|second|other|unrelated|separate|alternate)\s+(?:\w+\s+){0,2}"
        r"(?:room|city|site|location|setting|scene|background|street|building|environment|place|space)|"
        r"switch\w*|relocat\w*|transition\w*|move[sd]? to|(?:walk|drive|go|travel)\w* (?:to|into)|"
        r"cut(?:s)? (?:away |back )?to|changes?|time jump|indoors?|outdoors?|"
        r"interior|exterior|meanwhile|away from|no more|leave out|exclude|"
        r"without any|completely empty|nothing audible|dead air|no track)\b", tail,
    ):
        return False
    if not _visual_tail(tail, next(iter(slots))):
        return False
    instructions = re.sub(r"(?i)<d>[^<>]+</d>", "", script)
    instructions = re.sub(
        r"(?i)\bno (?:uploaded |reference )?audio(?: recording)? is (?:used|included)"
        r"(?: or interpreted)?(?: for (?:voice|ambience|source sound)"
        r"(?:(?:,? (?:or )?)(?:voice|ambience|source sound)){0,3})?\.",
        "", instructions,
    )
    return not _BLOCK.search(instructions) and _compiled_matches(q, shots[0], tail, sound)


def _wave(audio):
    if not isinstance(audio, dict) or type(audio.get("sample_rate")) is not int:
        return None
    x = audio.get("waveform")
    if not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.dtype != torch.float32:
        return None
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] not in (1, 2) or x.device.type == "meta":
        return None
    return x


def _noise(context, n, rate):
    # Reduce quiet windows to broad-band statistics. No source samples, phases,
    # word order or level contours are carried into the generated background.
    block = rate // 25
    z = context[:len(context) // block * block].reshape(-1, block)
    rms = np.sqrt(np.mean(z.astype(np.float64) ** 2, axis=1))
    valid = np.flatnonzero((rms >= 0.0001) & (rms <= 0.012))
    if len(valid) < 6:
        return None
    pick = valid[np.argsort(rms[valid])[:max(6, len(valid) // 3)]]
    spectrum = np.median(abs(np.fft.rfft(z[pick] * np.hanning(block), axis=1)), axis=0)
    freqs = np.fft.rfftfreq(block, 1 / rate)
    bands = np.array([60, 100, 200, 400, 800, 1600, 3200, 4000])
    gains = np.array([np.median(spectrum[(freqs >= lo) & (freqs < hi)])
                      for lo, hi in zip(bands, bands[1:])])
    if gains.max() <= 1e-9 or spectrum.max() > 60 * gains.max():
        return None
    f = np.fft.rfftfreq(n, 1 / rate)
    envelope = np.interp(f, np.r_[55, np.sqrt(bands[:-1] * bands[1:]), 4100],
                         np.r_[0, np.maximum(gains, 0.035 * gains.max()), 0])
    rng = np.random.default_rng(193)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * envelope, n=n)
    y *= np.clip(np.median(rms[pick]), 0.0006, 0.003) / max(1e-12, np.sqrt(np.mean(y**2)))
    ramp = np.sin(np.linspace(0, np.pi / 2, rate // 20)) ** 2
    y[:len(ramp)] *= ramp
    y[-len(ramp):] *= ramp[::-1]
    return y.astype(np.float32)


def _location_floor(n, rate):
    # No donor waveform or time-varying speech envelope. Shape only a
    # low-level, non-tonal bed with gentle edges, independent of the words.
    rng = np.random.default_rng(80793 + n)
    f = np.fft.rfftfreq(n, 1 / rate)
    band = np.interp(f, [0, 70, 130, 320, 850, 1700, 3600, 4900],
                     [0, 0, .4, 1., .65, .32, .1, 0])
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * band, n=n)
    y *= .0009 / max(1e-12, np.sqrt(np.mean(y ** 2)))
    ramp = np.sin(np.linspace(0, np.pi / 2, rate // 25)) ** 2
    y[:len(ramp)] *= ramp
    y[-len(ramp):] *= ramp[::-1]
    return y.astype(np.float32)


class PPCMissingAmbienceBed:
    CATEGORY = "PPC/audio"
    FUNCTION = "fill"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",), "context": ("AUDIO",),
            "source": ("STRING", {"forceInput": True}),
            "segment": ("STRING", {"forceInput": True}),
            "enabled": ("BOOLEAN", {"default": False}),
        }, "optional": {"isolated_floor_plan": ("STRING", {"forceInput": True})}}

    def fill(self, audio, context, source, segment, enabled, isolated_floor_plan=""):
        skip = audio, False
        if enabled is not True or not _eligible(source, segment):
            return skip
        x, prev = _wave(audio), _wave(context)
        if x is None or prev is None or x.shape[:2] != prev.shape[:2]:
            return skip
        rate, n = audio["sample_rate"], x.shape[-1]
        if rate not in (24000, 32000, 44100, 48000) or context["sample_rate"] != rate:
            return skip
        # Only the last, explicitly connected fallback can use a neutral
        # floor. Old callers and unsuitable donors retain their old decisions.
        final = (type(isolated_floor_plan) is str and 0 < len(isolated_floor_plan) <= 500000
                 and abs(prev.shape[-1] - n) <= rate // 24)
        if not rate * 0.4 <= n <= rate * 30 or (prev.shape[-1] < rate and not final):
            return skip
        if not torch.isfinite(x).all() or x.abs().max().item() > 1e-4:
            return skip
        prev = prev[0, :, -12 * rate:].detach().cpu().numpy()
        if not np.isfinite(prev).all() or np.max(abs(prev)) > 4:
            return skip
        y = _noise(prev.mean(axis=0), n, rate) if prev.shape[-1] >= rate else None
        if y is None and final and torch.count_nonzero(x).item() == 0:
            # Require the same full source, scene, slot and voice proof as
            # the image branch. A generic no-dialogue tag is insufficient.
            from .unoccupied_scene import PPCUnoccupiedScenePlan
            _, eligible = PPCUnoccupiedScenePlan().run(isolated_floor_plan, source, segment, True)
            if eligible is True:
                y = _location_floor(n, rate)
        if y is None or not np.isfinite(y).all() or np.max(abs(y)) > 0.025:
            return skip
        bed = torch.from_numpy(y).to(x.device).view(1, 1, -1)
        return {**audio, "waveform": x + bed}, True


NODE_CLASS_MAPPINGS = {"PPCMissingAmbienceBed": PPCMissingAmbienceBed}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCMissingAmbienceBed": "PPC Missing Ambience Bed"}
