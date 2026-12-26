"""Short isolated transients at native dialogue joins, without changing the clock.

The probe is opt-in. It returns unchanged audio for unsupported formats, missing
provenance or a protected route. Only the verifier exposes an accepted repair.
"""

import hashlib
import json
import re
import unicodedata

import numpy as np


def norm(s):
    if not isinstance(s, str):
        return ""
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", s).casefold())


def propose(prev, x, sr, t):
    if type(sr) is not int or sr != 32000:
        return
    if len(norm(t)) < 3 or re.match(
        r"^[\s“「‘]*(?:嗯|哎|啊|嘿|哈|哦|唉|呃|呀|咦|喂|[\w]{1,2}[，。！？、])", t
    ):
        return
    ms = lambda n: round(n * sr / 1000)
    if any(
        not isinstance(z, np.ndarray)
        or z.ndim != 2
        or z.shape[1] not in (1, 2)
        or z.dtype.kind != "f"
        for z in (prev, x)
    ):
        return
    if prev.shape[1] != x.shape[1] or len(prev) < ms(80) or len(x) < ms(560):
        return
    tail = prev[-ms(80) :].astype(float)
    a = x[: ms(560)].astype(float)
    if (
        not np.isfinite(a).all()
        or not np.isfinite(tail).all()
        or (tail**2).mean(axis=0).max() > 10**-4.8
    ):
        return
    edges = np.rint(np.arange(113) * sr / 200).astype(int)
    e = np.add.reduceat(a * a, edges[:-1], axis=0) / np.diff(edges)[:, None]
    peak = np.flatnonzero(e[:9].max(1) > 10**-3.6)
    if not len(peak):
        return
    j = int(peak[0])
    if j < 1 or min(e[j]) <= 10**-3.6 or min(e[j] / (e[j - 1] + 1e-14)) < 10**1.5:
        return
    gap = next((k for k in range(j + 1, 34) if e[k : k + 24].max() < 10**-4.2), None)
    if gap is None:
        return
    if e[gap + 24 :].max() < 10**-2.9:
        # Only a brief isolated onset can use a later speech confirmation.
        # Leave the original window and all transcript checks intact.
        # Permit a delayed onset only for an equally short pulse, followed
        # by continuous quiet through the first 300 ms of the new shot.
        if gap > 18 and (gap > 20 or gap - j > 16 or e[gap:60].max() >= 10**-4.2):
            return
        if len(x) < ms(900):
            return
        later = x[ms(560) : ms(900)].astype(float)
        if not np.isfinite(later).all():
            return
        energy = (later.reshape(68, ms(5), -1) ** 2).mean(axis=1)
        voiced = energy.min(axis=1) >= 10**-2.9
        if not np.any(voiced[:-2] & voiced[1:-1] & voiced[2:]):
            return
    return (ms(j * 5 - 5), ms(j * 5), ms(gap * 5), ms(min(180, gap * 5 + 65)))


def eligible(r):
    if (
        not all(
            r.get(k) is False for k in ("guide_enabled", "continuation", "visual_only")
        )
        or r.get("native_audio") is not True
    ):
        return False
    src = r.get("source_metadata")
    if not isinstance(src, dict):
        return False
    tail = src.get("tail", "")
    if not re.search(r"(?i)non_diegetic_music:\s*(?:N/A|none)\.?\s*\Z", tail):
        return False
    if not re.search(r"(?i)\b(?:ambient|ambience|room tone|silence)\b", tail):
        return False
    if not re.search(
        r"(?i)(?:timbre only|voice identity only|vocal identity only)",
        src.get("header", ""),
    ):
        return False
    p = r.get("prompt", "")
    if p.count("<d>") != 1 or p.count("</d>") != 1:
        return False
    speakers = r.get("speaker_units")
    if not isinstance(speakers, list) or len(speakers) != 1:
        return False
    u = speakers[0]
    if (
        not isinstance(u, dict)
        or r.get("source_blocks") != [u.get("source_block")]
        or type(u.get("source_block")) != int
    ):
        return False
    if (
        not re.fullmatch("[1-9][0-9]*", str(u.get("subject")))
        or type(u.get("voice")) != int
        or u["voice"] <= 0
    ):
        return False
    if not re.search(
        r"<Subject "
        + str(u["subject"])
        + r">\s*\(S"
        + str(u["subject"])
        + r"\)\s+speaks\b[^<>]*<d>\[Chinese\]"
        + re.escape(r["text"])
        + r"</d>",
        p,
    ):
        return False
    body = p.split("[Shot 1]")[-1].split("overall_soundscape:")[0]
    if RISK.search(body):
        return False
    return not re.search(
        r"(?i)\b(?:sfx|foley|knock\w*|tap(?:s|ping)?|chime\w*|rustl\w*|click\w*|clap\w*|impact\w*|snap\w*|footsteps?|laughter|laugh\w*|cough\w*|sigh\w*|gasp\w*|voiceover|narrat\w*|overlap\w*|music|sing\w*|whisper\w*|scream\w*|sound effects?|original audio)\b|原声|音效|背景乐|拟音|笑声|敲击|叹气|喘气|咳嗽",
        body + " " + tail.split("non_diegetic_music:")[0],
    )


RISK = re.compile(
    r"(?i)\b(?:bang\w*|clink\w*|ding|bell|clatter\w*|thud|slam\w*|ringing|hammer\w*|punch\w*|crash\w*|pop(?:s|ping)?|splash\w*|cheer\w*|beep\w*|rattle\w*|(?:hand)?clap(?:s|ped|ping)?|applause|tap(?:s|ped|ping)?|knock(?:s|ed|ing)?|cough(?:s|ed|ing)?|crack\w*|groan\w*|sniff\w*|gasp\w*|shout\w*|yell(?:s|ed|ing)?|breathes? audibly|audible|exclaim\w*|exhal\w*|inhal\w*|sings?|duet|simultane\w*|chorus|lip[- ]sync|soundtrack|background score|keep original|source sound|echo|percussion|sync sound|diegetic effect\w*)\b|\b(?:shutter|click\w*|snap(?:s|ped|ping)?|footsteps?|chimes?|rustl\w*|sfx|foley)\b|咔[哒嚓嗒]|喀[哒嚓嗒]|啪[嗒哒]|快门声|按键声|脚步声|轻响|摩擦声|碰撞声|滴答声|掌声|鼓掌|咳嗽|拍手|碰杯|声效|敲|铃声|叮|喷嚏|惊呼|齐声|合唱|吸气|呼气|拍桌|重叠|笑着说|原音"
)


_RETURN_FX = re.compile(
    r"(?i)\b(?:foley|sfx|click\w*|chime\w*|rustl\w*|footsteps?|laugh\w*|"
    r"breath\w*|cough\w*|sigh\w*|whisper\w*|overlap\w*|simultaneous\w*|"
    r"sing\w*|music|sound effects?|original audio|source audio|duet)\b"
    r"|原声|音效|拟音|笑声|耳语|叹气|齐声|合唱|音乐"
)


def _return_line(row, on_camera):
    """Recognize a single attributed line with only quiet room tone."""
    if any(row.get(k) is not False for k in (
        "guide_enabled", "continuation", "visual_only", "carry_image"
    )) or row.get("native_audio") is not True:
        return False
    (unit,) = row["speaker_units"]
    (action,) = row["action_provenance"]
    who = str(unit["subject"])
    if (
        not re.fullmatch("[1-9][0-9]*", who)
        or type(unit["voice"]) is not int or unit["voice"] <= 0
        or type(unit["source_block"]) is not int
        or row["source_blocks"] != [unit["source_block"]]
    ):
        return False
    src = row["source_metadata"]
    if not re.search(r"(?i)\b(?:voice timbre and pace|timbre|voice identity) only\b", src["header"]):
        return False
    if not re.fullmatch(
        r"(?i)\s*(?:(?:soft|low|quiet)\s+)?(?:indoor\s+)?room tone"
        r"(?: under the voice)?\.?\s*non_diegetic_music:\s*(?:N/A|None)\.?\s*",
        src["tail"],
    ):
        return False
    prompt = row["prompt"]
    if prompt.count("<d>") != 1 or prompt.count("</d>") != 1:
        return False
    head, body = prompt.split("[Shot 1]")
    refs = re.findall(r"<Audio (\d+)>", head)
    if any(ref != str(unit["voice"]) for ref in refs):
        return False
    if "overall_soundscape:" in body:
        body, sound = body.split("overall_soundscape:")
        if not " ".join(sound.split()).endswith(" ".join(src["tail"].split())):
            return False
        if RISK.search(sound) or _RETURN_FX.search(re.sub(
            r"(?i)natural breathing|background music must not", "", sound
        )):
            return False
    original = action["original_action"]
    if RISK.search(body + " " + head) or _RETURN_FX.search(
        " ".join([src["header"], head, original, body])
    ):
        return False
    label = re.escape(f"<Subject {who}> (S{who}) ")
    role = r"speaks\b" if on_camera else r"says in an off-screen voiceover\b"
    if len(re.findall(r"<Subject [0-9]+>", body)) != 1:
        return False
    if on_camera and re.search(r"(?i)voice[ -]?over|off[ -]?(?:screen|camera)|narrat|旁白|画外音", original + " " + body):
        return False
    return bool(
        re.search(label + role, original)
        and re.search(label + role + "[^<>]*" + re.escape(action["raw_dialogue"]), body)
    )


def _quiet_return_span(prev, audio, sr, text):
    """Adjust only the analysis copy. Never normalize the delivered dialogue."""
    if sr != 32000 or len(audio) < 17920 or len(prev) < 2560:
        return
    if (prev[-2560:].astype(float) ** 2).mean(axis=0).max() > 10**-4.8:
        return
    head = audio[:1440].astype(float).reshape(9, 160, -1)
    peak = (head ** 2).mean(axis=1).min(axis=1).max()
    if not np.isfinite(peak) or peak < 10**-4.4:
        return
    gain = np.clip(10**(-26 / 20) / np.sqrt(peak), 0.5, 2.82)
    return propose(prev, audio[:sr] * gain, sr, text)


def pair(
    plan,
    history,
    clock,
    prev,
    audio,
    sr,
    mixed,
    vo,
    visual,
    special,
    previous_samples=None,
):
    if any(flag is not False for flag in (mixed, vo, visual, special)) or sr != 32000:
        return
    if plan.get("mode") != "with_voice" or len(plan["segments"]) != plan["count"]:
        return
    records = history["records"]
    i = clock["segment_index"]
    if type(i) != int or i != len(records) or i < 1 or i >= plan["count"]:
        return
    if prev.ndim != 2 or audio.ndim != 2 or prev.shape[1] != audio.shape[1]:
        return
    cursor = 0
    for j, z in enumerate(records):
        n = z["retained_count"]
        if (
            type(n) != int
            or n < 1
            or type(z["segment_index"]) != int
            or z["segment_index"] != j
            or z["sample_rate"] != sr
            or z["output_start"] != cursor
            or z["keep_start"] != 0
            or z["decoded_count"] != n
            or z["keep_count"] != n
        ):
            return
        cursor += n
    n = clock["retained_count"]
    if (
        type(n) != int
        or n < 1
        or clock["output_start"] != cursor
        or clock["audio_origin"] != "native_vae_before_aac"
    ):
        return
    calc = lambda f: (2 * f * sr + 24) // 48
    length = len(prev) if previous_samples is None else previous_samples
    if len(prev) != min(2560, length) and len(prev) != length:
        return
    if any(
        type(clock[k]) != int or clock[k] < 0
        for k in ("native_samples", "pad_samples", "target_samples", "output_start")
    ):
        return
    if calc(cursor) != length or calc(cursor + n) - length != clock["target_samples"]:
        return
    if (
        clock["target_samples"] - clock["pad_samples"] != len(audio)
        or clock["pad_samples"] < 0
        or min(clock["native_samples"], clock["target_samples"]) != len(audio)
        or abs(clock["native_samples"] - clock["target_samples"]) > sr / 24 + 2
    ):
        return
    l, r = plan["segments"][i - 1 : i + 1]
    if (
        records[-1]["text"] != l["text"]
        or records[-1]["source_blocks"] != l["source_blocks"]
    ):
        return
    if not r["source_blocks"] or not l["source_blocks"]:
        return
    if l["shot"] + 1 != r["shot"] or l["source_blocks"][0] + 1 != r["source_blocks"][0]:
        return
    returning = not (eligible(l) and eligible(r))
    if returning and not (_return_line(l, False) and _return_line(r, True)):
        return
    for j, q in enumerate((l, r), i - 1):
        if (
            type(q["shot"]) != int
            or type(q["segment_index"]) != int
            or q["segment_index"] != j
            or q.get("internal_split_origin") is not None
        ):
            return
        (act,) = q["action_provenance"]
        if (
            q["source_blocks"] != [act["source_block"]]
            or act["raw_dialogue"] != "<d>[Chinese]" + q["text"] + "</d>"
        ):
            return
        if RISK.search(
            q["prompt"] + " " + act["original_action"]
            + " "
            + q["source_metadata"]["tail"]
            + " "
            + q["source_metadata"]["header"]
        ):
            return
        if not re.search(
            r"(?i)\b(?:nonverbal|non-verbal|room tone|quiet ambience|silence)\b",
            q["source_metadata"]["tail"],
        ):
            return
        if not re.fullmatch(r"[\u3400-\u9fff，。！？、：…“”\s]+", q["text"]):
            return
        if not re.search(r"(?i)\b(?:speaks|says)\b", act["original_action"]):
            return
    if any(
        l["speaker_units"][0][k] != r["speaker_units"][0][k]
        for k in ("voice", "subject")
    ):
        return
    span = propose(prev, audio, sr, r["text"])
    if span or not returning:
        return span
    return _quiet_return_span(prev, audio, sr, r["text"])


def assess(*args, **kwargs):
    try:
        return pair(*args, **kwargs)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError):
        return None


def read_json(s):
    if not isinstance(s, str):
        raise TypeError
    return json.loads(s)





# Only fixed compiler clauses, never per-job scripts. Numeric asset slots are
# normalized for these comparisons only. Authored lines must remain in order.
_FIXED_CLAUSES = {
    "cfe18a51a3b683334742518d227b5ce7adb6fe74ccf2208e0ba811705ee4ac5d",  # preserve authored timing
    "87f6e99999f30fec9314d4a882acc59bf41ea3ce90c70746a509c620db75cd55",  # caption exclusion
    "a5495789d0fddb3941da84aa7f6008057fc424138e66df36207eca341d004f12",  # visible lettering
    "976d60d1324f78ff174e3c66f67662ed2aeeaa36a61e49d97c3ce5e30ff44632",  # rendering style
    "81711b9d99406b9e12785923704a98ba9ce45259c421e05b756ad687410cdaea",  # audio-only transcription
    "3afb222a009023ef3dc5fd7b68a5fea9adde93b83e4f874785fea0e248364e42",  # voice schedule
    "264ea27979a548d0f8f9935c12d61caab3cf637085db85b2c2a6344cd9b59279",  # identity assignment
    "09b2182530884d8a364aea6984ff940358a3f6e302c355656f40d8c0d972a384",  # setting assignment
    "eac20db1132dbb1167f7bda6c203fe3fb521ee627bc2bff5264c9a54df417076",  # original voice schedule
    "f6388e9c5ea7084f6ab767eeb79da5c3c5c0dfd38089a9c4260ae369b4f744b8",  # motion continuity
    "9be2ca1edf45f44d1015c2c009ed4f8d747dd5435a4c158e30673b78b9a13f3b",  # visual text policy
}


def _fixed_clause(line):
    normalized = re.sub(r"<(Picture|Subject) \d+>", r"<\1 #>", line.strip())
    return hashlib.sha256(normalized.encode()).hexdigest() in _FIXED_CLAUSES


def _same_script(plan, delivered, dialogue):
    def content(text):
        prepared = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or _fixed_clause(line):
                continue
            if dialogue[-5].isalnum():
                line = line.replace(dialogue[:-4] + ".</d>", dialogue)
            prepared.append(line)
        # The plan can repeat an identical speaker attribution in its summary.
        spoken = [v for v in prepared if v.endswith(dialogue)]
        if len(spoken) != 1:
            return None
        label = spoken[0][:-len(dialogue)].strip()
        if (re.fullmatch(r"<Subject \d+> \(S\d+\) speaks [^:<>]+:", label)
                and prepared.count(label) == 1
                and prepared.index(label) < prepared.index(spoken[0])):
            prepared.remove(label)
        return prepared

    expected = content(plan)
    return bool(expected) and content(delivered) == expected


# A direct-address shot may omit a list of visual compositions explicitly
# reserved for the closing shots. Do not generalize this to free-form edits.
_VIEW = (r"(?:(?:a|an|the) )?(?:(?:final|brief|quiet|slow|still|static|full[- ]body|wide|"
         r"walking|walkway|back|rear|side|profile|outdoor|close|long|medium|distant|"
         r"rear[- ]facing|overhead|establishing|close[- ]up|scenic|landscape|product|"
         r"detail|reverse|tracking|empty|street|garden|room|exterior|interior|"
         r"full[- ]length|panoramic) ){0,4}"
         r"(?:view|shot|angle|wide|close[- ]up|portrait|frame|panorama|smile|cutaway)")
_PRESENT = re.compile(
    r"[.;] the (?:spoken|speaking|dialogue|talking) (?:shots|scenes|segments) "
    r"(?:are|remain|stay) (?:all )?(?:direct[- ]address|direct[- ]to[- ]camera|"
    r"front[- ]facing|frontal|talking[- ]head|to[- ]camera)"
    r"(?: pieces| shots| views| portraits| segments)?\Z", re.I | re.ASCII)
_ENDING = re.compile(
    r"(?:, and |, while |; |\. )the (?:closing|ending|final) (?:shots|scenes|views) "
    r"(?:open out into|open into|widen to|cut to|show|move to|switch to|are|feature|"
    r"consist of|include) " + _VIEW +
    r"(?:(?: and | before | then | followed by |, then |, and |, )" + _VIEW + r"){0,4}",
    re.I | re.ASCII)


# No open-ended prose in a summary that changes between planning and delivery.
# A location, wardrobe, colour or camera description may stay. Any uncertain
# token, including a sound instruction or a second time scope, vetoes the edit.
_VISUAL_WORDS = frozenset("""
a an the and of in on at to with under near by from against
one sole woman man adult presenter person subject model appears throughout
short long straight wavy curly hair eye eyes face glasses round square frame
thin thick small large tall dark bright deep pale light red orange yellow green
blue brown black white gray grey golden beige purple pink emerald navy silver
off red-brown off-white black-and-white round-frame square-frame long-sleeve
short-sleeve polka-dot wide-leg jacket coat blazer hat top sweater dress shirt
sleeves skirt scarf neck sneakers shoes flat boots trousers pants jeans
portrait study natural vertical horizontal phone real-phone travel travel-vlog
footage image view scenic scenery landscape still detail product interior
exterior outdoor indoor setting background space stone wood wooden metal
faux-wood concrete brick wall window desk table room studio garden office street
terrace deck observation platform path bridge posts railing rope-net paving
stone-slab layered sky distant mountain mountains forest cliffs canyon bay
sea lake river water snow cloud clouds sunlight autumn spring summer winter
morning evening crisp clear soft warm cool color colours colors skin
framing stays mostly medium wide close tight camera fixed static locked
handheld faintly slowly very slow push-in push-ins zoom-in smooth
""".split())


def _visual_text(text):
    text = re.sub(r"\bskin tones\b", "skin", text, flags=re.I | re.ASCII)
    text = re.sub(r"\b[1-9][0-9]?:[1-9][0-9]?\b", "", text)
    if not re.fullmatch(r"[a-zA-Z.,; \t\n\r—-]+", text):
        return False
    words = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", text.lower())
    if set(words) & {"behind", "side", "back", "rear", "profile", "over", "beside"}:
        return False
    return bool(words) and all(word in _VISUAL_WORDS for word in words)


def _scoped_summary(text, dialogue):
    lines = text.splitlines()
    labels = ("summary:", "retention_analysis:", "detailed_description:", "[Shot 1]")
    if any(lines.count(tag) != 1 for tag in labels):
        return None
    a, b, c, d = (lines.index(tag) for tag in labels)
    if not (a + 1 < b < c < d):
        return None
    body = "\n".join(lines[d+1:]).strip()
    if dialogue not in body and not (dialogue[-5].isalnum()
                                     and dialogue[:-4] + ".</d>" in body):
        return None
    # The only other permissible summary lines are a duplicated current
    # framing and its speaker attribution. Do not ignore extra summary lines.
    prefix = lines[a+1:b-1]
    if prefix:
        label = "One continuous shot, already established from the first frame. "
        body_lines = body.splitlines()
        if (len(prefix) > 2 or len(body_lines) < 2 or prefix[0] != label + body_lines[0]
                or not re.match(r"(?:Medium close|Medium|Close-up|Tight medium|Chest-up|Waist-up) "
                                r"(?:shot|view|portrait)\b", body_lines[0])):
            return None
        if len(prefix) == 2 and not (
                re.fullmatch(r"<Subject 1> \(S[1-9][0-9]?\) speaks[^:<>]{0,120}:", prefix[1])
                and body_lines[1].startswith(prefix[1] + " <d>")):
            return None
    return lines[b-1].strip()


# All directions outside the one proven visual omission remain material.
# Strip only typed references, fixed compiler clauses and complete role phrases.
_PHYSICAL = _VISUAL_WORDS | frozenset("""
this that it and or is are has can be for only no never with without into which their
her his she he they its own one sole all single each every several people presenter
reference sheet used identity appearance roles original user uploaded references
declared supplies anchor placement fixes treated as inside listed accessories worn
clothing same bag hats down crossbody figures carry stay split people pictures
height surface layering composition held across ratio daylight space ground walkway
standing position rail cliff stone slab open space retained use already established
described frame continuous shot shots detail product cards person
straight curly body waist chest shoulders face eyes mouth head hands hand back arms
fingers open palms up raised out forward spread facing both naturally lifted
left right stands sitting sits sides side front place center near
smile smiles expression relaxed brows corners sincere emphatic calm gentle happy
appears holds front frontal fixed angled angled view
shadows sunlight reflection above below beyond behind slightly extremely slowly
steady motion framed angle depth modeling contrasts gives shade fill physical
model camera camera-facing single framing ground under still space texture
gesture single torso across direct study hair glasses on axis him them
dot faux keeps leg multi net polka real rope screen sleeve those vlog push
""".split())
_SAFE_LABEL = re.compile(
    r"<Subject 1> \(S[1-9][0-9]?\) speaks(?: softly| in (?:a|an) "
    r"(?:(?:gentle|sincere|calm|relaxed|friendly|wistful|confident|encouraging|bright|"
    r"soft|warm|measured|quiet|happy|healing|tender|relieved|emphatic),? ){1,3}"
    r"tone(?: with a smile in (?:her|his) voice)?)?:")
_TRACK = re.compile(
    r"(?:Her|His) fixed speaking source is \(S([1-9][0-9]?)\), with voice identity "
    r"referenced by <Audio ([1-9][0-9]?)>\.")
_BED = re.compile(
    r"(?:Low |Quiet )?(?:nonverbal )?room tone\.|"
    r"(?:Low|Soft|Quiet), nonverbal (?:outdoor|indoor|street|city|country|canyon|forest|studio|"
    r"mountain|garden|office|room) (?:location )?ambience(?: runs throughout)?"
    r"(?:: a (?:light|soft) (?:mountain|sea|summer|gentle|garden|forest|morning) breeze"
    r"(?:, soft open-air space)?(?:, and a faint distant outdoor hush)?"
    r"(?: kept beneath every spoken line)?)?\.|"
    r"(?:Dialogue|Speech) (?:stays|remains) (?:clearly )?in front and (?:fully )?"
    r"(?:intelligible|clear), with no (?:crowd|background) (?:chatter|talk), no (?:street|vendor) "
    r"calls, and no (?:speech-like )?background voices(?: at any point)?\.")


_COMPOUNDS = frozenset("""
on-screen screen-left screen-right short-sleeve long-sleeve wide-leg short-sleeved
long-sleeved round-frame square-frame polka-dot black-and-white red-brown off-white
front-view observation-deck back-view rope-net faux-wood real-phone travel-vlog
multi-angle blue-gray stone-slab push-in side-front light-and-shade close-up
""".split())


def _physical(description):
    description = re.sub(r"<Picture [1-9][0-9]?>|\b[1-9][0-9]?:[1-9][0-9]?\b", " ", description)
    description = re.sub(r"\b(woman|man)'s\b", r"\1", description)
    description = re.sub(r"\bskin tones\b", "skin", description)
    if not re.fullmatch(r"[a-zA-Z.,;: \t—-]+", description):
        return False
    words = re.findall("[a-z]+(?:-+[a-z]+)*", description.lower())
    return bool(words) and all(w in (_COMPOUNDS if "-" in w else _PHYSICAL) for w in words)


def _direction(sentence, section, voice):
    # Only an identity definition may carry an audio reference. Independently
    # validate both indices; a claim of voice identity is not a visual fact.
    if re.search(r"(?i)\b(?:behind|beside|away|backwards|profile|turned|turns|rear|"
                 r"reverse|silhouette|hidden|obscured|blocked|(?<!front-)facing (?!forward|the camera,)|"
                 r"from (?:the )?(?:side|back|right|left)|side view|side shot)\b", sentence):
        return False
    if section == "subject_definitions":
        if _TRACK.fullmatch(sentence):
            return _TRACK.fullmatch(sentence).groups() == (voice, voice)
        if sentence == "The recording supplies voice timbre only, never source dialogue.":
            return True
        if sentence == "Voice timbre only.":
            return True
        if sentence.startswith("<Subject 1>"):
            sentence = sentence[len("<Subject 1>"):]
        elif not sentence.startswith("<Picture "):
            return False
    elif section == "retention_analysis":
        if sentence.startswith("Only the ") and not (
                sentence == "Only the product."
                or re.match(r"Only the (?:woman|man)'s own listed ", sentence)):
            return False
        if sentence == ("The spoken voice in the dialogue shots is held as one consistent "
                         "timbre and natural speaking pace, used for the spoken lines only."):
            return True
        if not re.match(
            r"(?:Only the |The single |The sole |Vertical |Horizontal |Natural |"
            r"<Picture [1-9][0-9]?> |Declared uploaded references, |A portrait |An outdoor )",
            sentence):
            return False
    elif section == "action":
        if sentence == "The subject speaks.":
            return True
        if re.match(r"(?:Medium close|Medium|Close-up|Tight medium|Chest-up|Waist-up) "
                    r"(?:shot|view|portrait)\b", sentence):
            return bool(re.fullmatch(
                r"(?:Medium close|Medium|Close-up|Tight medium|Chest-up|Waist-up) "
                r"(?:shot|view|portrait)(?: framed from (?:above )?the "
                r"(?:chest|shoulders|waist))?, "
                r"(?:frontal(?: view| camera position)?|front-facing(?: view)?|facing the camera)"
                r"(?: with a (?:slightly )?angled camera position)?, "
                r"(?:static|fixed|locked) camera"
                r"(?: with (?:a|an) (?:(?:extremely|very) )?slow push-in)?\.", sentence))
        if re.search(r"(?i)\b(?:camera|frontal|shot|view|portrait|no|never|without)\b", sentence):
            return False
        if sentence.startswith("One continuous shot, already established from the first frame. "):
            return False
        if not re.match(
            r"(?:(?:Medium close|Medium|Close-up|Tight medium|Chest-up|Waist-up) (?:shot|view|portrait)\b"
            r"|(?:She|He) (?:stands|sits|faces)\b|(?:Both hands|Her hands|His hands|The hands)\b"
            r"|(?:Calm|Sincere|Warm|Relaxed|Gentle|Happy|Soft|Bright|Emphatic)\b"
            r"|(?:Side-front |Soft |Natural |Bright )?(?:sunlight|light|lighting)\b|A portrait study\.)", sentence):
            return False
        sentence = re.sub(
            r"; the gesture is already in place as the line begins and holds through the final word\.$",
            ".", sentence)
        if re.search(r"\b(?:shot|shots|back|wide|away|holds|flat|all|every|throughout)\b",
                     re.sub(r"^.{0,14}?\bshot\b", "", sentence), re.I):
            return False
    else:
        return False
    if re.search(r"(?i)\b(?:no|never|without|camera|frontal)\b", sentence):
        if not (section in ("subject_definitions", "retention_analysis")
                and sentence.startswith("<Picture ")
                and re.search(r"never (?:split into several people|treated as several people)\.$", sentence)
                and not re.search(r"(?i)\b(?:no|without|camera|frontal)\b", sentence)
                and sentence.lower().count("never") == 1):
            return False
    # Only an assigned image may describe a rear composition.
    if re.search(r"(?i)\b(?:back|rear|wide|away|profile|flat|holds|throughout)\b", sentence):
        rest = sentence.replace("wide-leg", "").replace("flat shoes", "")
        if rest.startswith("<Picture "):
            rest = re.sub(r"\bback-view (?:framing|composition)\b", "", rest)
        if re.search(r"(?i)\b(?:back|rear|wide|away|profile|flat|holds|throughout)\b", rest):
            return False
    return _physical(sentence)


def _screen_directions(text, dialogue, summary, voice, kind, cameras):
    camera = None
    if not isinstance(text, str) or len(text) > 24000:
        return False
    section = {"action": "action", "tail": "overall_soundscape"}.get(kind, "")
    header = kind == "header"
    if header:
        pos = text.splitlines()
        if "summary:" not in pos:
            return False
        # The full metadata synopsis was already validated separately.
        at = pos.index("summary:")
        stop = pos.index("retention_analysis:") if "retention_analysis:" in pos else len(pos)
        text = "\n".join(pos[:at] + pos[stop:])
    seen = set()
    identity = False
    assigned = False
    for line in text.splitlines():
        line = line.strip()
        if not line or _fixed_clause(line):
            continue
        if line in ("subject_definitions:", "retention_analysis:", "detailed_description:",
                    "overall_soundscape:", "non_diegetic_music:", "summary:"):
            if line in seen or (line == "summary:" and kind != "prompt"):
                return False
            if kind == "action" or (kind == "tail" and line != "non_diegetic_music:"):
                return False
            if header and line not in ("subject_definitions:", "retention_analysis:"):
                return False
            seen.add(line)
            section = line[:-1]
            continue
        if re.fullmatch(r"\[Shot [1-9][0-9]*\]", line):
            section = "action"
            continue
        if section == "summary":
            # Already compared to the exact body and bounded synopsis.
            continue
        if section == "non_diegetic_music":
            if line not in ("None.", "N/A."):
                return False
            continue
        if section == "overall_soundscape":
            if any(not _BED.fullmatch(s) for s in re.split(r"(?<=\.)\s+", line)):
                return False
            continue
        if section == "action" and line.startswith("<Subject "):
            label = _SAFE_LABEL.match(line)
            if not label or "(S" + voice + ")" not in label.group():
                return False
            rest = line[label.end():].strip()
            if not (rest == dialogue or rest == dialogue[:-4] + ".</d>"
                    or (kind == "action" and not rest)):
                return False
            continue
        for sentence in re.split(r"(?<=\.)\s+", line):
            if section == "subject_definitions":
                if sentence.startswith("<Subject 1>"):
                    if identity:
                        return False
                    identity = True
                if _TRACK.fullmatch(sentence):
                    if assigned or not identity:
                        return False
                    assigned = True
            # One camera declaration per shot, consistent across projections.
            if section == "action" and re.match(
                    r"(?:Medium close|Medium|Close-up|Tight medium|Chest-up|Waist-up) "
                    r"(?:shot|view|portrait)\b", sentence):
                if camera is not None:
                    return False
                camera = sentence
                cameras.add(camera)
                if len(cameras) != 1:
                    return False
            if not _direction(sentence, section, voice):
                return False
    return True


def _compatible_synopsis(description, preface, plan):
    """Check scope before words. A motif is not a global camera instruction."""
    parts = plan.split("[Shot 1]")
    if len(parts) != 2:
        return False
    local = parts[1].strip().splitlines()[0].split(". ", 1)[0].rstrip(".") + "."
    # A soft framing preference may qualify the current shot only if it
    # matches both its scale and motion. Otherwise require neutral content.
    preference = re.search(
        r"(?:^|\. )Framing stays mostly (medium close|medium|tight medium) "
        r"with fixed(?:, faintly handheld)? camera and (?:very )?slow push-ins\Z",
        description, re.I | re.ASCII)
    if preference:
        if (not local.lower().startswith(preference.group(1).lower() + " shot")
                or "fixed camera" not in local or not local.endswith("slow push-in.")):
            return False
        description = description[:preference.start()]
    subject = re.compile(
        r"(?:One|A|The) (?:woman|man|presenter|person|adult)"
        r"(?: — [^.;:\n—]+ —)? appears throughout (?:at|in|on) "
        r"(?:a|an|the) [^.;:\n—]+", re.I | re.ASCII)
    for clause in re.split(r"[.;]\s*", description + ". " + preface):
        if not clause:
            continue
        if not _visual_text(clause):
            return False
        if subject.fullmatch(clause):
            clause = clause.replace("appears throughout ", "", 1)
        if re.search(
                r"(?i)\b(?:camera|framing|fixed|portrait(?! study)|wide(?!-leg)|"
                r"throughout|view|handheld|close|locked|static|medium|long shot|"
                r"push|zoom|slow|frame(?! glasses)|stays|appears|still|tight)\b",
                clause):
            return False
    return bool(description.strip())


def _scoped_framing(row, live, delivered, dialogue):
    """Reconstruct one bounded visual omission, then rerun the existing comparison."""
    # Python compares booleans and integers as equal; require type-preserving
    # equivalence for every field, including nested unit and block provenance.
    if json.dumps(row, sort_keys=True) != json.dumps(live, sort_keys=True):
        return False
    plan = row["prompt"]
    meta = row["source_metadata"]
    if (meta != live.get("source_metadata") or not isinstance(meta, dict)
            or not isinstance(meta.get("header"), str)
            or max(len(plan), len(delivered)) > 16000):
        return False

    full = _scoped_summary(plan, dialogue)
    kept = _scoped_summary(delivered, dialogue)
    if (not full or not kept or not full.endswith(".") or not kept.endswith(".")
            or len(full) > 2600 or len(full) <= len(kept)
            or not full.startswith(kept[:-1]) or plan.count(full) != 1
            or meta["header"].count(full) != 1
            or not _ENDING.fullmatch(full[len(kept)-1:-1])):
        return False
    header = meta["header"].splitlines()
    if header.count("summary:") != 1:
        return False
    rest = header[header.index("summary:")+1:]
    if "retention_analysis:" in rest:
        rest = rest[:rest.index("retention_analysis:")]
    original = "\n".join(rest).strip()
    if not original.endswith(full):
        return False
    prefix = original[:-len(full)].strip()
    cue = _PRESENT.search(kept[:-1])
    if not cue or not _compatible_synopsis(kept[:cue.start()], prefix, plan):
        return False
    act, = row["action_provenance"]
    if (not _same_script(plan.replace(full, kept, 1), delivered, dialogue)
            or live.get("action_provenance") != row["action_provenance"]):
        return False
    if any(len(_TRACK.findall(t)) > 1 for t in (plan, delivered, meta["header"])):
        return False
    if _TRACK.findall(plan) != _TRACK.findall(meta["header"]):
        return False
    unit, = row["speaker_units"]
    voice = unit["voice"]
    block = unit.get("source_block")
    if (type(block) is not int or block < 0 or type(act.get("source_block")) is not int
            or act["source_block"] != block or row.get("source_blocks") != [block]
            or type(row["source_blocks"][0]) is not int
            or type(voice) is not int or not 1 <= voice <= 3 or unit.get("subject") != "1"
            or live.get("speaker_units") != row["speaker_units"]):
        return False
    cameras = set()
    for value, checked, kind in (
            (meta["header"], full, "header"), (meta["tail"], "", "tail"),
            (plan, full, "prompt"), (delivered, kept, "prompt"),
            (act["original_action"], "", "action"),
            (act.get("reference_mapped_action", ""), "", "action")):
        if not _screen_directions(value, dialogue, checked, str(voice), kind, cameras):
            return False
    return True


def _only_scripted_line(left, right, live, delivered, verify_scoped_framing=False):
    """Fail closed on a second spoken instruction outside the exact dialogue tag."""
    if not isinstance(delivered, str) or not delivered.strip():
        return False
    if live.get("prompt") != right.get("prompt"):
        return False
    for row in (left, right):
        act, = row["action_provenance"]
        sources = [act["original_action"], row["source_metadata"]["header"],
                   row["source_metadata"]["tail"]]
        if "reference_mapped_action" in act:
            sources.append(act["reference_mapped_action"])
        prompts = [row["prompt"]]
        if row is right:
            if (not _same_script(row["prompt"], delivered, act["raw_dialogue"])
                    and (verify_scoped_framing is not True
                         or not _scoped_framing(row, live, delivered, act["raw_dialogue"]))):
                return False
            prompts.append(delivered)
        line = act["raw_dialogue"]
        for prompt in prompts:
            if not isinstance(prompt, str):
                return False
            # Reject an extra preamble or trailing instruction even if its
            # words are unknown to the sound guard.
            clean = prompt.strip()
            if clean.startswith("subject_definitions:"):
                header = row["source_metadata"]["header"].strip().splitlines()
                if (len(header) < 2 or clean.splitlines()[:2] != header[:2]
                        or not re.search(r"(?i)non_diegetic_music:\s*(?:none|N/A)\.?\s*\Z", clean)):
                    return False
            elif not (re.match(r"\[Shot 1\]\s+<Subject \d+>", clean)
                      and clean.endswith("</d>")):
                return False
            if prompt.count("<d>") != 1 or prompt.count("</d>") != 1:
                return False
            if line not in prompt:
                # The compiler may add a terminal period to an unpunctuated line.
                if not row["text"][-1].isalnum():
                    return False
                line_with_stop = line[:-4] + ".</d>"
                if line_with_stop not in prompt:
                    return False
                line_here = line_with_stop
            else:
                line_here = line
            sources.append(prompt.replace(line_here, "", 1))
        for source in sources:
            if not isinstance(source, str):
                return False
            raw = "\n".join(x for x in source.splitlines() if not _fixed_clause(x))
            body = unicodedata.normalize("NFKC", raw).replace("—", "-")
            body = re.sub(r"(?i)\bas (?:she|he) speaks(?=[.,])", "", body)
            body = re.sub(r"<Picture \d+> is retained for ", "", body)
            # Any unclassified preservation request is a veto. Do not
            # infer that the user wants an opening sound removed.
            if re.search(
                r"(?i)\b(?:keep|preserv\w*|retain\w*|maintain\w*|protect\w*|"
                r"leav\w*|hold on to|spare|save|do not|don.t|must|should|"
                r"ensure|remov\w*|discard\w*|delet\w*|omit\w*|intact|"
                r"untouched|preservation|without changing|unmodified|do not cut|"
                r"initial sound|opening (?:word|voice|audio)|original audio)\b",
                body,
            ):
                return False
            if RISK.search(body):
                return False
            # A camera effect has no audible component.
            body = re.sub(r"(?i)\b(?:lens|handheld|camera) breathing\b", "", body)
            if re.search(
                r"(?i)\b(?:breath\w*|pause\w*|hesitat\w*|sigh\w*|laugh\w*|"
                r"stutter\w*|hum(?:s|ming|med)?|pant\w*|whistl\w*|clears? voice|throat|"
                r"(?:preserve|retain|keep|include|add|only)\s+(?:(?:the|a|an|original|soft)\s+)*"
                r"(?:sound|noise|audio|effect)\w*|tick\w*|clap\w*|applause|chime\w*|"
                r"open(?:s|ing)?\s+with|shout\w*|cough\w*|chant\w*|grunt\w*|"
                r"pre[- ]?(?:roll|line|speech)|before (?:the |her |his )?(?:line|words|speech)|"
                r"begin(?:s|ning)?\s+(?:by|with)|lead(?:s|ing)?\s+(?:in|off|with)|"
                r"interrupt\w*|repeat\w*|sfx|foley|voiceover|narrat\w*|off[- ]screen)\b"
                r"|气口|换气|喘|停顿|犹豫|哼|笑声|结巴|清嗓|原声|音效|拟音|旁白|画外|保留声音|保留原音|原始声音|咯咯|轻咳|时钟声",
                body,
            ):
                return False
            # Only the speaker attribution and the verbatim-read instruction
            # are expected. Treat additional utterances as authored material.
            attribution = r"(?i)<Subject [0-9]+>\s*\(S[0-9]+\)\s+speaks\b"
            cues = re.findall(attribution + r"[^\n:]*:", body)
            if len(cues) > 1 and len(set(cues)) != 1:
                return False
            body = re.sub(attribution, "", body, count=max(1, len(cues)))
            body = re.sub(r"(?i)^The subject speaks\.\s*$", "", body)
            if re.search(
                r"""(?ix)[^\x00-\x7f]|["\x60]|(?<![a-z])'|'(?![a-z])|</?d\b|
                \b(?:say\w*|said|speak|speaks|utter\w*|prefac\w*|prepend\w*|
                greet\w*|interject\w*|murmur\w*|whisper\w*|mutter\w*|
                hum(?:s|med|ming)?|vocaliz\w*|chuckle\w*|hesitat\w*|exclaim\w*|
                start(?:s|ing)?\s+(?:by|with)|(?:first|opening|extra|another)\s+(?:sound|syllable|word)|
                (?:ok(?:ay)?|yeah|hello|hey|hmm+|aha|uh|um|oh))\b""",
                body,
            ):
                return False
    return True


class _PrefixReview:
    """Isolated extra speech, never authorized by transcript agreement alone."""

    def __init__(self, review):
        self.review = review

    def matches(self, key, value):
        target = norm(self.review[0])
        if not isinstance(value, str):
            return False
        raw = unicodedata.normalize("NFKC", value).strip()
        if not re.fullmatch(r"[\u3400-\u9fff，,。.!！?？、\s]+", raw):
            return False
        said = norm(raw)
        if key != "full":
            return said == target
        prefix = said[:-len(target)]
        return (said.endswith(target) and len(prefix) in (1, 2)
                and not target.startswith(prefix) and prefix[-1] != target[0]
                and not re.search(r"[嗯哎啊嘿哈哦唉呃呀咦喂哼唔]", prefix))


def _clean_prefix(x, span, left, right, live):
    """Require a finished short event, usable room tone and a separate phrase."""
    if not eligible(left) or not eligible(right) or x.shape[1] != 2:
        return None
    if any(live.get(k) != right.get(k) for k in ("prompt", "continuation")):
        return None
    if not re.fullmatch(r"[\u3400-\u9fff]{5,}[。！？]?", right["text"]):
        return None
    lo, on, end, hi = span
    if not (480 <= on <= 960 and 3040 <= end-on <= 4320 and hi == 5760):
        return None
    e = np.mean(x[:16000].astype(float).reshape(-1, 160, 2)**2, axis=1)
    # End must be real, with no ramp into the start of the next word.
    if e[end//160:hi//160].max() >= 10**-4.2:
        return None
    onset = next((i*160 for i in range(hi//160, len(e)-2)
                  if e[i:i+3].min() > 10**-3.8), None)
    donor = x[hi+320:hi+320+hi-lo]
    if (onset is None or hi+320+len(donor) > onset-480
            or np.abs(donor).max() > .013
            or (donor.astype(float)**2).mean(axis=0).min() < 1e-10):
        return None
    w = np.ones(hi-lo)
    w[:on-lo] = np.linspace(0, 1, on-lo)
    w[end-lo:] = np.linspace(1, 0, hi-end)
    y = x.copy()
    y[lo:hi] = x[lo:hi]*(1-w[:, None]) + donor*w[:, None]
    return y


def _join_release_power(x, span, left, right, live):
    """Only shape an existing release. Never mix, move or repeat samples."""
    if (x.shape[1] != 2 or len(x) < 28800 or not eligible(left)
            or not eligible(right) or live.get("continuation") is not False
            or not re.fullmatch(r"[\u3400-\u9fff]{5,}[。！？]?", right["text"])):
        return None
    _, on, end, hi = span
    if not (480 <= on <= 960 and 1280 <= end-on <= 2400
            and hi-end == 2080 and hi <= 4960):
        return None
    # A separate later phrase must follow a real quiet interval.
    frames = x[:28800].astype(float).reshape(-1, 160, 2)
    e = (frames**2).mean(axis=1)
    a, b = end//160, hi//160
    if (e[a:b].max() >= 10**-4.2 or e[b:b+48].max() >= 10**-5
            or np.abs(x[end:hi]).max() > .015):
        return None
    if not any(e[k:k+3].min() > 10**-3.8 for k in range(b+48, len(e)-2)):
        return None
    # Require a decaying tail in both channels, not a new foreground event.
    tail, bed = e[a:b], e[b:b+13]
    if (bed.min() < 1e-10 or bed.max() > 4e-6
            or (bed.max(0) > 12*bed.min(0)).any()
            or (tail.max(1) > 4*tail.min(1)).any()
            or (tail[1:] > 4*tail[:-1]).any()
            or (tail[7:].max(0) > tail[:7].mean(0)).any()):
        return None
    early, late, quiet = tail[:7].mean(0), tail[7:].mean(0), bed.mean(0)
    if (early < 3*late).any() or (late < 1.5*quiet).any():
        return None
    # Change only the exponent of the old, monotonic stereo gain ramp.
    return float(np.clip(np.log2((early/quiet).min())*.65, 1.5, 2.5))


def propose_audio(
    current,
    previous,
    plan,
    state,
    clock,
    live,
    mixed,
    narration,
    visual,
    special,
    enabled=False,
    protect_long_onset=False,
    review_isolated_prefix=False,
    delivered_text=None,
    shape_join_release=False,
    verify_scoped_framing=False,
):
    if enabled is not True:
        return None
    if any(v is not False for v in (mixed, narration, visual, special)):
        return None
    try:
        a = current["waveform"]
        b = previous["waveform"]
        sr = current["sample_rate"]
        if type(sr) != int or sr != previous["sample_rate"] or sr != 32000:
            return None
        if (
            a.ndim != 3
            or b.ndim != 3
            or a.shape[:2] != b.shape[:2]
            or a.shape[0] != 1
            or a.shape[1] not in (1, 2)
        ):
            return None
        c = read_json(clock)
        p = read_json(plan)
        h = read_json(state)
        s = read_json(live)
        i = c["segment_index"]
        r = p["segments"][i]
        if type(i) != int or i < 1:
            return None
        if len(h["paths"]) != i or len(set(h["paths"])) != i:
            return None
        if c["clock"] != "cumulative_video_24fps_32000hz":
            return None
        if any(
            r[k] != s[k]
            for k in (
                "segment_index",
                "shot",
                "text",
                "speaker_units",
                "native_audio",
                "source_blocks",
                "visual_only",
                "source_metadata",
                "action_provenance",
            )
        ):
            return None
        if s.get("guide_enabled") is not False or s.get("carry_image") is not False:
            return None
        if a.shape[-1] > sr * 30 or b.shape[-1] != round(c["output_start"] * sr / 24):
            return None
        if not a.is_floating_point() or not b.is_floating_point():
            return None
        tail = b[0, :, -2560:].detach().cpu().numpy().T
        x = a[0].detach().cpu().numpy().T
        span = assess(
            p,
            h,
            c,
            tail,
            x,
            sr,
            mixed,
            narration,
            visual,
            special,
            previous_samples=b.shape[-1],
        )
        if not span or not np.isfinite(x).all():
            return None
        if review_isolated_prefix is True and protect_long_onset is True:
            if not _only_scripted_line(p["segments"][i-1], r, s, delivered_text,
                                       verify_scoped_framing):
                return None
        lo, on, end, hi = span
        capped = protect_long_onset is True and hi >= round(sr * 0.180)
        if capped:
            if review_isolated_prefix is not True:
                return None
            y = _clean_prefix(x, span, p["segments"][i-1], r, s)
            if y is None:
                return None
        else:
            y = x.copy()
            floor = 0.012 if end <= round(sr * 0.09) else 0.035
            y[lo:on] *= np.linspace(1, floor, on - lo)[:, None]
            y[on:end] *= floor
            y[end:hi] *= np.linspace(floor, 1, hi - end)[:, None]
            if (shape_join_release is True and protect_long_onset is True
                    and review_isolated_prefix is True):
                power = _join_release_power(x, span, p["segments"][i-1], r, s)
                if power is not None:
                    gain = floor + (1-floor)*np.linspace(0, 1, hi-end)**power
                    y[end:hi] = x[end:hi]*gain[:, None]
        candidate = dict(current, waveform=a.new_tensor(y.T[None]))
        probes = (
            [current]
            + [dict(current, waveform=a[..., v * 32 :].clone()) for v in (190, 250)]
            + [candidate]
        )
        if capped:
            return _PrefixReview((r["text"], current, candidate)), probes
        return r["text"], probes
    except (
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        AttributeError,
        RuntimeError,
        OverflowError,
        RecursionError,
    ):
        return None



class _TextReview:
    """Only produced for an opt-in, fully checked probe."""
    def __init__(self, review, texts):
        self.review = review
        self.texts = texts


def _local_medium():
    import hashlib
    from pathlib import Path
    import folder_paths
    import whisper

    # Only use the installed official checkpoint. Never trigger a download.
    roots = []
    for key in ("stt_whisper", "whisper", "stt"):
        try:
            for path in folder_paths.get_folder_paths(key):
                roots.append(Path(path) / "whisper" if key == "stt" else Path(path))
        except KeyError:
            continue
    roots.append(Path(folder_paths.models_dir) / "whisper")
    path = next((p / "medium.pt" for p in roots if (p / "medium.pt").is_file()), None)
    if path is None:
        return None
    expected = whisper._MODELS["medium"].split("/")[-2]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        return None
    return whisper.load_model(str(path), device="cpu")


def _read_join(model, path, pcm):
    import math
    import soundfile as sf

    sf.write(str(path), pcm, 32000, subtype="PCM_16")
    result = model.transcribe(
        str(path), language="zh", initial_prompt="普通话，简体中文。",
        word_timestamps=False, temperature=0, fp16=False, verbose=None)
    segments = result["segments"]
    if len(segments) != 1:
        return None
    seg = segments[0]
    if (seg["temperature"] != 0
            or not all(math.isfinite(seg[k]) for k in
                       ("no_speech_prob", "avg_logprob", "compression_ratio"))
            or seg["no_speech_prob"] >= 0.5 or seg["avg_logprob"] < -0.6
            or seg["compression_ratio"] > 2.0):
        return None
    return result["text"], seg["text"]


def _onset_views(model, path, pcm, previous, review, key):
    """Check both sides with real quiet context and a separate silent lead-in."""
    lead = previous["waveform"][0, :, -1280:].detach().cpu().numpy().T
    if (lead.shape != (1280, 2) or not np.isfinite(lead).all()
            or np.max(np.abs(lead)) > .013):
        return None
    agreed = None
    for context in (lead, np.zeros((16000, 2), dtype=pcm.dtype)):
        pair = _read_join(model, path, np.concatenate((context, pcm)))
        if pair is None or not all(review.matches(key, value) for value in pair):
            return None
        if norm(pair[0]) != norm(pair[1]):
            return None
        if agreed is not None and norm(pair[0]) != norm(agreed):
            return None
        agreed = pair[0]
    return agreed


def _review_device():
    """Only use a previously initialized CUDA device with ample free memory."""
    import torch

    try:
        if (torch.cuda.is_initialized() is not True
                or torch.is_autocast_enabled() is not False
                or torch.get_float32_matmul_precision() != "highest"):
            return None
        matmul = torch.backends.cuda.matmul
        cudnn = torch.backends.cudnn
        # Both the encoder convolutions and the matrix operations must
        # already disallow reduced precision. Never change global flags.
        if matmul.allow_tf32 is not False or cudnn.allow_tf32 is not False:
            return None
        absent = object()
        conv = getattr(cudnn, "conv", absent)
        mm_mode = getattr(matmul, "fp32_precision", absent)
        # Legacy PyTorch exposes neither backend precision selector.
        # Once either is present, require a complete, explicit pair.
        if conv is not absent or mm_mode is not absent:
            conv_mode = getattr(conv, "fp32_precision", absent)
            if (type(mm_mode) is not str or mm_mode != "ieee"
                    or type(conv_mode) is not str or conv_mode != "ieee"):
                return None
        device = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(device)
        # FP32 medium weights take ~3 GiB. Exclude cached allocations.
        if (type(device) is not int or device < 0
                or type(free) is not int or type(total) is not int
                or free < (13 << 29) or free > total):
            return None
        return torch.device("cuda", device)
    except (AttributeError, RuntimeError, TypeError, ValueError, AssertionError, OSError):
        return None


def _confirm_text(review, clips, previous=None, *, prefer_cuda=False):
    """Single local model lifetime. Every uncertainty requests the wired verifier."""
    import tempfile
    from pathlib import Path
    import folder_paths

    prefix = isinstance(review, _PrefixReview)
    target = norm(review.review[0] if prefix else review[0])
    if not target or len(clips) != 4:
        return None
    for item in clips:
        wave = item["waveform"]
        if (item["sample_rate"] != 32000 or wave.ndim != 3 or wave.shape[0] != 1
                or wave.shape[1] not in (1, 2) or not 9600 <= wave.shape[2] <= 320000):
            return None
    model = _local_medium()
    if model is None:
        return None
    if prefer_cuda is True:
        device = _review_device()
        if device is not None:
            model = model.to(device)
    texts = []
    recovered = False
    with tempfile.TemporaryDirectory(dir=folder_paths.get_temp_directory()) as folder:
        path = Path(folder) / "review.wav"
        for key, item in zip(PPCDialogueJoinReview.keys, clips):
            pcm = item["waveform"][0].detach().cpu().numpy().T
            if not np.isfinite(pcm).all():
                return None
            pair = _read_join(model, path, pcm)
            if pair is None:
                return None
            if (prefix and previous is not None and key == "full"
                    and all(review.matches("after", value) for value in pair)):
                # Only an exact clean reading can mask the initial event here.
                # Confirm the same extra syllable in both contexts, and keep
                # both original short probes and the unshifted preview checks.
                extra = _onset_views(model, path, pcm, previous, review, key)
                if extra is None:
                    return None
                texts.append(extra)
                recovered = True
                continue
            if prefix:
                if (not all(review.matches(key, value) for value in pair)
                        or norm(pair[0]) != norm(pair[1])):
                    return None
            elif any(norm(value) != target for value in pair):
                return None
            if recovered and key == "after":
                if _onset_views(model, path, pcm, previous, review, key) is None:
                    return None
            texts.append(pair[0])
    return _TextReview(review, tuple(texts))


class PPCDialogueJoinProbe:
    @classmethod
    def INPUT_TYPES(cls):
        required = {k: ("AUDIO",) for k in ("current", "previous")}
        required.update(
            {
                k: ("STRING", {"forceInput": True})
                for k in ("plan", "state", "clock", "live")
            }
        )
        required.update(
            {
                k: ("BOOLEAN", {"forceInput": True})
                for k in ("mixed", "narration", "visual", "special")
            }
        )
        required["enabled"] = ("BOOLEAN", {"default": False})
        return {
            "required": required,
            "optional": {
                "protect_long_onset": ("BOOLEAN", {"default": False}),
                "local_text_review": ("BOOLEAN", {"default": False}),
                "review_isolated_prefix": ("BOOLEAN", {"default": False}),
                "delivered_text": ("STRING", {"forceInput": True}),
                "verify_onset_context": ("BOOLEAN", {"default": False}),
                "prefer_cuda_review": ("BOOLEAN", {"default": False}),
                "shape_join_release": ("BOOLEAN", {"default": False}),
                "verify_scoped_framing": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("PPC_JOIN_REVIEW", "AUDIO", "AUDIO", "AUDIO", "AUDIO")
    RETURN_NAMES = ("review", "original", "after_190ms", "after_250ms", "preview")
    FUNCTION = "inspect_join"
    CATEGORY = "PPC/audio"

    def inspect_join(self, **kwargs):
        local = kwargs.pop("local_text_review", False)
        context = kwargs.pop("verify_onset_context", False)
        fast = kwargs.pop("prefer_cuda_review", False)
        probe = propose_audio(**kwargs)
        x = kwargs["current"]
        if not probe:
            return (("", x, x), x, x, x, x)
        text, clips = probe
        review = text if isinstance(text, _PrefixReview) else (text, x, clips[-1])
        if local is True and kwargs.get("protect_long_onset") is True:
            try:
                if fast is True:
                    previous = (kwargs["previous"] if context is True
                                and isinstance(review, _PrefixReview) else None)
                    checked = _confirm_text(review, clips, previous, prefer_cuda=True)
                elif context is True and isinstance(review, _PrefixReview):
                    checked = _confirm_text(review, clips, previous=kwargs["previous"])
                else:
                    checked = _confirm_text(review, clips)
            except (ImportError, AttributeError, KeyError, TypeError, IndexError,
                    OSError, ValueError, RuntimeError, StopIteration):
                checked = None
            if checked is not None:
                return (checked, *clips)
        return (review, *clips)


class PPCDialogueJoinReview:
    """Ask for the next transcript only after all earlier checks passed."""

    keys = ("full", "short1", "short2", "after")

    @classmethod
    def INPUT_TYPES(cls):
        required = {"review": ("PPC_JOIN_REVIEW",)}
        for k in cls.keys:
            required[k] = ("STRING", {"forceInput": True, "lazy": True})
        return {"required": required}

    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")
    FUNCTION = "choose"
    CATEGORY = "PPC/audio"

    def check_lazy_status(self, review, **values):
        if isinstance(review, _TextReview):
            return []
        if isinstance(review, _PrefixReview):
            for k in self.keys:
                if values.get(k) is None:
                    return [k]
                if not review.matches(k, values[k]):
                    return []
            return []
        expected = norm(review[0])
        if not expected:
            return []
        for k in self.keys:
            if values.get(k) is None:
                return [k]
            if norm(values[k]) != expected:
                return []
        return []

    def choose(self, review, **values):
        if isinstance(review, _TextReview):
            values = dict(zip(self.keys, review.texts))
            review = review.review
        if isinstance(review, _PrefixReview):
            _, original, candidate = review.review
            if all(review.matches(k, values.get(k)) for k in self.keys):
                return candidate, True
            return original, False
        expected, original, candidate = review
        text = norm(expected)
        if text and all(norm(values.get(k)) == text for k in self.keys):
            return candidate, True
        return original, False


NODE_CLASS_MAPPINGS = {
    c.__name__: c for c in (PPCDialogueJoinProbe, PPCDialogueJoinReview)
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PPCDialogueJoinProbe": "PPC Dialogue Join Probe",
    "PPCDialogueJoinReview": "PPC Dialogue Join Review",
}
