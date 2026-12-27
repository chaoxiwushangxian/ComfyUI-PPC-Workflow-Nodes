"""Opt-in level transition for continuous quiet instrumental backing on a silent cut."""

import json
import torch
import numpy as np
import re


# Permit a single positive, low-level score description. Any other music
# direction in the source or the rendered prompt takes precedence.
_SCORE = re.compile(
    r"(?im)^non_diegetic_music:\s*"
    r"(?P<description>(?:soft|quiet|light|gentle|low[- ]volume)"
    r"(?:,? (?:upbeat|calm|soft|gentle|quiet|ambient))? instrumental (?:music|BGM)"
    r"(?: at low volume)?(?: throughout)?,? mixed beneath "
    r"(?:the (?:(?:female|male) )?voice and )?"
    r"(?:the environment|(?:natural|ambient|physical|location) sounds|physical Foley|room tone)"
    r"(?: so the dialogue stays clear)?\.)\s*\Z"
)
_OTHER = re.compile(
    r"(?i)non_diegetic_music|\b(?:music\w*|BGM|soundtrack|score|instrumental|"
    r"fade\w*|fading|cut[s]? out|mute\w*|muting|silence|decrescendo|diminuendo)\b"
    r"|配乐|音乐|淡出|淡入|静音|消音|停播|渐隐"
)


def _score_ok(source, required=False):
    if not isinstance(source, str):
        return False
    match = _SCORE.search(source)
    if not match:
        return not required and not _OTHER.search(source)
    desc = match["description"].lower()
    if not (
        desc.startswith(("soft ", "quiet ", "low volume ", "low-volume "))
        or "at low volume" in desc
    ):
        return False
    return not _OTHER.search(source[: match.start()])


def eligible(seg, previous, compiled=None):
    if not isinstance(compiled, str) or not re.search(
        r"(?im)^\[reference generation\] Single uninterrupted indoor still life\b",
        compiled,
    ):
        return False
    if not re.search(
        r"(?im)^overall_soundscape:\s*No dialogue\.\s+(?:quiet|gentle|low|soft) room tone",
        compiled,
    ):
        return False
    if not isinstance(seg, dict) or not isinstance(previous, dict):
        return False
    if seg.get("native_audio") is not True or seg.get("visual_only") is not True:
        return False
    if (
        seg.get("source_blocks") != []
        or seg.get("speaker_units") != []
        or seg.get("text") != ""
    ):
        return False
    if any(
        seg.get(key)
        for key in (
            "guide_enabled",
            "continuation",
            "action_provenance",
            "raw_passthrough",
            "internal_split_origin",
            "boundary_image_inherit",
            "carry_image",
            "first_frame_enabled",
            "last_frame_enabled",
        )
    ):
        return False
    if (
        not previous.get("text")
        or not previous.get("speaker_units")
        or previous.get("visual_only") is not False
    ):
        return False
    if previous.get("segment_index", -2) + 1 != seg.get("segment_index"):
        return False
    meta = seg.get("source_metadata") or {}
    if not isinstance(meta, dict) or previous.get("source_metadata") != meta:
        return False
    tail = meta.get("tail", "")
    text = seg.get("prompt", "")
    if not isinstance(text, str) or not isinstance(tail, str):
        return False
    if not (
        _score_ok(tail, True)
        and _score_ok(text)
        and _score_ok(compiled)
        and _score_ok(meta.get("header", ""))
    ):
        return False
    if re.search(
        r"(?i)(?:<Audio|<Video|<d>|\b(?:whisper\w*|narrator|voice[- ]?over|off[- ]?screen voice|swell\w*|louder|crescendo|builds?|fade|lyrics|vocals?|sings?|singing|cue|music (?:rises|starts|stops|begins)|dramatic|sting|applause|clap\w*|tap\w*|knock\w*|impact|sfx|sound bridge|no music|no background music|without music|breathing)\b|配乐|旁白|对白|敲击|音效)",
        text + "\n" + tail + "\n" + compiled,
    ):
        return False
    if re.search(
        "(?i)(?:\\b(?:bells?|chimes?|click\\w*|clinks?|ding|doorbell|alarm|footsteps?|crash\\w*|glass breaking|drum\\w*|bang\\w*|beep\\w*|ding-dong|bark\\w*|pop|splash\\w*|ringing|sound effects?|voice[ -]?over|off[ -]?camera (?:voice|speech)|narration|shout\\w*|croon\\w*|screams?|breath|sigh\\w*|musical accent|music enters|audio bridge|thunder|cut to silence)\\b|<audio|<video|<d>|脚步|铃声|雷声|水声|碰撞|气口|呼吸|画外音|解说|人声|歌声|拟音|转场音|渐强|渐弱)",
        text + "\n" + tail + "\n" + compiled,
    ):
        return False
    return all(
        re.search(exp, text, re.I)
        for exp in (
            r"\bHard cut\b",
            r"\bNo dialogue\b",
            r"\b(?:stationary|remains still|motionless)\b",
            r"\b(?:quiet|gentle|low|soft) room tone(?: and faint breeze)? only\.",
        )
    )


def db(x):
    return float(10 * np.log10(1e-12 + np.mean(np.square(x, dtype=np.float64))))


def smooth(a, b, sr, *, active=False):
    if active is not True or sr != 32000:
        return b
    for x in [a, b]:
        if x.ndim != 2 or x.shape[1] != 2 or len(x) < sr or x.dtype != np.float32:
            return b
    pre = a[-sr:]
    post = b[:sr]
    if not np.isfinite(pre).all() or not np.isfinite(post).all():
        return b
    history = [db(t) for t in np.split(pre, 20)]
    ref = np.median(history[-4:])
    bins = np.array([db(t) for t in np.split(post, 20)])
    # Ignore isolated impacts, digital silence, already even joins and ongoing loud speech.
    if (
        not -52 <= ref <= -28
        or max(db(a[-min(len(a), 3 * sr) :]), max(history)) - ref < 9
        or max(history[-4:]) - min(history[-4:]) > 9
    ):
        return b
    if (
        np.percentile(bins, 25) - ref < 10
        or db(post[: sr // 4]) - ref < 10
        or bins.max() - np.median(bins) > 10
    ):
        return b
    depth = min(12, db(post[: sr // 4]) - ref - 4)
    y = b.copy()
    # Linked channels, smooth return to unity. Never touch preceding speech.
    t = np.linspace(0, 1, sr)
    e = (0.5 + 0.5 * np.cos(np.pi * t)) * np.minimum(t / 0.004, 1)
    y[:sr] *= np.power(10, -depth * e[:, None] / 20)
    return y


# Quieting an entire stereo mix is narrow in scope. Each sentence must
# match a complete declarative or compiler clause. A match in a prefix
# cannot grant permission to alter unknown directions later in the shot.
_ITEM = (
    r"(?:(?:red|blue|green|black|gray|grey|white|yellow|pink|silver|gold|"
    r"small|large|round|square|rectangular|sealed|full|empty|glass|paper|ceramic|"
    r"plastic|printed|wooden|metal|leather|cosmetic|detergent|coffee|tea|water|"
    r"food|soap|fabric|product|original|plain|transparent) ){0,5}"
    r"(?:object|item|product|package|container|bag|pouch|box|bottle|can|tumbler|"
    r"vase|bowl|jar|mug|cup|kettle|plate|tray|pan|carton|pen|book|tablet|shoe)"
)
_SURFACE = r"(?:table|desk|counter|shelf|floor|surface|stand|bench|base)"
_PLACE = (
    r"(?:a |an |the )?(?:(?:quiet|bright|indoor|small|daylight|pottery|"
    r"tea|living|dining|modern|sunlit|plain|home|white) ){0,4}"
    r"(?:studio|home|room|kitchen|interior|office|shop|workshop)"
)
_PART = r"(?:(?:curved|printed|round|flat|closed) )?(?:label|cap|lid|rim|base|handle|shape|edge|logo)"
_PARTS = _PART + rf"(?:(?:, | and ){_PART}){{0,5}}"
_VIEW = (
    rf"(?:a |the )?(?:full[- ]frame )?(?:close-up|still life|detail shot) of "
    rf"(?:a |the )?{_ITEM}(?: from picture)?"
    rf"(?: (?:upright|standing|resting))?(?: on (?:the |a |its ){_SURFACE})?"
)
_LIGHT = r"(?:soft |natural |bright |gentle )?(?:daylight|window light|studio lighting|light)"
_STILL = (
    rf"(?:the |a |this ){_ITEM} (?:is|stays|remains) "
    r"(?:stationary|motionless|still)(?: on its base)?"
    r"(?: and fully visible(?: from the first instant)?)?"
    rf"(?:,? including (?:the |its ){_PARTS})?"
)
_LABEL = (
    rf"(?:declared visual reference: )?picture (?:registers|shows|depicts) "
    rf"(?:the |a |an )?{_ITEM}(?: with (?:its |a |the ){_PARTS})?"
)
_KEEP = (
    rf"(?:keep|preserve) (?:the )?(?:original |same )?(?:{_ITEM} )?{_PARTS}"
)
_CAPTION = (
    r"(?:subtitles|captions|dialogue transcription|translated text|title cards|"
    r"lower thirds|speech bubbles|overlay text|watermarks)"
)
_APPEARANCE = frozenset("""
a an and with long short shoulder length round thick bright light polka dot
hair glasses hat scarf dress sleeves jacket shirt leather linen cotton wool top
black white green yellow red blue brown gray grey pink dark rust colored
striped plain dark silver beige gold cream orange frame rimmed
""".split())


def _role(line):
    m = re.fullmatch(
        r"subject, (?:a |an )?(?:woman|man|presenter|speaker|host) with "
        r"([a-z ,\-]{1,280}); (?:her|his|their) identity and wardrobe "
        r"are referenced from picture", line,
    )
    return m is not None and set(re.findall("[a-z]+", m[1])) <= _APPEARANCE


def _visual_scope(text, stage):
    if not isinstance(text, str) or not text.strip() or len(text) > 30000:
        return False
    if not text.isascii() or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text):
        return False
    if stage != "header":
        if text.count("overall_soundscape:") != 1:
            return False
        text = text.split("overall_soundscape:")[0]
    # Keep headings as boundaries. Time and slot markers must be well formed.
    text = re.sub(r"<(Picture|Subject) [1-9]>", r"\1", text)
    text = re.sub(r"(?<=Subject) \(S[1-9]\)", "", text)
    text = text.replace("[reference generation]", "reference generation")
    seen = set()
    body = stage == "compiled" and "detailed_description:" not in text
    cut = static = intro = False
    last_role = False
    for row in text.splitlines():
        row = " ".join(row.lower().split())
        if not row:
            continue
        if row in ("subject_definitions:", "summary:", "retention_analysis:", "detailed_description:"):
            if row in seen or body or (row == "detailed_description:" and stage == "header"):
                return False
            seen.add(row)
            body = row == "detailed_description:"
            last_role = False
            continue
        if body and re.fullmatch(
            r"\[shot [1-9]\d?\] from \d{2}:\d{2}\.\d{3} to \d{2}:\d{2}\.\d{3},", row
        ):
            if "time" in seen:
                return False
            seen.add("time")
            continue
        if not row.endswith("."):
            return False
        for line in (s.strip() for s in row[:-1].split(".")):
            if not line or len(line) > 640:
                return False
            role_before, last_role = last_role, False
            if not body:
                if re.fullmatch(_LABEL, line) or re.fullmatch(_KEEP, line):
                    continue
                if stage != "compiled" and _role(line):
                    last_role = True
                    continue
                if role_before and re.fullmatch(
                    r"(?:she|he) speaks in natural(?:, crisp)? (?:english|mandarin|chinese)", line
                ):
                    continue
                if stage != "compiled" and any(re.fullmatch(p, line) for p in (
                    r"(?:a |an )?(?:daylight )?(?:studio|indoor|product) (?:view|scene|presentation)",
                    rf"(?:(?:a|an|two|three|four) )?(?:(?:vertical|horizontal) )?"
                    rf"(?:daylight )?(?:product (?:presentation|demonstration)|shots?)(?: in {_PLACE})?",
                    r"declared uploaded references, with their original user roles: picture(?:, picture){0,8}",
                    r"do not insert reference stills or detail cards as shots",
                    r"maintain consistent framing and action direction at authored scene "
                    r"boundaries where compatible with the camera instructions",
                    r"preserve the same person, facial proportions, age, hair, clothing and accessories",
                    r"compare all references assigned to each identity together",
                    r"scene references supply scenery only",
                    r"maintain continuous motion within each authored take",
                )):
                    continue
            if stage == "compiled":
                if re.fullmatch(
                    rf"reference generation single uninterrupted indoor still life(?: in {_PLACE})?", line
                ):
                    if intro:
                        return False
                    intro = True
                    continue
                if any(re.fullmatch(p, line) for p in (
                    r"(?:the )?(?:entire )?composition is established at the first instant "
                    r"and remains unchanged",
                    r"use the reference for the physical object only",
                    r"generate the full scene with its natural contact shadow and material texture",
                    r"exclude source-image subtitles, screen captions, title cards, "
                    r"playback controls, search boxes and player interfaces",
                    r"physical product labels and scene signage requested by the user "
                    r"remain part of the scene",
                    rf"in {_PLACE}, {_VIEW}",
                    r"(?:throughout this locked view, )?the resting object alone occupies the foreground",
                    r"its base stays flush with the surface in precisely the same position, fully unobstructed",
                    r"the space around it stays empty",
                    r"realistic (?:smartphone |studio )?photography",
                    rf"the video frames remain entirely clean, with no {_CAPTION}"
                    rf"(?:(?:, |, or | or ){_CAPTION}){{0,12}} at any time",
                )):
                    continue
            if body and stage == "prompt":
                if re.fullmatch(rf"hard cut(?: to {_VIEW})?", line):
                    if cut:
                        return False
                    cut = True
                    continue
                if any(re.fullmatch(p, line) for p in (
                    r"no dialogue(?: and no on-screen mouth movement)?"
                    r"(?:; no (?:face, )?hands(?: or (?:lips|faces))? are visible)?",
                    r"(?:gentle|soft|low|quiet) room tone(?: and faint breeze)? only",
                    r"follow the chosen total duration, the authored actions, their exact "
                    r"lines and the intentional pauses",
                )):
                    continue
            if body and re.fullmatch(rf"stationary|motionless|{_STILL}", line):
                static = True
                continue
            if body and (re.fullmatch(_LIGHT, line) or re.fullmatch(
                rf"the {_ITEM} stays inside frame(?: including (?:its |the ){_PARTS})?", line
            )):
                continue
            return False
    if stage == "prompt":
        return cut and static
    if stage == "compiled":
        return intro
    return True


def _previous_scope(prev, raw):
    """Do not carry an unreviewed direction across a cut."""
    if "prompt" not in prev:
        return False
    prior = prev["prompt"]
    if not isinstance(prior, str) or len(prior) > 30000:
        return False
    if prior.count("overall_soundscape:") != 1 or prior.count("detailed_description:") != 1:
        return False
    prefix, sound = prior.split("overall_soundscape:")
    header, body = prefix.split("detailed_description:")
    if header != raw["prompt"].split("detailed_description:")[0]:
        return False
    direction = (
        "Generate the requested native audio and only the exact specified dialogue. "
        "Treat every supplied dialogue block above as a verbatim script. "
        "Speak every word once, in order; preserve short words and particles. "
        "After the final scripted word, finish with natural silent breathing or the "
        "requested ambience. Do not invent a sign-off, greeting, filler, repetition, or extra line."
    )
    base = " ".join(prev["source_metadata"]["tail"].split())
    if " ".join(sound.split()) not in (base, direction + " " + base):
        return False
    block = re.fullmatch(
        r"\s*\[Shot [1-9]\d?\] From \d{2}:\d{2}\.\d{3} to \d{2}:\d{2}\.\d{3},"
        r"\s*([^<>]*(?:<Picture [1-9]>[^<>]*)?)"
        r"<Subject ([1-9])> \(S\2\) speaks in (?:Mandarin|English), pace: natural: "
        r"<d>(?:\[(?:Chinese|English)\])?([^<>]+)</d>\s*"
        r"(?:Follow the chosen total duration, the authored actions, their exact lines "
        r"and the intentional pauses\.)?\s*", body,
    )
    if not block or block[3].strip() != prev.get("text"):
        return False
    view = " ".join(block[1].split())
    if view.isascii():
        extra = {
            "chest", "head", "shoulders", "looks", "straight", "into", "host",
            "smiles", "gently", "directly", "viewer", "presenter", "static",
            "eye", "makes", "lens", "tight", "speaker", "softly", "nods",
        }
        view = re.sub(r"<Picture [1-9]>", "picture", view)
        return bool(re.fullmatch("[a-zA-Z., -]+", view)) and (
            set(re.findall("[a-z]+", view.lower())) <= extra | {
                "a", "the", "man", "woman", "male", "female", "from", "picture",
                "at", "with", "and", "camera", "contact", "medium", "shot",
                "close", "up", "portrait", "faces",
            }
        )
    return bool(re.fullmatch(
        r"(?:近景|中近景|中景|特写)[，,](?:男|女)?(?:主持人|演员|讲解员)"
        r"(?:正视镜头|面带微笑|看向镜头|目视镜头)"
        r"(?:[，,](?:轻轻点头|微笑|目视镜头|看向镜头))?。", view,
    ))


def _timing_scope(plan, index, compiled):
    """Authored ranges and the rendered per-shot clock use different origins."""
    parts = plan["segments"]
    if type(index) is not int or not 0 < index < len(parts):
        return False
    if type(plan.get("count")) is not int or plan["count"] != len(parts):
        return False
    timed = "duration_estimate" in plan
    if timed:
        est = plan["duration_estimate"]
        shots = est.get("shots")
        if (not isinstance(shots, list) or len(shots) != len(parts)
                or est.get("decision") != "estimate_applied"
                or est.get("clock_source") != "prompt_estimate_causal_v3"):
            return False

    def matches(prompt, first, stop, mandatory, number=1):
        if not isinstance(prompt, str):
            return False
        tags = re.findall(r"(?i)\[shot\b", prompt)
        if not tags:
            return not mandatory
        line = re.search(
            r"(?m)^\[Shot ([1-9]\d?)\] From (\d{2}):([0-5]\d)\.(\d{3}) "
            r"to (\d{2}):([0-5]\d)\.(\d{3}),[ \t]*\r?$", prompt,
        )
        if len(tags) != 1 or not line or int(line[1]) != number:
            return False
        values = [int(group) for group in line.groups()[1:]]
        start = values[0] * 60000 + values[1] * 1000 + values[2]
        end = values[3] * 60000 + values[4] * 1000 + values[5]
        return end > start and (start, end) == (round(first * 1000), round(stop * 1000))

    def aligned(a, b):
        return type(a) in (float, int) and type(b) in (float, int) and abs(a - b) < 1e-8

    frame = 0
    last = 0
    for j, row in enumerate(parts):
        count = row.get("keep_count")
        if (type(count) is not int or count <= 0
                or not _strict_same(row.get("output_start"), frame)
                or not _strict_same(row.get("shot"), j)
                or not _strict_same(row.get("segment_index"), j)):
            return False
        first, stop = frame / 24, (frame + count) / 24
        if timed:
            shot = shots[j]
            first, stop = shot.get("source_start"), shot.get("source_end")
            if (type(first) not in (float, int) or type(stop) not in (float, int)
                    or not 0 <= first < stop <= 120 or not aligned(last, first)
                    or not _strict_same(shot.get("shot"), j)
                    or not _strict_same(shot.get("frames"), count)
                    or not _strict_same(shot.get("output_start"), frame)
                    or shot.get("source_local_clock") is not False
                    or not aligned(shot.get("source_global_origin"), first)
                    or not aligned(shot.get("planned_seconds"), count / 24)
                    or not aligned(row.get("measured_seconds"), count / 24)):
                return False
            if j == index - 1:
                data = row.get("action_provenance")
                spans = shot.get("rows")
                if (type(data) is not list or len(data) != 1 or type(spans) is not list
                        or len(spans) != 1 or not all(
                            matches(data[0].get(k), first, stop, True, j + 1)
                            for k in ("original_action", "reference_mapped_action")
                        )):
                    return False
                interval = spans[0].get("source_clock")
                if (type(interval) is not list or len(interval) != 2
                        or not aligned(interval[0], first) or not aligned(interval[1], stop)):
                    return False
            if j == index and (shot.get("rows") != [] or not aligned(shot.get("speech_seconds"), 0)):
                return False
        elif any(k in row for k in ("measured_seconds", "model_frames", "keep_start")):
            return False
        # Each extracted prompt is renumbered from one; its timestamps remain
        # authored. The downstream reference clip uses a fresh local clock.
        if j in (index - 1, index) and not matches(row.get("prompt", ""), first, stop, timed):
            return False
        frame += count
        last = stop
    # The schedule is cumulative even when no estimate was needed.  A
    # minimal plan may omit its totals, but cannot provide a partial pair,
    # contradict the segments or silently introduce another time basis.
    fields = {"schema", "count", "segments"}
    totals = {"output_frames", "actual_seconds"}
    if timed:
        fields |= {"mode", "requested_seconds", "max_seconds", "duration_estimate"}
    if timed or totals.intersection(plan):
        fields |= totals
        if (not _strict_same(plan.get("output_frames"), frame)
                or not aligned(plan.get("actual_seconds"), frame / 24)):
            return False
    if set(plan) != fields or frame > 120 * 24:
        return False
    if timed:
        upper, nominal = plan.get("max_seconds"), plan.get("requested_seconds")
        windows = est.get("windows")
        if (plan.get("mode") != "without_voice"
                or type(upper) not in (float, int) or not frame / 24 <= upper <= 120
                or type(nominal) not in (float, int) or not 0 < nominal <= 120
                or not aligned(est.get("selected_upper_seconds"), upper)
                or not aligned(est.get("nominal_requested_seconds"), nominal)
                or est.get("native_final_audio_measured") is not False
                or est.get("budget_sufficient") is not True
                or est.get("fallback_reasons") != []
                or not isinstance(windows, list) or len(windows) != len(parts)):
            return False
        required = 0
        for shot, window, seg in zip(shots, windows, parts):
            sources = seg.get("source_blocks")
            if (type(sources) is not list or any(type(x) is not int or x < 0 for x in sources)
                    or "source_blocks" in shot
                    or not _strict_same(window, dict(shot, source_blocks=sources))
                    or not _strict_same(shot["rows"] and [
                        row["source_block"] for row in shot["rows"]
                    ], sources)
                    or not _strict_same(seg.get("model_frames"), seg["keep_count"])
                    or not _strict_same(seg.get("keep_start"), 0)):
                return False
            value = shot.get("estimated_seconds")
            if type(value) not in (float, int) or not 0 < value <= 120:
                return False
            required += value
        if not aligned(required, est.get("estimated_required_seconds")):
            return False
    return matches(compiled, 0, parts[index]["keep_count"] / 24, timed)




def _previous_actions(prev, raw):
    """The validated action prefix and dialogue must be the ones actually used."""
    metadata = raw.get("source_metadata")
    if type(metadata) is not dict or set(metadata) != {"header", "tail"}:
        return False
    if "action_provenance" not in prev:
        return False
    items = prev["action_provenance"]
    if type(items) is not list or len(items) != 1:
        return False
    item = items[0]
    if not isinstance(item, dict) or set(item) != {
        "source_block", "original_action", "reference_mapped_action",
        "raw_dialogue", "numeric_speech_times_advisory",
    }:
        return False
    src = item["source_block"]
    if (type(src) is not int or src < 0 or item["numeric_speech_times_advisory"] is not False
            or src != 0 or prev.get("shot") != 0 or prev.get("segment_index") != 0
            or not _strict_same(prev.get("source_blocks"), [src])):
        return False
    units = prev.get("speaker_units")
    if type(units) is not list or len(units) != 1 or not isinstance(units[0], dict):
        return False
    unit = units[0]
    if (not _strict_same(unit.get("source_block"), src)
            or unit.keys() != {"subject", "source_block", "voice"}
            or unit.get("voice") is not None):
        return False
    text = prev.get("prompt")
    if not isinstance(text, str) or text.count("detailed_description:") != 1:
        return False
    body = text.split("detailed_description:")[1].split("overall_soundscape:")[0].strip()
    if body.count("<d>") != 1 or body.count("</d>") != 1:
        return False
    before, dialogue = body.split("<d>")
    source = item["original_action"]
    if (not isinstance(source, str) or not source.strip()
            or source != item["reference_mapped_action"]
            or before != source.strip("\r\n")
            or item["raw_dialogue"] != "<d>" + dialogue.split("</d>")[0] + "</d>"):
        return False
    person = re.search(r"<Subject ([1-9])> \(S\1\) speaks in ", before)
    return bool(person and str(unit.get("subject")) == person[1]
                and type(unit.get("subject")) in (int, str))




def _picture_free_header(headers):
    """Allow one unambiguous setting, with no new scope in either projection."""
    def normalized(value):
        return " ".join(value.lower().split())

    raw, prev, here = map(normalized, headers)
    if prev != here or prev not in ("", raw):
        return False
    # Validate the whole statement. Even consistent copies of a second
    # location do not establish which recording ambience belongs here.
    setting = (
        r"(?:(?:a |an )?(?:daylight )?(?:studio|indoor|product) "
        r"(?:view|scene|presentation)|"
        rf"(?:(?:a|an|two) )?(?:(?:vertical|horizontal) )?"
        rf"(?:daylight )?(?:product (?:presentation|demonstration)|shots?)(?: in {_PLACE})?)"
    )
    return bool(re.fullmatch(
        setting + r"\.(?: (?:preserve|keep) (?:the )?(?:original |same )?shape\.)?",
        raw,
    ))


def _picture_free_body(prompt):
    """Accept one complete visual interval followed by one sound policy.

    The minimal compiler projects only the sound policy and a neutral view.
    An extra command cannot be recovered from that projection. Consume the
    entire description here, not just its last matching sound directive.
    """
    if not isinstance(prompt, str) or len(prompt) > 30000:
        return False
    head, sep, value = prompt.partition("detailed_description:")
    body, tail, _ = value.partition("overall_soundscape:")
    if not sep or not tail:
        return False
    # The clock is separately checked against the plan's global offset.
    body = re.sub(
        r"\A\s*\[Shot [1-9]\d?\] From \d{2}:[0-5]\d\.\d{3} "
        r"to \d{2}:[0-5]\d\.\d{3},[ \t]*\r?\n", "", body, count=1,
    )
    clauses = " ".join(body.lower().split()).split(". ")
    if len(clauses) < 4 or clauses[0] != "hard cut":
        return False
    # Room-tone requests, action notes and the dialogue policy must be a
    # single contiguous suffix; no free-text preamble or second object.
    if not re.fullmatch(rf"stationary|motionless|{_STILL}", clauses[1]):
        return False
    offset = 2
    if re.fullmatch(_LIGHT, clauses[offset]):
        offset += 1
    rest = ". ".join(clauses[offset:])
    return rest.endswith(".") and _permitted_tail(rest[:-1], True)


def _identity_scope(prev, raw, compiled):
    """Check the original identities before dropping any numbered markers."""
    speaker = str(prev["speaker_units"][0]["subject"])
    actor = prev["source_metadata"]["header"]
    if not isinstance(actor, str):
        return False
    headers = [actor] + [r["prompt"].split("detailed_description:")[0] for r in (prev, raw)]
    groups = []
    for value in headers:
        if not isinstance(value, str):
            return False
        rows = [x.strip() for x in value.splitlines() if re.search(r"(?i)subject\b|\(s\d", x)]
        if not rows:
            groups.append(None)
            continue
        if len(rows) != 1:
            return False
        line = rows[0]
        if line.count("<Subject ") != 1 or line.count("(S") != 1:
            return False
        if not line.startswith(f"<Subject {speaker}> (S{speaker}), ") or not line.endswith("."):
            return False
        groups.append(line)
    if len(set(groups)) != 1 or re.search(r"(?i)subject\b|\(s\d", compiled):
        return False
    if len(re.findall(r"<Subject ", prev["prompt"])) != 1 + int(bool(groups[0])):
        return False
    if len(re.findall(r"<Subject ", raw["prompt"])) != int(bool(groups[0])):
        return False
    keys = {"identity_subjects", "declared_subjects", "subject_roles", "bindings",
            "original_slots", "slot_indices", "measured_seconds", "model_frames"}
    if not any(keys.intersection(r) for r in (prev, raw)):
        # A minimal plan without a picture table must be entirely picture-free.
        # Even empty, false, and independently supplied slot values are evidence
        # of a partial table. Never infer a mapping from a remapped output.
        common = {"shot", "segment_index", "source_metadata", "prompt", "output_start",
                  "keep_count", "source_blocks", "visual_only", "speaker_units", "text",
                  "action_provenance"}
        if (groups[0] is not None or set(prev) != common or set(raw) != common | {
            "native_audio", "continuation", "guide_enabled",
        }):
            return False
        if not _picture_free_header(headers) or not _picture_free_body(raw["prompt"]):
            return False
        sources = (actor, prev["prompt"], raw["prompt"], compiled,
                   prev["action_provenance"][0]["original_action"],
                   prev["action_provenance"][0]["reference_mapped_action"])
        if not re.fullmatch(
            r"\[reference generation\] single uninterrupted indoor still life\.",
            " ".join(line.lower().strip() for line in compiled.split("overall_soundscape:")[0].splitlines()
                     if line.strip() and not line.strip().startswith("[Shot ")),
        ):
            return False
        return all(not re.search(
            r"(?i)(?:picture|<image|<video|<audio|slot[_\s-]*[0-9]|subject_definitions:)",
            value,
        ) for value in sources)
    if any("subject_definitions:" not in h or "summary:" not in h for h in headers):
        return False
    if not groups[0] or not all(keys <= r.keys() for r in (prev, raw)):
        return False
    for seg in (prev, raw):
        if any(k.startswith("slot_") and k not in {
            "slot_indices", *(f"slot_{n}" for n in range(1, 10))
        } for k in seg):
            return False
    pictures = re.findall(r"<Picture ([1-9])>", groups[0])
    if len(pictures) != 1:
        return False
    person = int(pictures[0])
    for r in (prev, raw):
        if (not _strict_same(r["identity_subjects"], [speaker])
                or not _strict_same(r["declared_subjects"], [speaker])
                or not _strict_same(r["subject_roles"], {speaker: "person"})):
            return False
        slots = r["original_slots"]
        if (type(slots) is not list or len(slots) != 2
                or any(type(s) is not int or not 1 <= s <= 9 for s in slots)
                or len(set(slots)) != 2 or person not in slots):
            return False
        indices = slots + [0] * (9 - len(slots))
        if (not _strict_same(r["slot_indices"], indices)
                or any(not _strict_same(r.get(f"slot_{j}"), slot)
                       for j, slot in enumerate(indices, 1))):
            return False
        expected = []
        for j, slot in enumerate(slots, 1):
            role = "speaker_identity" if slot == person else "declared_reference"
            expected.append(dict(
                original_slot=slot, local_picture=j,
                subject_ids=[speaker] if slot == person else [],
                subject_roles=["person"] if slot == person else [],
                roles=[role], role=role,
            ))
        if not _strict_same(r["bindings"], expected):
            return False
    if not _strict_same(prev["original_slots"], raw["original_slots"]):
        return False
    get_pics = lambda value: re.findall(r"<Picture ([1-9])>", value)
    prior_pics = get_pics(prev["prompt"].split("detailed_description:")[-1])
    if prior_pics and set(prior_pics) != {str(person)}:
        return False
    item, = [str(s) for s in raw["original_slots"] if s != person]
    if set(get_pics(raw["prompt"].split("detailed_description:")[-1])) != {item}:
        return False
    return _product_scope(headers, groups[0], raw["original_slots"], item, raw["prompt"], compiled)


def _permitted_tail(tail, source):
    if source:
        return bool(re.fullmatch(
            r"no dialogue(?: and no on-screen mouth movement)?"
            r"(?:; no (?:face, )?hands(?: or (?:lips|faces))? are visible)?\. "
            r"(?:gentle|soft|low|quiet) room tone(?: and faint breeze)? only"
            r"(?:\. follow the chosen total duration, the authored actions, their exact "
            r"lines and the intentional pauses)?", tail,
        ))
    return bool(re.fullmatch(
        r"(?:throughout this locked view, )?the resting object alone occupies the foreground\. "
        r"its base stays flush with the surface in precisely the same position, fully unobstructed\. "
        r"the space around it stays empty\. realistic (?:smartphone |studio )?photography\. "
        rf"the video frames remain entirely clean, with no {_CAPTION}"
        rf"(?:(?:, |, or | or ){_CAPTION}){{0,12}} at any time", tail,
    ))


def _projected_header(text, description, noun, headers, rendered):
    # A bare synthetic declaration contains no compiler instructions.
    if text == "<picture 1> " + description + ".":
        return not any("summary:" in h.lower() for h in headers)
    visual = re.fullmatch(
        r"subject_definitions: <picture 1> " + re.escape(description) + r"\. "
        r"summary: \[reference generation\] single uninterrupted indoor still life "
        rf"in ({_PLACE})\. the entire composition is established at the first instant "
        rf"and remains unchanged\. retention_analysis: ({_KEEP})\. "
        r"use the reference for the physical object only\. generate the full scene with "
        r"its natural contact shadow and material texture\. exclude source-image subtitles, "
        r"screen captions, title cards, playback controls, search boxes and player interfaces\. "
        r"physical product labels and scene signage requested by the user remain part of the scene\.",
        text,
    )
    if not visual:
        return False
    if not re.fullmatch(
        rf"(?:keep|preserve) (?:the )?(?:original |same )?(?:(?:product|{re.escape(noun)}) )?{_PARTS}",
        visual[2],
    ):
        return False
    places = re.findall(rf"\bin ({_PLACE}),", rendered)
    if places != [visual[1]]:
        return False
    for raw_header in headers:
        normalized = " ".join(raw_header.lower().split())
        if normalized.count("summary:") != 1 or normalized.count("retention_analysis:") != 1:
            return False
        before, _, sections = normalized.partition("summary:")
        summary, _, keep = sections.partition("retention_analysis:")
        if re.findall(rf"\bin ({_PLACE})[.,]", normalized) != [visual[1]]:
            return False
        if not re.fullmatch(
            r"(?:(?:a|an|two|three|four) )?(?:(?:vertical|horizontal) )?"
            r"(?:daylight )?(?:product (?:presentation|demonstration)|shots?) in "
            + re.escape(visual[1]) + r"\.", summary.strip(),
        ):
            return False
        if not keep.strip().startswith(visual[2] + "."):
            return False
        if len(re.findall(rf"\b{_KEEP}\.", normalized)) != 1:
            return False
    return True


def _authored_headers(headers, role, item, description, inventory):
    """Reconstruct the complete declaration. No free text in unparsed gaps."""
    if len(headers) != 3:
        return False
    obj = "<Picture " + item + "> " + description + "."
    normal = lambda text: " ".join(text.split())
    raw, first, second = map(normal, headers)
    if first != second:
        return False
    short = normal(f"{role} {obj} {inventory}")
    if raw == short:
        return raw == first
    # Only a declared speaker plus one optional speech style can own this row.
    # The identity grammar is checked separately before the gain is applied.
    if not re.fullmatch(
        r"<Subject [1-9]> \(S[1-9]\), [^.]+\."
        r"(?: (?:She|He) speaks in natural(?:, crisp)? (?:English|Mandarin|Chinese)\.)?",
        normal(role),
    ):
        return False
    prefix = normal(f"subject_definitions: {role}")
    sections = (
        r"summary: (?:(?:a|an|two|three|four) )?(?:(?:vertical|horizontal) )?"
        r"(?:daylight )?(?:product (?:presentation|demonstration)|shots?) in "
        rf"{_PLACE}\. retention_analysis: {_KEEP}\."
    )
    # The compiler may annotate the existing object and append the standard
    # reference guidance. Neither change licenses any new scene description.
    guidance = (
        "Do not insert reference stills or detail cards as shots. "
        "Maintain consistent framing and action direction at authored scene "
        "boundaries where compatible with the camera instructions. "
        "Preserve the same person, facial proportions, age, hair, clothing and accessories. "
        "Compare all references assigned to each identity together. "
        "Scene references supply scenery only. "
        "Maintain continuous motion within each authored take."
    )
    match = re.fullmatch(
        re.escape(prefix + " ") + r"(?:Declared visual reference: )?"
        + re.escape(obj + " ") + r"((?ai:" + sections + r")) " + re.escape(inventory), raw,
    )
    if not match:
        return False
    return first in {
        normal(f"{prefix} {label}{obj} {match[1]} {inventory} {tail}")
        for label in ("", "Declared visual reference: ") for tail in ("", guidance)
    }


def _product_scope(headers, role, slots, item, prompt, compiled):
    """Consume every picture reference at its full, unambiguous source location."""
    inventory = ("Declared uploaded references, with their original user roles: "
                 + ", ".join(f"<Picture {n}>" for n in slots) + ".")
    description = noun = None
    compiled_header, sep, rendered = compiled.partition("detailed_description:")
    if not sep:
        return False
    for pos, value in enumerate([*headers, compiled_header]):
        picture = item if pos < len(headers) else "1"
        found = []
        for row in value.splitlines():
            row = row.strip()
            if not re.search(r"(?i)\bpicture\b", row):
                continue
            if pos < len(headers):
                if row == role:
                    found.append("role")
                    continue
                if row == inventory:
                    found.append("table")
                    continue
            line = row.removeprefix("Declared visual reference: ")
            m = re.fullmatch(
                rf"<Picture {picture}> ((?:registers|shows|depicts) "
                rf"(?:the |a |an )?({_ITEM})(?: with (?:its |a |the ){_PARTS})?)\.", line,
            )
            if not m or (description is not None and m[1] != description):
                return False
            description, noun = m[1], m[2]
            found.append("object")
        if found != (["role", "object", "table"] if pos < len(headers) else ["object"]):
            return False
    if not _authored_headers(headers, role, item, description, inventory):
        return False
    # Headers cannot double as another visual shot. Both authored and
    # generated declarations must agree with the same object and setting.
    clean = lambda s: " ".join(s.lower().split())
    if not _projected_header(clean(compiled_header), clean(description), clean(noun), headers, clean(rendered)):
        return False
    # Compare ordered shot clauses after the exact whitespace normalization
    # used by the visual grammar. The compiler may change the lead-in and
    # picture number, but cannot introduce a second view or another item.
    expected = []
    for text, slot, source in ((prompt, item, True), (compiled, "1", False)):
        if text.count("detailed_description:") != 1:
            return False
        body = text.partition("detailed_description:")[2].partition("overall_soundscape:")[0]
        if len(re.findall(r"(?i)\bpicture\b", body)) != 1:
            return False
        parts = []
        for line in body.splitlines():
            line = " ".join(line.lower().split())
            if not line or line.startswith("[shot "):
                continue
            if not line.endswith("."):
                return False
            parts.extend(piece.strip() for piece in line[:-1].split("."))
        if not parts:
            return False
        lead = r"hard cut to " if source else rf"in {_PLACE}, "
        match = re.fullmatch(
            lead + r"((?:a |the )?(?:full[- ]frame )?(?:close-up|still life|detail shot) of "
            + rf"(?:a |the )?{re.escape(noun)} from <picture {slot}>"
            + rf"(?: (?:upright|standing|resting))?(?: on (?:the |a |its ){_SURFACE})?)",
            parts[0],
        )
        if not match:
            return False
        identity = [match[1].replace(f"<picture {slot}>", "<picture>")]
        # Canonical visual predicates, in order. No visual clauses may follow
        # the compiler's scene-preservation or audio directions.
        end = next((i for i, line in enumerate(parts[1:], 1) if
                    line.startswith(("no dialogue", "throughout this locked view,",
                                     "the resting object alone"))), len(parts))
        tail = ". ".join(parts[end:])
        if tail and not _permitted_tail(tail, source):
            return False
        for line in parts[1:end]:
            if not re.fullmatch(
                rf"{_STILL}|stationary|motionless|{_LIGHT}|the {_ITEM} stays inside frame"
                rf"(?: including (?:its |the ){_PARTS})?", line,
            ):
                return False
            ref = re.fullmatch(rf"(?:the|a|this) ({_ITEM}) (?:is|stays|remains) .+", line)
            if ref:
                name = ref[1]
                if name.split()[-1] in ("object", "item", "product", "package"):
                    if set(name.split()[:-1]) - {"original", "full", "sealed"}:
                        return False
                elif not (" " + noun).endswith(" " + name):
                    return False
            identity.append(line)
        if source:
            expected = identity
        elif identity != expected:
            return False
    return True



def _strict_same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(_strict_same(a[k], b[k]) for k in a)
    if type(a) is list:
        return len(a) == len(b) and all(_strict_same(x, y) for x, y in zip(a, b))
    return a == b


def _unique_object(items):
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("Duplicate field")
    return obj


def _prior_records_match(state, parts):
    """Accept a compact progress record or a verified complete native record."""
    from ppc_workflow_nodes.fixed_text_nodes import (
        PPCFixed414013, PPCFixed414015, PPCFixed970010,
        PPCFixed762000, PPCFixed762001, PPCFixed762018, PPCFixed7801682,
    )

    records = state["records"]
    paths = state["paths"]
    if (type(paths) is not list or len(paths) != len(records)
            or any(type(p) is not str or not p.strip() for p in paths)
            or len(set(paths)) != len(paths)):
        return False
    compact = {"retained_count", "output_start", "segment_index"}
    if all(set(row) == compact for row in records):
        return set(state) == {"records", "paths"}
    if set(state) != {"records", "paths", "ambience_previous"}:
        return False
    prior = {"paths": [], "records": []}
    for index, row in enumerate(records):
        seg = parts[index]
        seconds = row.get("native_audio_seconds")
        if (type(seconds) not in (float, int) or not 0 < seconds <= 121
                or seg.get("native_audio") is not True
                or type(seg.get("model_frames")) is not int
                or type(seg.get("source_blocks")) is not list
                or any(type(i) is not int or i < 0 for i in seg["source_blocks"])
                or type(seg.get("original_slots")) is not list
                or type(seg.get("text")) is not str):
            return False
        size = row["retained_count"]
        raw, _, bad = PPCFixed414013().run(
            json.dumps([size, seconds, 32000]), json.dumps(seg)
        )
        if bad is not False:
            return False
        _, _, bad = PPCFixed970010().run(raw, json.dumps(prior))
        if bad is not False:
            return False
        # Only support plans reproducible from this segment and verified prior.
        # Do not copy any context or crop fields from the supplied record.
        scoped, _, bad = PPCFixed762000().run(json.dumps(seg))
        if bad is not False:
            return False
        ambient, _, bad = PPCFixed762001().run(scoped, json.dumps(prior))
        if bad is not False:
            return False
        routed, _, bad = PPCFixed7801682().run(ambient, scoped)
        if bad is not False:
            return False
        expected_text, _, bad = PPCFixed762018().run(raw, routed)
        if bad is not False:
            return False
        expected = json.loads(expected_text)
        result, _, bad = PPCFixed414015().run(
            json.dumps({"path": paths[index], "record": expected}), json.dumps(prior)
        )
        if bad is not False:
            return False
        prior = json.loads(result)
        if not _strict_same(row, prior["records"][-1]):
            return False
    return _strict_same(prior, state)


def _checked_segment(p, q, c, i, compiled, h):
    """Verify the stage that expands picture-boundary fields, with no edits to audio."""
    from ppc_workflow_nodes.fixed_text_nodes import PPCFixed409612

    parts = p["segments"]
    if (
        p.get("schema") != "rh-native-plan-v1"
        or type(p.get("count")) is not int
        or p["count"] != len(parts)
        or not isinstance(parts, list)
        or type(c.get("output_start")) is not int
        or not isinstance(compiled, str)
    ):
        return False
    raw, prev = parts[i], parts[i - 1]
    if any(
        type(seg.get(field)) is not int or seg[field] < 0
        for seg in (raw, prev)
        for field in ("segment_index", "output_start", "keep_count", "shot")
    ):
        return False
    if (
        prev["segment_index"] != i - 1
        or raw["segment_index"] != i
        or prev["shot"] + 1 != raw["shot"]
        or prev["keep_count"] < 24 or raw["keep_count"] < 24
        or raw.get("continuation") is not False
        or raw.get("guide_enabled") is not False
        or raw.get("action_provenance") != []
        or raw.get("internal_split_origin") is not None
        or not _strict_same(raw.get("source_metadata"), prev.get("source_metadata"))
    ):
        return False
    records = h.get("records")
    if type(records) is not list or len(records) != i:
        return False
    start = 0
    for idx, rec in enumerate(records):
        count = rec.get("retained_count")
        if (
            type(count) is not int or count <= 0
            or not _strict_same(rec.get("output_start"), start)
            or not _strict_same(rec.get("segment_index"), idx)
            or not _strict_same(parts[idx].get("segment_index"), idx)
            or not _strict_same(parts[idx].get("output_start"), start)
            or not _strict_same(parts[idx].get("keep_count"), count)
        ):
            return False
        start += count
    if not _prior_records_match(h, parts):
        return False
    if (
        c["output_start"] != start
        or not _strict_same(c.get("retained_count"), raw["keep_count"])
        or type(c.get("native_samples")) is not int
        or type(c.get("pad_samples")) is not int
        or c["pad_samples"] not in (0, 1)
        or c["pad_samples"] != max(0, c["target_samples"] - c["native_samples"])
        or not _strict_same(c.get("target_samples"),
                            round((start + raw["keep_count"]) * 32000 / 24)
                            - round(start * 32000 / 24))
    ):
        return False
    # Regenerate the native VAE timing contract rather than copying only
    # selected limits from it. Old compact fixtures carry just the essentials.
    from ppc_workflow_nodes.fixed_text_nodes import PPCFixed970010
    if not 0 < c["native_samples"] <= 120 * 32000 + 1335:
        return False
    value, _, problem = PPCFixed970010().run(json.dumps({
        "decoded_count": raw["keep_count"], "sample_rate": 32000,
        "segment_index": i, "native_audio_seconds": c["native_samples"] / 32000,
    }), json.dumps({"records": h["records"]}))
    if problem is not False:
        return False
    exact = json.loads(value)
    compact = {k: exact[k] for k in (
        "clock", "output_start", "segment_index", "retained_count",
        "target_samples", "pad_samples", "native_samples",
    )}
    if not (_strict_same(c, compact) or _strict_same(c, exact)):
        return False
    extras = {
        "c1_authored_cut_v1", "carry_image", "first_frame_enabled",
        "boundary_image_inherit", "boundary_image_policy_v1",
    }
    if not (
        not raw.keys() & extras and q.keys() == raw.keys() | extras
        and q["c1_authored_cut_v1"] is True
        and all(q[key] is False for key in (
            "carry_image", "first_frame_enabled", "boundary_image_inherit",
        ))
        and all(_strict_same(q[key], raw[key]) for key in raw)
    ):
        return False
    # Replay the fixed compiler. Never strip unverified fields from a live row.
    result, _, blocked = PPCFixed409612().run(
        input_text=str(i), input_json=json.dumps(p, allow_nan=False)
    )
    if blocked is not False or not _strict_same(
        json.loads(result, object_pairs_hook=_unique_object), q
    ):
        return False
    if not eligible(raw, prev, compiled):
        return False
    meta = raw["source_metadata"]
    if not (_score_ok(compiled, True) and _score_ok(raw["prompt"], True)):
        return False
    # Require a single room-tone instruction and a compatible unobtrusive score.
    planned = _SCORE.search(meta["tail"])["description"].lower()
    delivered = _SCORE.search(compiled)["description"].lower()
    prompt_score = _SCORE.search(raw["prompt"])["description"].lower()

    trimmed = re.sub(r"the (?:(?:female|male) )?voice and ", "", planned)
    trimmed = trimmed.replace(" so the dialogue stays clear.", ".")
    if delivered not in (planned, trimmed) or planned != prompt_score:
        return False
    site = raw["prompt"].split("detailed_description:")
    if len(site) != 2:
        return False
    room = re.search(
        r"(?i)\bno dialogue(?: and no on-screen mouth movement)?[.;]\s*"
        r"(?:no (?:face, )?hands(?: or (?:lips|faces))? are visible\.\s*)?"
        r"((?:gentle|soft|quiet|low) room tone(?: and faint breeze)? only\.)\s*"
        r"(?:Follow the chosen total duration, the authored actions, their exact "
        r"lines and the intentional pauses\.\s*)?overall_soundscape:",
        site[1],
    )
    if not room:
        return False
    tail = meta["tail"].split("non_diegetic_music:")[0]
    if not re.fullmatch(
        r"(?i)\s*(?:(?:low|gentle|soft|quiet) (?:indoor )?room tone\.|"
        r"clean, close smartphone-recorded studio ambience with low background noise;)"
        r"(?:\s*the assigned (?:(?:female|male) )?voice and (?:physical )?ambient "
        r"sounds (?:are present|stay clear and forward, with no intelligible "
        r"background voices)\.)?\s*", tail,
    ):
        return False
    def clean(value):
        return " ".join(value.lower().split())

    def ambience(value):
        if value.count("overall_soundscape:") != 1:
            return None
        return clean(value.split("overall_soundscape:")[1].split("non_diegetic_music:")[0])

    sound = clean(tail)
    stripped = re.sub(r"the assigned (?:(?:female|male) )?voice and ", "", sound)
    spoken = "this authored visual interval has no dialogue. preserve requested ambience without inventing speech."
    quiet = "no dialogue. " + clean(room[1])
    if ambience(raw["prompt"]) not in (sound, spoken + " " + sound):
        return False
    if ambience(compiled) not in (quiet + " " + stripped, quiet + " " + sound):
        return False
    return (
        _previous_actions(prev, raw)
        and _identity_scope(prev, raw, compiled)
        and _timing_scope(p, i, compiled)
        and _previous_scope(prev, raw)
        and _visual_scope(meta.get("header"), "header")
        and _visual_scope(raw["prompt"], "prompt")
        and _visual_scope(compiled, "compiled")
    )


def transition(
    current,
    previous,
    *,
    plan,
    clock,
    live,
    compiled,
    state,
    visual,
    mixed,
    narration,
    special,
    enabled=False,
    verify_compiled_boundary=False,
):
    if (
        enabled is not True
        or visual is not True
        or any(k is not False for k in [mixed, narration, special])
    ):
        return current, False
    try:
        strict = verify_compiled_boundary is True
        opts = {"object_pairs_hook": _unique_object} if strict else {}
        c = json.loads(clock, **opts)
        p = json.loads(plan, **opts)
        q = json.loads(live, **opts)
        h = json.loads(state, **opts)
        i = c["segment_index"]
        if (
            type(i) != int
            or not 0 < i < len(p["segments"])
            or i != len(h["paths"])
            or len(set(h["paths"])) != i
        ):
            return current, False
        if (
            c["clock"] != "cumulative_video_24fps_32000hz"
            or (not _checked_segment(p, q, c, i, compiled, h)
                if strict else q != p["segments"][i])
            or q["segment_index"] != i
        ):
            return current, False
        prev = p["segments"][i - 1]
        if not eligible(q, prev, compiled):
            return current, False
        sr = current["sample_rate"]
        if sr != 32000 or sr != previous["sample_rate"]:
            return current, False
        start = c["output_start"]
        if (
            type(start) != int
            or start != q["output_start"]
            or start != prev["output_start"] + prev["keep_count"]
        ):
            return current, False
        a = previous["waveform"]
        b = current["waveform"]
        if any(
            t.dtype != torch.float32 or t.ndim != 3 or t.shape[:2] != (1, 2)
            for t in (a, b)
        ):
            return current, False
        if (
            (strict and b.shape[-1] != c["target_samples"] - c["pad_samples"])
            or a.shape[-1] != round(start * sr / 24)
            or abs(b.shape[-1] - round(q["keep_count"] * sr / 24)) > 1
        ):
            return current, False
        n = min(3 * sr, a.shape[-1] - round(prev["output_start"] * sr / 24))
        if n < sr or b.shape[-1] < sr:
            return current, False
        x = a[0, :, -n:].detach().cpu().numpy().T
        y = b[0, :, :sr].detach().cpu().numpy().T
        z = smooth(x, y, sr, active=True)
        if z is y:
            return current, False
        out = b.clone()
        out[0, :, :sr] = torch.from_numpy(z.T).to(b.device)
        return dict(current, waveform=out), True
    except (TypeError, KeyError, IndexError, ValueError, AttributeError, OverflowError, ImportError, RecursionError):
        return current, False


class PPCQuietMusicOnset:
    @classmethod
    def INPUT_TYPES(cls):
        fields = {"current": ("AUDIO",), "previous": ("AUDIO",)}
        for key in ("plan", "clock", "live", "compiled", "state"):
            fields[key] = ("STRING", {"forceInput": True})
        for key in ("visual", "mixed", "narration", "special"):
            fields[key] = ("BOOLEAN", {"forceInput": True})
        fields["enabled"] = ("BOOLEAN", {"default": False})
        return {"required": fields, "optional": {
            "verify_compiled_boundary": ("BOOLEAN", {"default": False})
        }}

    FUNCTION = "run"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")
    CATEGORY = "PPC/audio"

    def run(self, **inputs):
        return transition(**inputs)


NODE_CLASS_MAPPINGS = {"PPCQuietMusicOnset": PPCQuietMusicOnset}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCQuietMusicOnset": "PPC Quiet Music Onset"}
