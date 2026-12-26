"""Optional repair of detected vocal bursts during an explicitly silent final expression.

The caller supplies the actual source and final plan. Detection is a lazy input.
Only replace a short ending with steady ambience from the same native shot.
"""

import json
import re

import numpy as np


def norm(s):
    return " ".join(s.lower().split())


def eligible(m):
    for field, value in (
        ("visual_only", True),
        ("native_audio", True),
        ("guide_enabled", False),
        ("continuation", False),
    ):
        if m.get(field) is not value:
            return False
    if m.get("first_frame_enabled") or m.get("keep_start", 0) != 0:
        return False
    sections = re.split(r"(?im)^\[shot \d+\]\s*$", m["prompt"])
    if len(sections) != 2:
        return False
    body = norm(sections[1])
    if not re.search(r"non_diegetic_music: (?:n/a|none)\.?$", body):
        return False
    return not re.search(
        r"<(?:d\b|audio|video)|\b(?:not|ignore|except|unless|instead|however|allow|foley|whisper\w*|sfx|cough\w*|audible|voiceover|applause|dialogue continues|singing|narration|original|lip.sync|sound bridge)\b",
        body,
    )


def scope(source, plan, idx):
    try:
        m = plan["segments"][idx]
        if (
            type(idx) != int
            or idx != len(plan["segments"]) - 1
            or idx != m["segment_index"]
            or idx != m["shot"]
            or plan["count"] != idx + 1
        ):
            return False
        cursor = 0
        for i, row in enumerate(plan["segments"]):
            if (
                row.get("segment_index") != i
                or row.get("output_start") != cursor
                or type(row.get("keep_count")) != int
                or row["keep_count"] < 1
            ):
                return False
            cursor += row["keep_count"]
        if cursor != plan.get("output_frames"):
            return False
        if any(
            m.get(k)
            for k in (
                "carry_image",
                "raw_passthrough",
                "action_provenance",
                "internal_split_origin",
            )
        ):
            return False
        if m["text"] != "" or m["source_blocks"] != [] or m["speaker_units"] != []:
            return False
        shots = re.split(r"(?im)^\[shot (\d+)\]\s*$", source)
        if [int(n) for n in shots[1::2]] != list(range(1, idx + 2)):
            return False
        body, tail = map(norm, shots[-1].split("overall_soundscape:"))
        if (
            not body
            or body not in norm(m["prompt"])
            or tail != norm(m["source_metadata"]["tail"])
            or not norm(m["prompt"]).endswith(tail)
        ):
            return False
        # Compilers may add sound instructions that were absent in the source.
        prompt = norm(m["prompt"])
        if not tail:
            return False
        extra = prompt[: -len(tail)].replace(body, " ")
        if re.search(
            r"\b(?:music|sfx|effects?|tap\w*|footsteps?|knock\w*|clap\w*|clink\w*|gigg\w*|chuckl\w*|cry\w*|laugh\w*|vocal\w*|sing(?:s|ing)?|applau\w*|gasp\w*|cough\w*|sound|breath\w*|sigh\w*|shout\w*|chatter\w*|hum\w*|whisper\w*)\b|[\u3400-\u9fff]",
            extra,
        ):
            return False
        if not re.search(
            r"\b(?:no vocal sounds?|no vocalizations?|without vocal sounds?)\b", body
        ):
            return False
        if not re.search(r"\b(?:no laughter|silent laugh)\b", body):
            return False
        if not re.search(r"\b(?:no dialogue|no speech|no spoken words)\b", body):
            return False
        if not re.search(r"\b(?:ambience|room tone|ambient sound)\b", tail):
            return False
        if re.search(
            r"\b(?:do not|never|unless|ignore|override|except|allow|preserve|retain|audibly|shouts?|continues? speaking|speaks?|says?|recorded|diegetic|effects?)\b",
            body.replace("never goes black", ""),
        ):
            return False
        if re.search(
            r"<(?:d\b|video|audio)|\b(?:sings?|speaks?|says?|speech|singing|sung|playback|recorded|effects?|calls? out|sobs?)\b",
            tail.replace("no speech-like background voices", ""),
        ):
            return False
        if re.search(
            r"\b(?:never|unless|except|ignore|instead|not|override|preserve|retain|playback|recorded|spoken words|speech)\b",
            tail.replace("no speech-like background voices", ""),
        ):
            return False
        for h in [norm(shots[0]), norm(m["source_metadata"]["header"])]:
            if "<audio" in h and not re.search(
                r"\b(?:voice timbre|timbre|voice identity) only\b", h
            ):
                return False
        ctx = " ".join(
            [norm(shots[0]), norm(m["source_metadata"]["header"]), body, tail]
        )
        ctx = (
            ctx.replace("never source dialogue", "")
            .replace("non_diegetic_music: n/a", "")
            .replace("non_diegetic_music: none", "")
        )
        if re.search(
            r"<video|\b(?:keep|preserve|retain|use|play) (?:the )?(?:source|uploaded|reference|original|live|recorded|real|location) (?:music|sound|audio|track|recording)|\b(?:foley|sfx|music|click\w*|clap\w*|splash\w*|bells?|footsteps?|cheer\w*|rustl\w*|taps?|tapping|applause|sound effects?|breathing sound|knock\w*|song|whistl\w*|door\w*|chimes?|cough\w*|humming|thud\w*|clink\w*|beep\w*)\b|原声|音乐|拟音|鼓掌|对白|敲|脚步|保留声音",
            ctx,
        ):
            return False
        # Remove explicit negative cues and known identity-only references, then reject unresolved sound instructions.
        checked = re.sub(
            r"\b(?:no laughter(?: is added to the audio)?|silent laugh|open laugh|handheld breathing quality|no spoken words|no vocal sounds?|without vocal sounds?|no vocalizations?|no dialogue|no speech-like background voices|no crowd chatter|voice identity referenced by <audio \d+>|voice timbre only|the spoken voice in the dialogue shots)\b",
            " ",
            ctx,
        )
        checked = re.sub(
            r"voice identity referenced by <audio [1-9][0-9]*>", "", checked
        ).replace("never goes black", "")
        if re.search(
            r"[\u3400-\u9fff]|\b(?:except|but|however|instead|no silence|not|applaud\w*|laugh\w*|gasp\w*|audible|breath\w*|sing(?:s|ing)?|whisper\w*|voice\w*|vocal\w*|sound\w*|audio|bark\w*|narrat\w*|talk\w*|groan\w*|hum\w*|shout\w*|cry\w*|gigg\w*|chuckl\w*|sigh\w*|chatter\w*|scream\w*|sneez\w*|dialog\w* begins)\b",
            checked,
        ):
            return False
        if re.search(
            r"\b(?:sob|sobs|sobbing|whimper|chant|chanting|sung|song|wail)\b",
            checked,
        ):
            return False
        return eligible(m)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return False


def windows(text, seconds):
    if not isinstance(text, str) or not 1 <= len(text) <= 256:
        return
    parts = text.split(",")
    if len(parts) > 3:
        return
    seq = []
    for v in parts:
        z = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*", v)
        if not z:
            return
        a, b = map(float, z.groups())
        if not 0 < a < b <= seconds + 0.01 or b - a < 0.09:
            return
        if seq and not 0 <= a - seq[-1][1] <= 0.25:
            return
        seq.append((a, min(seconds, b)))
    t, u = seq[0][0], seq[-1][1]
    if u < seconds - 0.46 or not 0.1 <= u - t <= 1.8:
        return
    return t, u



def _plain_bed(source, m):
    if not isinstance(source, str):
        return False
    raw = re.split(r"(?im)^\[shot \d+\]\s*$", source)[0]
    header = m["source_metadata"]["header"]
    # Only discard exact non-audio compiler metadata, never unknown instructions.
    raw = re.sub(
        r"(?im)^detailed_description:\s*"
        r"All assigned spoken language is heard only, never rendered as new readable "
        r"graphic text in the image\. Retain only user-specified physical signs, package "
        r"labels, garment prints, or store text in their original physical locations\.\s*\Z",
        "", raw,
    )
    header = re.sub(
        r"(?im)^Declared uploaded references, with their original user roles: "
        r"<Picture [1-9]>(?:, <Picture [1-9]>)*\.\s*$", "", header,
    )
    if norm(raw) != norm(header):
        return False
    tail = norm(m["source_metadata"]["tail"])
    # Extra edits only support simple visual stage directions. Unknown nouns or
    # verbs can describe sound cues even when no word like "sound" occurs.
    visual = set((
        "a an the this that in on at and to from with as for out of into which while then by "
        "through under over without no has have is it does not one both only side end first "
        "next now finally last second seconds s hold held stays remain remains shot picture "
        "cut camera angle perspective view framing frame slow slowly push pull fixed slight "
        "slightly close closeup up wide extreme full medium mid front frontal back above "
        "below overhead angled profile reverse three quarter position handheld zoom pan tilt "
        "track tracking moves still stable steady follows keeps focus depth lens final soft "
        "softly warm cool bright natural lights light sunlight daylight lighting even evenly "
        "shadow shadows scene setting backdrop interior exterior background foreground "
        "blurred blur moderately softened black white red blue green brown gray grey dark "
        "pale clear golden emerald color tones skin tone subject person man woman presenter "
        "actor actress model she he her him his their they face body relaxed looks look eyes "
        "eye direct hair hands hand right left arms arm shoulder shoulders head lips lip "
        "mouth cheek cheeks chin posture hanging down sits seated stands standing beside near "
        "against behind along beyond holds table desk book notebook glass cup product object "
        "railing window wall floor door deck observation sweeping landscape space room "
        "mountain forest field canyon water sea river lake bay park sky trees city street "
        "garden shore horizon path open opens closed closes part parts happy sweet broad grin "
        "grins smile smiles smiling laugh laughs laughing expression holding gently lightly "
        "naturally sideways forward backward toward towards turns leans tilts tilted nods "
        "rests raises lowers turning never goes quiet silent silently dialogue spoken words "
        "vocal sound laughter added audio breathing quality ambient ambience air breeze wind "
        "faint distant indoor outdoor site continues continue same calm straight "
    ).split())
    sep = r"(?im)^\[shot \d+\]\s*$"
    split = re.split(sep, m["prompt"])
    if len(split) != 2:
        return False
    timing = (
        "perform each described action with its adjacent exact spoken line, preserving "
        "authored silent holds and emotional pauses. the complete natural dialogue "
        "determines timing; numeric speaking deadlines are advisory."
    )
    for region in (re.split(sep, source)[-1], split[1]):
        desc = norm(region.split("overall_soundscape:")[0]).removesuffix(timing).strip()
        if not re.fullmatch(r"[a-z0-9.,:; <>-]+", desc):
            return False
        if set(re.findall(r"[a-z]+", desc)) - visual:
            return False
    # Validate every word of header declarations, including text following a
    # reference label. A well-formed label alone conveys no audio intent.
    metadata = visual | set((
        "definitions description detailed summary analysis retention defined role very paving "
        "sheet off top do scenery shows references reference multi pictures character "
        "identity appearance accessories wear wearing clothing dressed dress outfit bag "
        "crossbody jacket trousers skirt sweater shirt sleeves sleeve shoes glasses scarf "
        "pants hat hats polka dot striped plain yellow orange purple pink navy beige upper "
        "lower narrow leg age young adult long short height neck facial flat sole round "
        "proportions figure figures placement composition ground walkway posts rope metal net "
        "stone slab wood faux layered cliffs cliff layering mountains surface inside screen "
        "current places location locations weather season autumn summer spring winter day "
        "morning evening crisp footage vertical horizontal video text real phone travel vlog "
        "ratio address pieces mostly faintly ins already established closing before "
        "continuous together supply supplies anchor original user signs labels garment "
        "physical readable graphic image specified rendered described language speaking "
        "recording heard timbre consistent pace listed people several every used use shots "
        "treated stills motion take state compare authored line lines source assigned detail "
        "cards split throughout across fixes maintain appears new own each carry stay are or "
        "retained referenced those within all previously voice store preserve prints package "
        "retain insert worn opening positions comparison shown shirts faces single stated "
    ).split())
    for section in (raw, header, split[0]):
        if re.search(r"[^\x00-\x7f—–’“”]", section):
            return False
        if set(re.findall(r"[a-z]+", norm(section))) - metadata:
            return False
    for section in (raw, split[0]):
        for fragment in re.split(r"\n+|(?<=[.!?])\s+", section):
            clause = norm(fragment)
            if not clause or clause in ("subject_definitions:", "summary:", "retention_analysis:",
                                        "detailed_description:"):
                continue
            if not re.search(
                r"^(?:<(?:subject|picture) \d+>|(?:his|her) fixed speaking source |"
                r"the recording supplies voice timbre only|[0-9]+:[0-9]+ |vertical |"
                r"one (?:continuous shot|woman|man|presenter)|framing |the (?:single|first frame) |"
                r"only the (?:woman|man|presenter)|the spoken voice in the dialogue shots |"
                r"do not insert reference stills |all assigned spoken language is heard only|"
                r"preserve the same person, |compare all references |scene references supply |"
                r"maintain continuous motion |retain only user-specified physical )", clause,
            ) and clause not in norm(split[1].split("overall_soundscape:")[0]):
                return False
    parts = re.fullmatch(r"(.+?)\s+non_diegetic_music:\s*(?:n/a|none)\.?", tail)
    if not parts:
        return False
    # Closed vocabulary for a continuous bed and relative dialogue level.
    allowed = set((
        "a the and soft gentle faint low natural quiet subtle steady constant calm distant "
        "room tone ambience ambient background environment indoor outdoor inside outside "
        "open air space nonverbal location field forest valley canyon mountain lake coast "
        "light breeze wind hush runs throughout continuous continues remains only "
        "beneath behind below kept under every spoken line dialogue stays clearly in front "
        "fully intelligible with at any point all times"
    ).split())
    bed = re.sub(r"\bno (?:crowd chatter|vendor calls|speech-like background voices)\b",
                 "", parts[1])
    if not re.fullmatch(r"[a-z.,: -]+", bed):
        return False
    return (bool(re.search(r"\b(?:room tone|ambience)\b", bed))
            and set(re.findall(r"[a-z]+", bed)) <= allowed)


def _transient(x, sr, cut):
    # Inspect all replaced samples, including the lead-in and trailing gap.
    y = x[cut:].astype(np.float64)
    if np.max(np.abs(y)) > 0.45 or np.max(np.abs(np.diff(y, axis=0))) > 0.27:
        return True
    if y.shape[1] == 2:
        # A local foreground in one channel can disappear in whole-shot RMS.
        width = sr // 50
        views = np.lib.stride_tricks.sliding_window_view(y, width, axis=0)
        frames = np.concatenate((views[::width // 4], views[-1:]))
        rms = np.sqrt(np.mean(frames ** 2, axis=2))
        if np.any(rms.max(axis=1) > np.maximum(0.012, 1.5 * rms.min(axis=1))):
            return True
    # Check common-mode notes too. A pitched tone between the two groups
    # need not be a transient or differ across channels.
    for width in (sr // 50, sr // 25):
        views = np.lib.stride_tricks.sliding_window_view(y, width, axis=0)
        frames = np.concatenate((views[::sr // 200], views[-1:]))
        frames -= frames.mean(axis=-1, keepdims=True)
        frames = frames[np.mean(frames ** 2, axis=-1) > 0.012 ** 2]
        if len(frames):
            spectrum = np.abs(np.fft.rfft(frames * np.hanning(width), axis=-1)) ** 2
            total = spectrum.sum(axis=-1)
            peaks = spectrum.argmax(axis=-1)
            hz = peaks * sr / width
            bins = peaks[:, None] + np.arange(5)
            spectrum = np.pad(spectrum, ((0, 0), (2, 2)))
            band = np.take_along_axis(spectrum, bins, axis=-1).sum(axis=-1)
            outside = hz > 350
            if np.any(band > np.where(outside, 0.90, 0.995) * total):
                return True
    size = sr // 200
    # Compare both channels with their local envelopes, including partial edges.
    for shift in (0, size // 2):
        z = np.pad(y, ((shift, (-(len(y) + shift)) % size), (0, 0)), mode="edge")
        power = np.mean(z.reshape(-1, size, z.shape[1]) ** 2, axis=1)
        pad = np.pad(power, ((3, 3), (0, 0)), mode="reflect")
        floor = np.median(np.lib.stride_tricks.sliding_window_view(pad, 7, axis=0), axis=-1)
        if np.any(power > np.maximum(0.0004, floor * 16)):
            return True
    return False


def _voiced_return(x, sr, start, stop, level):
    """Confirm separate voiced bursts. Require two damped groups and a quiet gap."""
    hop = sr // 50
    width = hop * 2
    left = round(start * sr)
    right = round(stop * sr)
    # If detection ended early, the second burst must be OUTSIDE that mask.
    after = max(len(x) - round(0.75 * sr), right if stop < len(x) / sr - 0.46 else 0)
    if x.shape[1] == 2:
        # Reject unrelated channels or a competing foreground on just one side.
        tail = x[left:].astype(np.float64)
        if np.mean((tail[:, 0] - tail[:, 1]) ** 2) > 0.5 * np.mean(tail ** 2):
            return False
    mono = np.mean(x[left:], axis=1, dtype=np.float64)
    lags = np.arange(sr // 420, sr // 95)
    first, quiet, pitches = False, False, []
    for offset in range(0, len(mono) - width + 1, hop):
        y = mono[offset : offset + width]
        y = y - y.mean()
        rms = np.sqrt(np.mean(y * y))
        if first and rms < 2 * level:
            quiet = True
        pos = left + offset
        if rms < max(0.012, 3 * level):
            pitches.clear()
            continue
        corr = np.correlate(y, y, "full")[width - 1 :]
        power = np.r_[0.0, np.cumsum(y * y)]
        norm = np.sqrt(power[width - lags] * (power[-1] - power[lags]))
        score = corr[lags] / np.maximum(1e-16, norm)
        i = int(score.argmax())
        if score[i] < 0.75:
            pitches.clear()
            continue
        # Reject pure sine sweeps, even if their pitch is changing.
        spectrum = np.abs(np.fft.rfft(y * np.hanning(width))) ** 2
        peak = int(spectrum.argmax())
        concentration = spectrum[max(peak - 2, 0) : peak + 3].sum() / spectrum.sum()
        pitches.append((sr / lags[i], concentration))
        if not quiet:
            if (len(pitches) >= 3 and pos + width <= right
                    and max(v[1] for v in pitches[-3:]) < 0.95):
                if not first:
                    first = pos - 2 * hop
            continue
        if pos < after:
            pitches.clear()
            continue
        # A sustained tone, static hum, or pitch octave errors are insufficient.
        last = pitches[-4:]
        if len(last) == 4:
            hz, ratios = zip(*last)
            if min(ratios) < 0.90 and 1.06 <= max(hz) / min(hz) <= 1.6:
                # Preserve the lead-in up to a quiet window before actual voicing.
                if first - left > round(0.36 * sr):
                    return False
                cut = first - round(0.14 * sr)
                lead = x[cut:cut + round(0.06 * sr)].astype(np.float64)
                if np.sqrt(np.mean(lead ** 2)) > 2 * level or _transient(x, sr, cut):
                    return False
                return cut
    return False


def _return_pair(text, seconds, m):
    if not isinstance(text, str) or len(text) > 64:
        return
    match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*", text)
    if not match:
        return
    t, u = map(float, match.groups())
    if not (0 < t < u <= seconds + 0.01 and seconds - t <= 2.2
            and seconds - u <= 0.85 and 0.55 <= min(u, seconds) - t <= 2.1):
        return
    # The caller already checked original/compiled scope. Limit the extra path
    # to unadorned background beds without additional sound cues.
    body = norm(m["prompt"] + " " + m["source_metadata"]["header"])
    body = re.sub(r"\b(?:skin tones?|room tone|no crowd chatter|real-phone|recording supplies voice timbre only|"
                  r"do not insert reference stills|spoken language is heard only|retain only user-specified physical)\b", " ", body)
    tail = norm(m["source_metadata"]["tail"]).split("non_diegetic_music:")[0]
    if not re.search(r"\b(?:room tone|ambience)\b", tail):
        return
    if re.search(
        r"\b(?:birds?|animals?|notes?|piano|tone[s]?|melod\w*|horn\w*|engine\w*|"
        r"whine\w*|alarm\w*|ring\w*|siren\w*|crowd\w*|radio|phone\w*|"
        r"chord\w*|record\w*|instrument\w*|percussion|bass|drum\w*|"
        r"hear\w*|murmur\w*|chant\w*|shutter\w*|buzz\w*|echo\w*|"
        r"ping\w*|whistle\w*|clatter\w*|gun\w*|retain|sustain|dog\w*|mouth noise|"
        r"chirp\w*|bark\w*|cat|meow\w*|traffic|squeak\w*|crash\w*|"
        r"trumpet\w*|cello\w*|clarinet\w*|plays?|chirrup\w*|violin\w*|guitar\w*|sax\w*|flute\w*|orchestr\w*|tick\w*|"
        r"add|insert|play|include|mute|muted|silence)\b",
        body,
    ):
        return
    return t, min(u, seconds)


def _restore_intervals(x, sr, plan, idx, text, verify_vocal_reentry=False):
    if (
        sr != 32000
        or x.ndim != 2
        or x.shape[1] not in (1, 2)
        or not np.isfinite(x).all()
    ):
        return x, None
    m = plan["segments"][idx]
    if abs(len(x) - m["keep_count"] * sr / 24) > sr / 24 or not 2.7 <= len(x) / sr <= 8:
        return x, None
    pair = windows(text, len(x) / sr)
    extra = pair is None and verify_vocal_reentry is True
    if extra:
        pair = _return_pair(text, len(x) / sr, m)
    if pair is None:
        return x, None
    t, u = pair
    start = round(sr * (t - 0.16))
    if start < sr * 1.45:
        return x, None

    # Prefix sums bound the work even when no candidate is steady enough.
    def energy(samples):
        return np.r_[0.0, np.cumsum(np.mean(samples.astype(float) ** 2, axis=1))]

    power = energy(x)
    delta = energy(np.diff(x, axis=0))

    def blocks(prefix, pos, length, count):
        width, extra = divmod(length, count)
        ids = np.arange(count + 1)
        edges = pos + ids * width + np.minimum(ids, extra)
        return np.sqrt(np.maximum(0.0, np.diff(prefix[edges])) / np.diff(edges))

    left, right = round(t * sr), round(u * sr)
    burst = np.sqrt((power[right] - power[left]) / (right - left))

    limit = start - int(0.36 * sr)
    choices = []
    for size in range(
        min(limit, len(x) - start, int(2.4 * sr)), int(0.9 * sr), -int(0.08 * sr)
    ):
        for pos in range(int(0.04 * sr), limit - size + 1, int(0.04 * sr)):
            lvl = np.sqrt((power[pos + size] - power[pos]) / size)
            if not 1e-5 < lvl < 0.015 or burst < 3 * lvl:
                continue
            levels = blocks(power, pos, size, 16)
            if levels.max() > 2 * lvl or levels.min() < 0.35 * lvl:
                continue
            changes = blocks(delta, pos, size - 1, max(1, round(size / (sr * 0.04))))
            med = np.median(changes)
            if med <= 0 or changes.max() > 1.32 * med or changes.min() < 0.6 * med:
                continue
            choices.append((changes.std() / med + levels.std() / lvl, pos, size))
        if choices:
            break
    if not choices:
        return x, None
    _, pos, size = min(choices)
    bed = x[pos : pos + size]
    if extra:
        level = np.sqrt((power[pos + size] - power[pos]) / size)
        cut = _voiced_return(x, sr, t, u, level)
        if not cut:
            return x, None
        start = cut
    elif verify_vocal_reentry is True and _transient(x, sr, start):
        # A near-end detection also replaces the lead-in, gaps and final release.
        # Protect those samples even if the detector groups both bursts together.
        return x, None
    fade = round(0.055 * sr)
    g = np.linspace(0, np.pi / 2, fade)[:, None]

    def splice(a, b):
        return np.concatenate(
            [a[:-fade], a[-fade:] * np.cos(g) + b[:fade] * np.sin(g), b[fade:]]
        )

    bg = bed.copy()
    while len(bg) < len(x) - start:
        bg = splice(bg, bed)
    z = splice(x[: start + fade], bg[: len(x) - start]).astype(x.dtype)
    if not np.array_equal(x[:start], z[:start]) or z.shape != x.shape:
        return x, None

    return z, (start, len(z), pos, pos + size)


def _header_projection(source, compiled):
    def statements(text):
        return [norm(s) for s in re.split(r"\n+|(?<=[.!?])\s+", text) if s.strip()]

    def safe(statement):
        # Known metadata describes other shots or timbre, not a request for speech.
        if re.fullmatch(
            r"(?:her|his|their) fixed speaking source is \(s\d+\), with voice identity "
            r"referenced by <audio [1-9]>[.]|"
            r"the recording supplies voice timbre only, never source dialogue[.]|"
            r"the spoken voice in the dialogue shots is held as one consistent timbre "
            r"and natural speaking pace, used for the spoken lines only[.]|"
            r"all assigned spoken language is heard only, never rendered as new readable "
            r"graphic text in the image[.]", statement
        ):
            return True
        statement = statement.replace("the spoken shots are direct-address pieces", "")
        return not re.search(
            r"<(?:audio|video|d)\b|\(s\d+\)|[\u3400-\u9fff]|[\"“”]|"
            r"\b(?:says?|said|voices?|speaks?|speaking|spoke|spoken|talk\w*|dialog\w*|"
            r"repl(?:y|ies)|narrat\w*|line[s]?|read[s]? aloud|audio|sounds?|record\w*|"
            r"hear\w*|listen\w*|shout\w*|call\w*|exclaim\w*|utter\w*|breath\w*|vocal\w*|"
            r"hum\w*|noise\w*|laugh\w*|sing(?:s|ing)?|music|whisper\w*|chant\w*|asks?|"
            r"greet\w*|announc\w*|except|unless|instead|override\w*)\b", statement
        )

    raw, kept = statements(source), statements(compiled)
    if not all(safe(statement) for statement in raw + kept):
        return False
    if bool(raw) != bool(kept):
        return False
    remaining = iter(raw)
    return all(statement in remaining for statement in kept)


def _mapped_scope(source, plan, live, idx):
    """Reconcile only declared picture numbers in a final, otherwise identical shot."""
    m = plan["segments"][idx]
    if idx < 0 or idx != len(plan["segments"]) - 1 or idx != m["shot"]:
        return False
    slots = m["original_slots"]
    if (type(slots) is not list or not 1 <= len(slots) <= 9
            or any(type(k) is not int or not 1 <= k <= 9 for k in slots)
            or len(set(slots)) != len(slots)):
        return False
    order = slots + [0] * (9 - len(slots))
    for row in (m, live):
        if (row["original_slots"] != slots or type(row["original_slots"]) is not list
                or any(type(k) is not int for k in row["original_slots"])
                or row["slot_indices"] != order
                or any(type(k) is not int for k in row["slot_indices"])
                or type(row["bindings"]) is not list or len(row["bindings"]) != len(slots)
                or row["bindings"] != m["bindings"]):
            return False
        for j, slot in enumerate(order, 1):
            actual = row[f"slot_{j}"]
            if type(actual) is not int or actual != slot:
                return False
        for j, binding in enumerate(row["bindings"], 1):
            if (type(binding["local_picture"]) is not int or binding["local_picture"] != j
                    or type(binding["original_slot"]) is not int
                    or binding["original_slot"] != slots[j - 1]
                    or binding["role"] != "declared_reference"
                    or binding["roles"] != ["declared_reference"]):
                return False
    # Preserve the original header, previous shots and soundscape byte for byte.
    parts = re.split(r"(?im)(^\[shot \d+\]\s*$)", source)
    if len(parts) != 2 * (idx + 1) + 1:
        return False
    body, tail = parts[-1].split("overall_soundscape:")
    label = r"<Picture ([1-9])>"
    if (not re.search(label, body)
            or re.search(r"<(?:picture|audio|video|d)\b", re.sub(label, "", body), re.I)
            or re.search(r"\b(?:preserve|soundtrack|voiceover|except|instead|but|unless|"
                         r"keep (?:the |all )?(?:original|initial|ambient|natural) |"
                         r"unmodified|unchanged audio|unmuted|do not remove)\b", body, re.I)):
        return False
    mapped = re.sub(label, lambda q: f"<Picture {slots.index(int(q[1])) + 1}>", body)
    if mapped == body or re.sub(label, lambda q: f"<Picture {slots[int(q[1]) - 1]}>", mapped) != body:
        return False
    shot = re.split(r"(?im)^\[shot \d+\]\s*$", m["prompt"])
    if len(shot) != 2 or not norm(mapped):
        return False
    description, sound = shot[1].split("overall_soundscape:")
    timing = (
        "Perform each described action with its adjacent exact spoken line, preserving authored "
        "silent holds and emotional pauses. The complete natural dialogue determines timing; "
        "numeric speaking deadlines are advisory."
    )
    ambient = (
        "This authored visual interval has no dialogue. "
        "Preserve requested ambience without inventing speech."
    )
    if norm(description) not in (norm(mapped), norm(mapped + " " + timing)):
        return False
    if norm(sound) not in (norm(tail), norm(ambient + " " + tail)):
        return False

    # Compare complete declarations after restoring the original picture numbers.
    # Never delete words within an instruction or join neighbouring declarations.
    identity = (
        "Do not insert reference stills or detail cards as shots. The first frame already "
        "shows the current described location and physical state. Preserve the same person, "
        "facial proportions, age, hair, clothing and accessories. Compare all references "
        "assigned to each identity together. Scene references supply scenery only. "
        "Maintain continuous motion within each authored take."
    )
    repeated = "One continuous shot, already established from the first frame. " + mapped
    header = shot[0]
    for known in (repeated, identity):
        literal = r"\s+".join(map(re.escape, known.split()))
        header = re.sub(r"(?m)(?<!\S)" + literal + r"(?!\S)", "\n", header, count=1)
    if re.search(r"<picture\b", re.sub(label, "", header), re.I):
        return False
    header = re.sub(label, lambda q: f"<Picture {slots[int(q[1]) - 1]}>", header)
    if not _header_projection(parts[0], header):
        return False
    return scope("".join(parts[:-1]) + mapped + "overall_soundscape:" + tail, plan, idx)


def qualified(
    audio, source, plan, live, enabled=False, previously_selected=True, mixed=True,
    verify_local_picture_slots=False, verify_vocal_reentry=False, **_
):
    if enabled is not True or previously_selected is not False or mixed is not False:
        return
    try:
        p = json.loads(plan)
        q = json.loads(live)
        i = q["segment_index"]
        if type(i) != int or i != len(p["segments"]) - 1:
            return
        if not scope(source, p, i) and not (
            verify_local_picture_slots is True and _mapped_scope(source, p, q, i)
        ):
            return
        if (
            q.get("carry_image") is not False
            or q.get("raw_passthrough")
            or q.get("first_frame_enabled")
        ):
            return
        for k in [
            "segment_index",
            "shot",
            "prompt",
            "source_metadata",
            "speaker_units",
            "text",
            "source_blocks",
            "visual_only",
            "native_audio",
            "guide_enabled",
            "continuation",
            "output_start",
            "keep_count",
        ]:
            if p["segments"][i][k] != q[k]:
                return
        # Scope must not depend on where the detector ends its last interval.
        if verify_vocal_reentry is True and not _plain_bed(source, p["segments"][i]):
            return
        w = audio["waveform"]
        sr = audio["sample_rate"]
        if (
            type(sr) != int
            or sr != 32000
            or w.ndim != 3
            or w.shape[0] != 1
            or w.shape[1] not in (1, 2)
            or not w.is_floating_point()
        ):
            return
        if (
            abs(w.shape[-1] - q["keep_count"] * sr / 24) > sr / 24
            or not 2.7 <= w.shape[-1] / sr <= 8
        ):
            return
        return p, i
    except (IndexError, KeyError, AttributeError, ValueError, TypeError):
        return


class PPCSilentExpressionTail:
    CATEGORY = "PPC/audio"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "source": ("STRING", {"forceInput": True}),
                "plan": ("STRING", {"forceInput": True}),
                "live": ("STRING", {"forceInput": True}),
                "enabled": ("BOOLEAN", {"default": False}),
                "previously_selected": ("BOOLEAN", {"forceInput": True}),
                "mixed": ("BOOLEAN", {"forceInput": True}),
                "intervals": ("STRING", {"lazy": True, "forceInput": True}),
            },
            "optional": {
                "verify_local_picture_slots": ("BOOLEAN", {"default": False}),
                "verify_vocal_reentry": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    FUNCTION = "apply"

    def check_lazy_status(self, intervals=None, **kw):
        return ["intervals"] if intervals is None and qualified(**kw) else []

    def apply(self, audio, intervals=None, **kw):
        status = qualified(audio=audio, **kw)
        if not status or not isinstance(intervals, str) or not intervals:
            return audio, False
        p, i = status
        w = audio["waveform"]
        z, edit = _restore_intervals(
            w[0].detach().cpu().float().numpy().T, 32000, p, i, intervals,
            verify_vocal_reentry=kw.get("verify_vocal_reentry") is True,
        )
        if not edit:
            return audio, False
        result = w.clone()
        result[0, :, edit[0] :] = w.new_tensor(z[edit[0] :].T.copy())
        return dict(audio, waveform=result), True


NODE_CLASS_MAPPINGS = {"PPCSilentExpressionTail": PPCSilentExpressionTail}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCSilentExpressionTail": "PPC Silent Expression Tail"}
