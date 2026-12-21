"""Guard sustained, explicitly nonverbal ambience after a spoken sequence.

The input is the unscored concatenation of native shots before music, not
a mastered soundtrack. The plan provides the clock. Only confirmed speech
intervals in a shared ambient tail are replaced. No bundled VAD model.
"""

import itertools
import json
import re

import numpy as np
import torch

rate = 32000


def allowed(q):
    if not (
        q.get("native_audio") is True
        and q.get("visual_only") is True
        and q.get("text") == ""
        and q.get("source_blocks") == []
        and q.get("speaker_units") == []
    ):
        return False
    if any(
        q.get(k)
        for k in (
            "first_frame_enabled",
            "last_frame_enabled",
            "continuation",
            "guide_enabled",
            "carry_image",
            "raw_passthrough",
            "action_provenance",
            "internal_split_origin",
            "boundary_image_inherit",
        )
    ):
        return False
    src = q["source_metadata"]
    h = src["header"].lower()
    tail = src["tail"].lower()
    if "<audio" in h and "voice timbre only" not in h:
        return False
    if not re.search(r"non_diegetic_music:\s*(?:n/a|none)\.?\s*$", tail):
        return False
    if not re.search(r"(?:ambience|room tone)", tail) or not re.search(
        r"no speech-like background voices|no background voices|nonverbal ambience only",
        tail,
    ):
        return False
    if not re.search(r"throughout|continuous|runs across", tail):
        return False
    parts = re.split(r"(?im)^\[shot \d+\]", q["prompt"])
    if len(parts) != 2:
        return False
    body = parts[1].lower().split("overall_soundscape:")[0]
    if not re.search(r"no dialogue|no speech", body) or not re.search(
        r"no vocal(?:ization| sound)|without vocalization", body
    ):
        return False
    ctx = h + " " + body + " " + tail.split("non_diegetic_music:")[0]
    ctx = ctx.replace("no laughter is added to the audio", "").replace(
        "never source dialogue", ""
    )
    return not re.search(
        r"<video|<d>|\b(?:singing|sings|laughs? aloud|laughter|whispers?|voice.over|voiceover|narrat\w+|sfx|foley|cough\w*|clapping|bells?|audible|original audio|original sound|music|except|announcer|chatter from|speaking off|chant\w*|shouts?|sighs?|screams?|claps?|knocks?)\b|[\u4e00-\u9fff]",
        ctx,
    )


def eligible(q):
    if not allowed(q):
        return False
    h = q["source_metadata"]["header"].lower()
    tail = q["source_metadata"]["tail"].lower()
    if not re.fullmatch(r"[\s\S]*?non_diegetic_music:\s*(?:n/a|none)\.?\s*", tail):
        return False
    b = q["prompt"].lower().split("[shot 1]")[-1].split("overall_soundscape:")[0]
    x = " ".join((h, b, tail.split("non_diegetic_music:")[0]))
    for phrase in (
        "no crowd chatter, no vendor calls, and no speech-like background voices",
        "no laughter is added to the audio",
        "no speech-like background voices",
        "no background voices",
        "no vocalization from her",
        "no vocal sound from her",
        "never source dialogue",
    ):
        x = x.replace(phrase, "")
    conflicts = r"\b(?:play|plays|speak|speaks|talk\w*|voic(?:es|ing)|crowd|vendor|calls?|hum(?:s|ming)?|laughs|out loud|chirps?|birds?|cries|barks?|slams?|thunder|breath sounds?|conversation\w*|gasps?|(?:original|reference|uploaded|source) (?:audio|sound|track)|(?:keep|retain|use|preserve) (?:the )?recording|spoken words? by|chant\w*|shout\w*|scream\w*|vocals?|musical|score|instrumental|ringing|applause|whistles?|chatter|announcements?)\b"
    return not re.search(conflicts, x)


def _bed_edges(a, b, votes, *, compact=False, narrow=False):
    """Check narrow gaps missed by the grid or too short for the standard bed."""
    if compact:
        # Work on the sample clock. Within 1e-6 sample, discard only float
        # cancellation noise from translating timestamps to the shot origin.
        width = 29440 if narrow else 35840
        slack = 38400 - width
        left = int(np.ceil(a * rate - 1e-6)) + 4160
        start_limit = a * rate + 4160
        end = int(np.floor(b * rate + 1e-6)) - 3840 - width
        end_limit = b * rate - 3840
        for start, stop in sorted(pair for vote in votes for pair in vote):
            if left > end:
                return
            right = min(end, int(np.floor(start * rate + 1e-6)) - 7360 - width)
            fits = min(end_limit, start * rate - 7360) - start_limit >= 38400 - 1e-6
            if not fits and 0 <= right - left < slack:
                yield ((left + right) // 2) / rate
            left = max(left, int(np.ceil(stop * rate - 1e-6)) + 7360)
            start_limit = max(start_limit, stop * rate + 7360)
        if end_limit - start_limit < 38400 - 1e-6 and 0 <= end - left < slack:
            yield ((left + end) // 2) / rate
        return
    left = int(np.ceil((a + 0.13) * rate))
    end = int(np.floor((b - 1.32) * rate))
    for start, stop in sorted(pair for vote in votes for pair in vote):
        if left > end:
            return
        right = min(end, int(np.floor((start - 1.43) * rate)))
        if left <= right and right - left < rate // 20:
            yield ((left + right) // 2) / rate
        left = max(left, int(np.ceil((stop + 0.23) * rate)))
    if left <= end and end - left < rate // 20:
        yield ((left + end) // 2) / rate


def findbed(v, edges, votes, props, *, edges_only=False, compact=False, narrow=False):
    samples = (29440 if narrow else 35840) if compact else 38400
    pool = []
    for j, (a, b) in enumerate(itertools.pairwise(edges)):
        if re.search(
            "footfalls?|footsteps?|steps on", props[j]["prompt"], re.IGNORECASE
        ):
            continue
        starts = (_bed_edges(a, b, votes, compact=compact, narrow=narrow) if edges_only or compact
                  else np.arange(a + 0.13, b - 1.32, 0.05))
        for i in starts:
            if not compact and any(y > i - 0.23 and x < i + 1.43 for vote in votes for x, y in vote):
                continue
            first = round(i * rate)
            bed = v[first : first + samples]
            if len(bed) != samples:
                continue
            z = bed.reshape(samples // 640, -1)
            db = 10 * np.log10(np.mean(z * z, axis=1) + 1e-12)
            lo, mid, hi = np.percentile(db, [5, 50, 95])
            crest = 20 * np.log10(np.max(abs(bed)) + 1e-10) - mid
            if not -59 < mid < -23 or hi - lo > 10 or crest > 21:
                continue
            pool.append((float(hi - lo + 0.12 * crest), first))
    if not pool:
        return None
    _, i = min(pool)
    return i


def texture(bed, size, k):
    rng = np.random.default_rng(42)
    width = int(rate * 0.42)
    stride = width // 2
    window = np.hanning(width)[:, None] ** 0.5
    out = np.zeros((size + width * 2, bed.shape[1]))
    for i in range(0, size + width, stride):
        a = rng.integers(0, len(bed) - width)
        grain = bed[a : a + width]
        wave = np.fft.rfft(grain, axis=0)
        phase = rng.uniform(-np.pi, np.pi, (len(wave), 1))
        phase[0] = 0
        grain = np.fft.irfft(wave * np.exp(1j * phase), n=width, axis=0)
        out[i : i + width] += window * grain
    return out[width : width + size].astype("<f")


def _same(body, prompt, slots):
    def norm(x):
        return " ".join(x.split())

    part = prompt.split("[Shot 1]")[1].split("overall_soundscape:")[0]
    remap = re.sub(
        r"<Picture ([1-9])>",
        lambda m: "<Picture " + str(slots[int(m[1]) - 1]) + ">",
        part,
    )
    return norm(remap).startswith(norm(body)) and bool(norm(body))


def _plan(source, plan):
    if (
        not isinstance(source, str)
        or not 0 < len(source) <= 24000
        or source.count("overall_soundscape:") != 1
    ):
        return
    if not isinstance(plan, str) or not 0 < len(plan) < 4000000:
        return
    data = json.loads(plan)
    if data["schema"] != "rh-native-plan-v1" or data["mode"] != "with_voice":
        return
    rows = data["segments"]
    if (
        not isinstance(rows, list)
        or not 3 <= len(rows) <= 120
        or data["count"] != len(rows)
    ):
        return
    script, tail = source.split("overall_soundscape:")
    parts = re.split(r"(?m)^\[Shot (\d+)\]", script)
    if parts[1::2] != [str(i + 1) for i in range(len(rows))]:
        return
    ends = [0]
    for i, q in enumerate(rows):
        if any(
            type(q[k]) is not int for k in ("shot", "segment_index", "output_start")
        ):
            return
        if q["shot"] != i or q["segment_index"] != i or q["output_start"] != ends[-1]:
            return
        if type(q["keep_count"]) != int or q["keep_count"] < 1:
            return
        ends.append(ends[-1] + q["keep_count"])
    if ends[-1] != data["output_frames"] or ends[-1] > 24 * 120:
        return
    j = len(rows)
    while j and rows[j - 1].get("visual_only") is True:
        j -= 1
    if (
        not j
        or len(rows) - j < 2
        or not rows[j - 1].get("text")
        or not 3 * 24 <= ends[-1] - ends[j] <= 35 * 24
    ):
        return
    slots = sorted(rows[j]["original_slots"])
    if (
        not slots
        or len(set(slots)) != len(slots)
        or any(type(n) != int or not 1 <= n <= 9 for n in slots)
    ):
        return
    if re.search(
        r"<Video|\b(?:keep|use|retain|play) (?:the )?(?:uploaded|reference|source|original) (?:sound|recording|audio)\b",
        parts[0],
        re.IGNORECASE,
    ):
        return
    actions = []
    # Speaker metadata may declare timbre for the earlier spoken shots only.
    # The audio reference must not be part of the ambience instructions.
    header = parts[0].lower()
    if "<audio" in header and (
        "voice timbre only" not in header or header.count("<audio") != 1
    ):
        return
    header = re.sub(
        r"voice identity referenced by <audio [1-9]>|the recording supplies voice timbre only, never source dialogue|spoken voice in (?:the )?dialogue shots|fixed speaking source|natural speaking pace|spoken lines only|spoken shots|assigned spoken language",
        " ",
        header,
    )
    if re.search(
        r"\b(?:voice|audio|recording|speech|sounds?|speaking|spoken|breath\w*|laugh\w*|footsteps?|footfalls?)\b",
        header,
    ):
        return
    for i in range(j, len(rows)):
        q = rows[i]
        if (
            not eligible(q)
            or any(q[k] is not False for k in ("guide_enabled", "continuation"))
            or q.get("local_cut_frames")
            or q.get("authored_insert_windows")
            or q.get("submitted_authored_cut_group")
        ):
            return
        if (
            sorted(q["original_slots"]) != slots
            or q["source_metadata"]["tail"].strip() != tail.strip()
        ):
            return
        body = parts[2 * i + 2]
        if not re.search(
            r"\b(?:no vocal(?:ization| sound)|without vocalization)\b",
            body,
            re.IGNORECASE,
        ):
            return
        if not _same(body, q["prompt"], q["original_slots"]):
            return
        if not re.match(
            r"\s*(?:This shot has )?no (?:dialogue|speech)\b", body, re.IGNORECASE
        ):
            return
        scope = (
            (body + " " + tail)
            .lower()
            .replace("handheld breathing quality", "")
            .replace("no laughter is added to the audio", "")
            .replace("no vocal sound", "")
            .replace("no vocalization", "")
            .replace("no speech-like background voices", "")
            .replace("no background voices", "")
        )
        if re.search(
            r"\b(?:cars?|creaks?|rings?|giggl\w*|spoken ad lib|background speech|hear footsteps?|footsteps? throughout|footfalls? throughout|explicit sound|drums?|guitar|piano|chimes?|beeps?|horns?|barking|chirping|whistling|yell(?:s|ing|ed)?|snaps?|rustl\w*|splashes|clicks?|taps?|vocals?|audibly|breath\w*|says?|voice|voices|vocalization|soundtrack|song|shutter|laughter|giggling|laughing|echo\w*|bangs?|weeping|groans?|exhales?|inhales?|bgm|siren\w*|honk\w*|crash\w*|sing|tune|audio|sobs?)\b",
            scope + " " + header,
        ):
            return
        if re.search("footfalls?|footsteps?|steps on", tail, re.IGNORECASE):
            return
        if re.search("footfalls?|footsteps?|steps on", body, re.IGNORECASE):
            if i != j or re.search(
                r"\b(?:throughout|continuous|until|end|last|late|later|finally|still walking)\b",
                body,
                re.IGNORECASE,
            ):
                return
            if not re.search(
                r"\b(?:stops|stopped|halts|stands still)\b", body, re.IGNORECASE
            ):
                return
            actions.append(i)
    return rows, ends, j, actions


def _parse(tokens, duration):
    if not isinstance(tokens, str) or len(tokens) > 20000 or not tokens.strip():
        return []
    result = []
    for token in tokens.split(","):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*", token)
        if not m:
            return []
        a, b = map(float, m.groups())
        if not 0 <= a < b <= duration + 0.01 or (result and a < result[-1][1]):
            return []
        result.append((a, min(duration, b)))
    return result


def _after_impulses(y, left, right, boundary, end):
    # A padded voice span may overlap short transients. Require a quiet
    # separation before sustained speech. Never advance into a protected action.
    if left < boundary - 0.38 or right - boundary < 0.50:
        return None
    chunk = rate // 50
    start = round(boundary * rate)
    stop = min(round(min(right, end) * rate), start + 38 * chunk)
    n = (stop - start) // chunk
    if n < 10:
        return None
    rms = np.sqrt(np.mean(y[start:start+n*chunk].reshape(n, -1)**2, axis=1))
    floor = max(0.04, 4 * float(np.percentile(rms, 20)))
    onsets = np.flatnonzero(np.convolve(rms > floor, np.ones(5), "valid") == 5)
    if not len(onsets):
        return None
    k = int(onsets[0])
    while k > 0 and rms[k-1] > floor * 0.6:
        k -= 1
    if boundary + k * 0.02 < left - 0.08:
        return None
    if k < 5 or np.max(rms[k-5:k]) > floor * 0.6:
        return None
    return boundary + (k-5) * 0.02


def _after_action(y, left, right, boundary):
    """Trim only leading detector padding, leaving the protected action intact."""
    if boundary - left > 0.12 or right - boundary < 0.6:
        return None
    first = round(boundary * rate)
    chunk = rate // 50
    probe = y[first : first + 20 * chunk]
    if len(probe) != 20 * chunk:
        return None
    energy = np.mean(probe.reshape(20, chunk, -1) ** 2, axis=(1, 2))
    # Require 100 ms of sustained energy after at least 120 ms of separation.
    floor = max(0.04 ** 2, 16 * float(np.median(energy[:6])))
    peaks = np.flatnonzero(np.convolve(energy > floor, np.ones(5), "valid") == 5)
    if not len(peaks) or peaks[0] < 6:
        return None
    onset = boundary + int(peaks[0]) * 0.02
    return onset - 0.12



def _short_ambience_gap(y, end, start, high, edges, extended=False):
    # Only join already confirmed edits across a sustained, unprotected bed.
    gap = start - end
    if not 0.42 <= gap <= (0.60 if extended is True else 0.49):
        return False
    if any(end <= e <= start for e in edges):
        return False
    if not (any(abs(r - end) <= 0.04 for _, r in high)
            and any(abs(l - start) <= 0.04 for l, _ in high)):
        return False
    middle = y[round((end + 0.12) * rate):round((start - 0.09) * rate)]
    blocks = np.array_split(middle.astype(np.float64), 10)
    level = np.array([np.mean(v * v) for v in blocks])
    if np.min(level) < 0.012 ** 2 or np.max(level) > 10 * np.min(level):
        return False
    if any(np.max(abs(v)) ** 2 > 36 * power for v, power in zip(blocks, level)):
        return False
    power = abs(np.fft.rfft(middle.mean(axis=1) * np.hanning(len(middle)))) ** 2
    if np.sum(np.partition(power, -6)[-6:]) > 0.55 * np.sum(power):
        return False
    return True


def _supported_peaks(y, offset, local, votes, edges, actions, first_shot):
    # Both masks must cover each peak with margin in one non-action shot.
    # Reject sustained overload and sharp transients. Do not normalize audio.
    peaks = np.flatnonzero(np.max(np.abs(local), axis=1) > .99)
    if not len(peaks) or len(peaks) > rate // 50 or np.max(np.abs(local)) > 1:
        return False
    if not np.isfinite(local).all():
        return False
    for group in np.split(peaks, np.flatnonzero(np.diff(peaks) > rate // 100) + 1):
        if group[-1] - group[0] >= rate // 50 or len(group) > rate // 1000:
            return False
        lo, hi = int(group[0]) + offset, int(group[-1]) + offset
        left, right = lo / rate - .12, hi / rate + .12
        shot = int(np.searchsorted(edges, left, side="right")) - 1
        if shot < 0 or shot + 1 >= len(edges) or right >= edges[shot + 1] or first_shot + shot in actions:
            return False
        if len(votes) != 2 or not all(any(l <= left and r >= right for l, r in mask) for mask in votes):
            return False
        for i in (lo, hi):
            wave = y[i-rate//100:i+rate//100]
            if len(wave) != rate//50 or np.mean(wave.astype(np.float64)**2) < .04:
                return False
        for block in (y[lo-rate//20:lo], y[hi+1:hi+1+rate//20]):
            if len(block) != rate//20 or np.mean(block.astype(np.float64)**2) < .0025:
                return False
    return True


def _clean(x, spec, low, high, protect_actions_separately=False, smooth_short_gaps=False, refine_bed_edges=False, allow_short_bed=False, refine_action_tail=False, protect_peak_context=False):
    rows, ends, j, actions = spec
    a = round(rate * ends[j] / 24)
    y = x[a:]
    if abs(len(x) - round(rate * ends[-1] / 24)) > rate / 24:
        return
    edges = [(f - ends[j]) / 24 for f in ends[j:]]
    duration = len(x) / rate
    start = a / rate
    votes = []
    for raw in (low, high):
        windows = _parse(raw, duration)
        if not windows:
            return
        votes.append([(s - start, e - start) for s, e in windows if e > start])
    strong = []
    for l, r in votes[0]:
        if l < 0.35 or r - l < 0.28:
            continue
        overlap = sum(max(0, min(b, r) - max(u, l)) for u, b in votes[1])
        if overlap < 0.65 * (r - l):
            continue
        edit_start = l - 0.17
        boundary = max(1.7, 0.52 * edges[1])
        adjust = refine_action_tail is True and protect_actions_separately is True
        if actions and l < edges[1] and (l < boundary or (adjust and l < boundary + 0.3)):
            if protect_actions_separately is not True:
                return
            if adjust:
                edit_start = _after_impulses(y, l, r, boundary, edges[1])
            else:
                edit_start = _after_action(y, l, r, boundary)
            if edit_start is None:
                continue
            # Both detectors must support the remaining interval independently.
            onset = edit_start + (0.10 if adjust else 0.12)
            support = sum(max(0, min(b, r) - max(u, onset)) for u, b in votes[1])
            if r - onset < 0.28 or support < 0.65 * (r - onset):
                continue
        if strong and (l - strong[-1][1] < 0.42 or (
            smooth_short_gaps is True
            and _short_ambience_gap(
                y, strong[-1][1], l, votes[1], edges,
                extended=(
                    protect_peak_context is True
                    and j + int(np.searchsorted(edges, l, side="right")) - 1 not in actions
                    and l - strong[-1][1] <= 0.60
                    and _supported_peaks(y, round(l * rate), y[round(l * rate):round(r * rate)], votes, edges, actions, j)
                ),
            )
        )):
            strong[-1][1] = r
        else:
            strong.append([edit_start, r])
    if not strong:
        return
    donor = findbed(y, edges, votes, rows[j:])
    if donor is None and refine_bed_edges is True:
        donor = findbed(y, edges, votes, rows[j:], edges_only=True)
    samples = 38400
    if donor is None and allow_short_bed is True:
        donor = findbed(y, edges, votes, rows[j:], compact=True)
        samples = 35840  # 1.12 s, keeping 230 ms on each side of speech.
    if donor is None and refine_action_tail is True and allow_short_bed is True:
        donor = findbed(y, edges, votes, rows[j:], compact=True, narrow=True)
        samples = 29440
    if donor is None:
        return
    bed = y[donor : donor + samples]
    # Reject musical or strongly periodic backgrounds and isolated sharp events.
    z = bed.mean(axis=1)
    power = abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2
    if np.sum(np.partition(power, -10)[-10:]) > 0.45 * np.sum(power):
        return
    d = np.diff(bed, axis=0)
    high_level = 10 * np.log10(
        1e-13 + np.mean(d[:-1279].reshape(-1, 1280, d.shape[1]) ** 2, axis=(1, 2))
    )
    if np.ptp(high_level) > 14:
        return
    out = x.copy()
    info = []
    fade = int(0.08 * rate)
    ramp = np.linspace(0, np.pi / 2, fade)[:, None]
    for l, r in strong:
        u = round(l * rate)
        b = min(len(y), round((r + 0.20) * rate))
        if b > len(y) - 0.1 * rate:
            b = len(y)
        if u < 0 or b - u < 2 * fade or (info and u < info[-1][1]):
            return
        if actions and u < 1.45 * rate:
            return
        if b > donor and u < donor + samples:
            return
        local = y[u:b]
        if np.max(abs(local)) > 0.99 and (
            protect_peak_context is not True
            or not _supported_peaks(y, u, local, votes, edges, actions, j)
        ):
            return
        # Preserve sharp physical transients even when a voice mask includes them.
        chunk = rate // 50
        # A block starting on the last few samples of a syllable can look
        # impulsive. Measure energy on both sides of each peak instead.
        energy = np.mean(local.astype(np.float64) ** 2, axis=1)
        prefix = np.concatenate(([0.0], np.cumsum(energy)))
        pos = np.where(np.max(abs(local), axis=1) > 0.025)[0]
        lo = np.maximum(0, pos - chunk // 2)
        hi = np.minimum(len(local), pos + chunk // 2)
        rms2 = (prefix[hi] - prefix[lo]) / (hi - lo)
        if np.any(np.max(abs(local[pos]), axis=1) ** 2 > 81 * rms2):
            return
        patch = texture(bed, b - u, fade)
        patch[:fade] = local[:fade] * np.cos(ramp) + patch[:fade] * np.sin(ramp)
        if b != len(y):
            patch[-fade:] = patch[-fade:] * np.cos(ramp) + local[-fade:] * np.sin(ramp)
        if not np.all(np.isfinite(patch)) or np.max(abs(patch)) > 1:
            return
        out[a + u : a + b] = patch
        info.append((u, b))
    return out, {
        "donor": (a + donor) / rate,
        "edits": [((a + u) / rate, (a + b) / rate) for u, b in info],
    }


class PPCQuietTail:
    CATEGORY = "PPC/audio"
    FUNCTION = "apply"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "enabled": ("BOOLEAN", {"default": False}),
                "mixed": ("BOOLEAN", {"forceInput": True}),
                "previously_selected": ("BOOLEAN", {"forceInput": True}),
                **{k: ("STRING", {"forceInput": True}) for k in ("source", "plan")},
                **{
                    k: ("STRING", {"forceInput": True, "lazy": True})
                    for k in ("low", "high")
                },
            },
            "optional": {
                "protect_actions_separately": ("BOOLEAN", {"default": False}),
                "smooth_short_gaps": ("BOOLEAN", {"default": False}),
                "refine_bed_edges": ("BOOLEAN", {"default": False}),
                "allow_short_bed": ("BOOLEAN", {"default": False}),
                "refine_action_tail": ("BOOLEAN", {"default": False}),
                "protect_peak_context": ("BOOLEAN", {"default": False}),
            },
        }

    @staticmethod
    def _eligible(audio, enabled, source, plan, mixed=True, previously_selected=True):
        if (
            enabled is not True
            or mixed is not False
            or previously_selected is not False
        ):
            return
        try:
            if type(audio["sample_rate"]) is not int or audio["sample_rate"] != rate:
                return
            w = audio["waveform"]
            if (
                not isinstance(w, torch.Tensor)
                or w.dtype != torch.float32
                or w.ndim != 3
                or w.shape[0] != 1
                or w.shape[1] not in (1, 2)
                or w.shape[2] > 121 * rate
                or w.device.type != "cpu"
                or w.layout != torch.strided
            ):
                return
            spec = _plan(source, plan)
            if spec and abs(w.shape[-1] - round(rate * spec[1][-1] / 24)) <= rate / 24:
                return spec
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            RecursionError,
        ):
            return

    def check_lazy_status(
        self,
        audio,
        enabled,
        source,
        plan,
        low=None,
        high=None,
        mixed=True,
        previously_selected=True,
        protect_actions_separately=False,
        smooth_short_gaps=False,
        refine_bed_edges=False,
        allow_short_bed=False,
        refine_action_tail=False,
        protect_peak_context=False,
    ):
        spec = self._eligible(audio, enabled, source, plan, mixed, previously_selected)
        if not spec:
            return []
        if low is None:
            return ["low"]
        start = spec[1][spec[2]] / 24
        intervals = _parse(low, audio["waveform"].shape[-1] / rate)
        if not any(a >= start + 0.35 and b - a >= 0.28 for a, b in intervals):
            return []
        return ["high"] if high is None else []

    def apply(
        self,
        audio,
        enabled,
        source,
        plan,
        low=None,
        high=None,
        mixed=True,
        previously_selected=True,
        protect_actions_separately=False,
        smooth_short_gaps=False,
        refine_bed_edges=False,
        allow_short_bed=False,
        refine_action_tail=False,
        protect_peak_context=False,
    ):
        spec = self._eligible(audio, enabled, source, plan, mixed, previously_selected)
        if spec:
            x = audio["waveform"][0].detach().resolve_neg().T.numpy()
            if not np.isfinite(x).all():
                return audio, False
            result = _clean(x, spec, low, high, protect_actions_separately, smooth_short_gaps, refine_bed_edges, allow_short_bed, refine_action_tail, protect_peak_context)
            if result is not None:
                return {
                    **audio,
                    "waveform": torch.from_numpy(result[0].T.copy()).unsqueeze(0),
                }, True
        return audio, False


NODE_CLASS_MAPPINGS = {"PPCQuietTail": PPCQuietTail}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCQuietTail": "PPC Nonverbal Ambience Tail"}
