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


def _restore_intervals(x, sr, plan, idx, text):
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
    verify_local_picture_slots=False, **_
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
            "optional": {"verify_local_picture_slots": ("BOOLEAN", {"default": False})},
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
            w[0].detach().cpu().float().numpy().T, 32000, p, i, intervals
        )
        if not edit:
            return audio, False
        result = w.clone()
        result[0, :, edit[0] :] = w.new_tensor(z[edit[0] :].T.copy())
        return dict(audio, waveform=result), True


NODE_CLASS_MAPPINGS = {"PPCSilentExpressionTail": PPCSilentExpressionTail}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCSilentExpressionTail": "PPC Silent Expression Tail"}
