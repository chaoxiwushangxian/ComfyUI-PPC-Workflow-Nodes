"""Short isolated transients at native dialogue joins, without changing the clock.

The probe is opt-in. It returns unchanged audio for unsupported formats, missing
provenance or a protected route. Only the verifier exposes an accepted repair.
"""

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
        lo, on, end, hi = span
        # Leave ambiguous onsets intact when the recovery ramp would hit
        # the edge of the analysis window. Skip all transcript requests.
        if protect_long_onset is True and hi >= round(sr * 0.180):
            return None
        y = x.copy()
        floor = 0.012 if end <= round(sr * 0.09) else 0.035
        y[lo:on] *= np.linspace(1, floor, on - lo)[:, None]
        y[on:end] *= floor
        y[end:hi] *= np.linspace(floor, 1, hi - end)[:, None]
        candidate = dict(current, waveform=a.new_tensor(y.T[None]))
        probes = (
            [current]
            + [dict(current, waveform=a[..., v * 32 :].clone()) for v in (190, 250)]
            + [candidate]
        )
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


def _confirm_text(review, clips):
    """Single local model lifetime. Every uncertainty requests the wired verifier."""
    import math
    import soundfile as sf
    import tempfile
    from pathlib import Path
    import folder_paths

    target = norm(review[0])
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
    texts = []
    with tempfile.TemporaryDirectory(dir=folder_paths.get_temp_directory()) as folder:
        path = Path(folder) / "review.wav"
        for item in clips:
            pcm = item["waveform"][0].detach().cpu().numpy().T
            if not np.isfinite(pcm).all():
                return None
            sf.write(str(path), pcm, 32000, subtype="PCM_16")
            result = model.transcribe(
                str(path), language="zh", initial_prompt="普通话，简体中文。",
                word_timestamps=False, temperature=0, fp16=False, verbose=None)
            segments = result["segments"]
            if len(segments) != 1 or norm(result["text"]) != target:
                return None
            seg = segments[0]
            if (norm(seg["text"]) != target or seg["temperature"] != 0
                    or not all(math.isfinite(seg[k]) for k in
                               ("no_speech_prob", "avg_logprob", "compression_ratio"))
                    or seg["no_speech_prob"] >= 0.5 or seg["avg_logprob"] < -0.6
                    or seg["compression_ratio"] > 2.0):
                return None
            texts.append(result["text"])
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
            },
        }

    RETURN_TYPES = ("PPC_JOIN_REVIEW", "AUDIO", "AUDIO", "AUDIO", "AUDIO")
    RETURN_NAMES = ("review", "original", "after_190ms", "after_250ms", "preview")
    FUNCTION = "inspect_join"
    CATEGORY = "PPC/audio"

    def inspect_join(self, **kwargs):
        local = kwargs.pop("local_text_review", False)
        probe = propose_audio(**kwargs)
        x = kwargs["current"]
        if not probe:
            return (("", x, x), x, x, x, x)
        text, clips = probe
        review = (text, x, clips[-1])
        if local is True and kwargs.get("protect_long_onset") is True:
            try:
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
