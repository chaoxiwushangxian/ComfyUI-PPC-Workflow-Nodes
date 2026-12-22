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
):
    if (
        enabled is not True
        or visual is not True
        or any(k is not False for k in [mixed, narration, special])
    ):
        return current, False
    try:
        c = json.loads(clock)
        p = json.loads(plan)
        q = json.loads(live)
        h = json.loads(state)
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
            or q != p["segments"][i]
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
            a.shape[-1] != round(start * sr / 24)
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
    except (TypeError, KeyError, IndexError, ValueError, AttributeError, OverflowError):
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
        return {"required": fields}

    FUNCTION = "run"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")
    CATEGORY = "PPC/audio"

    def run(self, **inputs):
        return transition(**inputs)


NODE_CLASS_MAPPINGS = {"PPCQuietMusicOnset": PPCQuietMusicOnset}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCQuietMusicOnset": "PPC Quiet Music Onset"}
