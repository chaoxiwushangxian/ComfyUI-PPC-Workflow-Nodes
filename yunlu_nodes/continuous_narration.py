"""Opt-in timed single-narrator routing. Never infer dialogue from a visual prompt."""

import json
import math
import re

SPAN = re.compile(
    r"(?i)(?:^|(?<=[.!?。！？，,]))[ \t]*(?:the )?narrator delivers (?:one|a) continuous off[- ]screen (?:narration|voice[- ]?over) across shots? 1\s*(?:[-–—]|to|through)\s*([1-9]\d?)\s*:\s*((?:the )?narrator \(S(\d+)\) says in an off[- ]screen voice[- ]?over:\s*)\Z",
    re.MULTILINE,
)
EXTERNAL = re.compile(
    r"(?i)<\s*(?:audio|video|motion)\b|@(?:音频|视频)|\b(?:singing|lyrics|duet|replay|reuse audio|pause|pauses for|without narration|no narration|mute narration|no voiceover|no speech|silent shot|silence|do not speak|no dialogue)\b|原声直出|无旁白|暂停旁白|全程静音|指定停顿"
)
TAG = re.compile(r"<d>\[Chinese\]([^<>\r\n]+)</d>")
SAFE_TAIL = re.compile(r"(?i)\s*(?:while nobody on screen is speaking\.?)?\s*")
HAN = re.compile("[\u3400-\u9fff]")


def partition(text, durations):
    """Minimize worst pacing distortion subject to intact clauses and exact text."""
    if not 2 <= len(durations) <= 16 or not 1 <= len(text) <= 640:
        return None
    if not all(math.isfinite(t) and 0.5 <= t <= 30 for t in durations):
        return None
    if re.search(r"[^\u3400-\u9fff，。；：、！？“”‘’《》 \t]", text):
        return None
    spans, stack, start = [], [], 0
    ends = {"“": "”", "‘": "’", "《": "》"}
    for i, ch in enumerate(text):
        if ch in ends:
            stack.append(ends[ch])
        if ch in ends.values() and (not stack or stack.pop() != ch):
            return None
        if not stack and (ch in "，。；！？" or i + 1 == len(text)):
            chunk = text[start : i + 1]
            if not HAN.search(chunk):
                return None
            spans.append(chunk)
            start = i + 1
    if stack or not len(durations) <= len(spans) <= 80:
        return None
    units = [0]
    for part in spans:
        units.append(units[-1] + len(HAN.findall(part)))
    rate = units[-1] / sum(durations)
    if rate > 8:
        return None
    states = {0: (0.0, 0.0, [])}
    for i, seconds in enumerate(durations):
        next_states = {}
        for left, (worst, cost, split) in states.items():
            for right in range(left + 1, len(spans) - len(durations) + i + 2):
                size = units[right] - units[left]
                if size > 70 or size / seconds > 8.5:
                    break
                error = abs(size / seconds - rate)
                option = (
                    max(worst, error),
                    cost + error**2,
                    split + ["".join(spans[left:right])],
                )
                if right not in next_states or option < next_states[right]:
                    next_states[right] = option
        states = next_states
    return states.get(len(spans), (None, None, None))[2]


def distribute(raw, seconds):
    d = json.loads(raw)
    shots, rows = d["shots"], d["rows"]
    if (
        d["schema"] != "rh-native-source-v1"
        or d["mode"] != "without_voice"
        or len(rows) != 1
        or not 2 <= len(shots) <= 16
    ):
        return None
    r = rows[0]
    if (
        r["language"] != "Chinese"
        or r["shot"] != 0
        or r["source_block"] != 0
        or r["voice"] is not None
        or d["inventory"].get("audios")
    ):
        return None
    if (
        EXTERNAL.search(d["source"])
        or len(
            re.findall(
                r"(?i)\bcontinuous (?:off[- ]screen )?(?:narration|voice[- ]?over)\b",
                d["source"],
            )
        )
        != 1
        or TAG.findall(d["source"]) != [r["text"]]
        or d["source"].count("<d>") != 1
    ):
        return None
    m = SPAN.search(r["action"])
    if shots[0]["body"] != r["action"] + r["raw_dialogue"] + shots[0]["tail"] or r.get(
        "participants"
    ):
        return None
    if (
        not m
        or int(m[1]) != len(shots)
        or m[3] != str(r["subject"])
        or not SAFE_TAIL.fullmatch(shots[0]["tail"])
    ):
        return None
    times, last = [], 0.0
    for i, shot in enumerate(shots):
        if (
            shot["shot"] != i
            or shot["parts"] != ([r] if i == 0 else [])
            or shot["visual_only"] != (i > 0)
        ):
            return None
        if i and re.search(
            r"(?i)\b(?:speaks?|narrates?|says?|sings?|whispers?|shouts?|talks?|replies|asks?|voice[- ]?over)\b|唱歌|说话|开口|口播|台词|旁白|画外音",
            shot["body"],
        ):
            return None
        if i and (
            shot["tail"] != shot["body"] or shot["text"] or shot["source_blocks"]
        ):
            return None
        a, b = shot["authored_start"], shot["authored_end"]
        if not math.isfinite(a) or abs(a - last) > 0.001 or not math.isfinite(b):
            return None
        times.append(b - a)
        last = b
    if not math.isfinite(seconds) or abs(last - seconds) > 0.01 or last > 60:
        return None
    chunks = partition(r["text"], times)
    if not chunks or "".join(chunks) != r["text"]:
        return None
    rows.clear()
    suffix = shots[0]["tail"]
    for i, (shot, chunk) in enumerate(zip(shots, chunks)):
        block = "<d>[Chinese]" + chunk + "</d>"
        action = (
            (r["action"][: m.start()] if i == 0 else shot["body"]).rstrip()
            + "\n"
            + m[2]
        )
        row = dict(
            r, source_block=i, shot=i, text=chunk, raw_dialogue=block, action=action
        )
        rows.append(row)
        # Body is the authored visual scope used by the identity/scene resolver.
        # Keep it byte-identical; only the per-window speech fields carry the narrator.
        shot.update(
            parts=[row], text=chunk, source_blocks=[i], tail=suffix, visual_only=False
        )
    # Retain original user source and shot metadata. Only the execution rows change.
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"))


class PPCContinuousNarrationV1:
    CATEGORY = "PPC/audio"
    FUNCTION = "apply"
    RETURN_TYPES = ("STRING", "BOOLEAN")
    RETURN_NAMES = ("source", "distributed")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": ("STRING", {"forceInput": True}),
                "mode": ("STRING", {"forceInput": True}),
                "seconds": ("FLOAT", {"forceInput": True}),
                "enabled": ("BOOLEAN", {"default": False}),
            }
        }

    def apply(self, source, mode, seconds, enabled=False):
        if (
            enabled is True
            and mode == "自定义时长"
            and isinstance(source, str)
            and len(source) <= 500000
        ):
            try:
                value = distribute(source, seconds)
                if value:
                    return value, True
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
                OverflowError,
                RecursionError,
            ):
                pass
        return source, False


# Only mixed native tracks with a signed-off ambience contract. Do not use
# model-decoded speech to decide where a script says speech is permitted.
ROOM = re.compile(
    r"(?is)\boverall_soundscape:\s*(?:(?:low|soft|quiet|natural|subtle|light|gentle)[, \t]+)?(?:non[- ]?verbal\s+)?(?:(?:location|room|car|indoor|outdoor|natural|background|shop|factory)\s+)?(?:ambience|room tone|ambient sounds?)(?: only)?[,.; ]+\s*(?:kept beneath the assigned dialogue with |with )?no (?:intelligible or speech-like background voices|background voices|background speech|additional voices)\.?\s*non_diegetic_music:\s*(?:N/A|None|No music)\.?\s*\Z"
)
MEDIA = re.compile(
    r"(?i)<\s*(?:audio|video|motion)\b|@(?:音频|视频)|\b(?:singing|lyrics|duet|replay|recording|whisper|continue speaking|continues speaking|across shots?|continuous narration)\b|原声直出|跨镜|连续旁白"
)
CUE = re.compile(
    r"(?i)\b(?:narrat\w*|says?|asks?|shouts?|speaks?|talks?|speaking|sing\w*|voice[- ]?over|dialogue|speech|whisper\w*|read aloud|responds?|replies|announc\w*)\b|说话|配音|旁白|画外音|喊声|说出|口播|对白|台词"
)
NEGATIVE = re.compile(
    r"(?im)(?:^|(?<=[.!?。]))[ \t]*(?:no (?:dialogue|speech|voiceover|narration)|nobody (?:on screen )?is speaking|无台词|无旁白|无对白)[.。](?=\s|$)"
)


def ranges(source, plan, frames):
    if (
        not isinstance(source, str)
        or len(source) > 48000
        or not isinstance(plan, str)
        or len(plan) > 2000000
    ):
        return ()
    if (
        MEDIA.search(source)
        or not ROOM.search(source)
        or source.lower().count("overall_soundscape:") != 1
    ):
        return ()
    parts = re.split(
        r"(?im)^[ \t]*\[Shot (\d+)\]", source.split("overall_soundscape:")[0]
    )
    data = json.loads(plan)
    windows = data["segments"]
    if (
        data["mode"] != "without_voice"
        or data["schema"] != "rh-native-plan-v1"
        or data["count"] != len(windows)
        or not 2 <= len(windows) <= 16
        or len(parts) != 1 + 2 * len(windows)
        or data["output_frames"] != frames
        or not TAG.search(source)
        or source.count("<d>") != len(TAG.findall(source))
        or TAG.search(parts[0])
    ):
        return ()
    out = []
    offset = 0
    for i, seg in enumerate(windows):
        body = parts[2 * i + 2]
        lines = TAG.findall(body)
        count = seg["keep_count"]
        if (
            parts[2 * i + 1] != str(i + 1)
            or type(count) != int
            or count < 1
            or seg["output_start"] != offset
            or seg["segment_index"] != i
            or seg["shot"] != i
            or seg["native_audio"] is not True
            or seg["continuation"] is not False
            or seg["guide_enabled"] is not False
            or seg["visual_only"] is not (not lines)
            or "".join(lines) != seg["text"]
            # Before visual prompt rendering the native plan has empty prompts.
            # Check both the authored words and the presence of speech blocks.
            or bool(seg["source_blocks"]) != bool(lines)
            or (seg["prompt"] != "" and TAG.findall(seg["prompt"]) != lines)
        ):
            return ()
        if not lines:
            if CUE.search(NEGATIVE.sub("", body)) or seg["source_blocks"]:
                return ()
            out.append((offset, offset + count))
        offset += count
    return tuple(out) if offset == frames and len(out) < len(windows) else ()


class PPCNarrationBedV1:
    CATEGORY = "PPC/audio"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": False}),
                "source": ("STRING", {"forceInput": True}),
                "plan": ("STRING", {"forceInput": True, "lazy": True}),
                "audio": ("AUDIO",),
                "aligned": ("BOOLEAN", {"forceInput": True, "lazy": True}),
                "background": ("AUDIO", {"lazy": True}),
            }
        }

    @staticmethod
    def spans(source, plan, audio):
        try:
            x = audio["waveform"]
            if (
                audio["sample_rate"] != 32000
                or x.ndim != 3
                or tuple(x.shape[:2]) != (1, 2)
                or not x.is_floating_point()
            ):
                return ()
            n = x.shape[-1]
            frames = round(n * 24 / 32000)
            if abs(n - round(frames * 32000 / 24)) > 1:
                return ()
            return ranges(source, plan, frames)
        except (
            KeyError,
            ValueError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
            RecursionError,
        ):
            return ()

    def check_lazy_status(
        self, enabled, source, audio, plan=None, aligned=None, background=None
    ):
        if (
            enabled is not True
            or not isinstance(source, str)
            or len(source) > 48000
            or not ROOM.search(source)
            or MEDIA.search(source)
            or not TAG.search(source)
        ):
            return []
        if plan is None:
            return ["plan"]
        if not self.spans(source, plan, audio):
            return []
        if aligned is None:
            return ["aligned"]
        return ["background"] if aligned is True and background is None else []

    def apply(self, enabled, source, audio, plan=None, aligned=None, background=None):
        if (
            enabled is not True
            or aligned is not True
            or not isinstance(background, dict)
        ):
            return audio, False
        intervals = self.spans(source, plan, audio)
        if not intervals or background.get("sample_rate") != 32000:
            return audio, False
        import torch

        x = audio["waveform"]
        y = background.get("waveform")
        if (
            not torch.is_tensor(y)
            or y.shape != x.shape
            or not y.is_floating_point()
            or not torch.isfinite(y).all()
            or not torch.isfinite(x).all()
        ):
            return audio, False
        dst = x.clone()
        for start, end in intervals:
            l = round(start * 32000 / 24)
            r = min(x.shape[-1], round(end * 32000 / 24))
            if end == round(x.shape[-1] * 24 / 32000):
                r = x.shape[-1]
            dst[..., l:r] = y[..., l:r].to(x)
        return {**audio, "waveform": dst}, True


NODE_CLASS_MAPPINGS = {
    "PPCContinuousNarrationV1": PPCContinuousNarrationV1,
    "PPCNarrationBedV1": PPCNarrationBedV1,
}
