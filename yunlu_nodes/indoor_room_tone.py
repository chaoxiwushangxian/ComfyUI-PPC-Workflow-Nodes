"""Optional synthetic room tone for a whole, explicitly ambience-only render.

The input waveform supplies layout and sample count only. There is no attempt
to preserve original sound or to recover a recording from interfering speech.
"""
import json
import re

import numpy as np
import torch

_BED = re.compile(
    r"(?i)(?:(?:soft|steady|natural|quiet|continuous|gentle|indoor|subtle) +){0,6}"
    r"room tone(?: only)?\.?(?:\s+No (?:speech|dialogue)\.)?"
)
_PROTECTED = re.compile(
    r"(?i)<(?:d|subject|video|audio)\b|[^\x00-\x7f]|"
    r"\b(?:music\w*|voice\w*|sing\w*|vocal\w*|hum\w*|spoken|dialog\w*|narrat\w*|"
    r"speech|talk\w*|speak\w*|whisper\w*|mouth\w*|lip\w*|sound\w*|noise\w*|"
    r"audio|fx|sfx|foley|mute\w*|silen\w*|song\w*|original|record\w*|"
    r"knock\w*|footsteps?|clink\w*|tap\w*|rustl\w*|click\w*|chant\w*|"
    r"rain\w*|wind|bird\w*|wave\w*|splash\w*|breath\w*|crowd\w*|"
    r"laugh\w*|cough\w*|appla\w*|sigh\w*|ring\w*|bell\w*|beep\w*|"
    r"audible|hear\w*|preserve|override|instead|except|bgm|track\w*|"
    r"outside|outdoors?|exterior|street|beach|forest|ocean)\b"
)


def _eligible(source, plan, flags):
    if not isinstance(source, str) or not 1 <= len(source) <= 65536:
        return False
    if not isinstance(flags, str) or not re.fullmatch(
        r"(?i)(?:true|false)(?:,(?:true|false)){8}\|true,true,true\|true,true,true\|\d{1,3}(?:\.\d+)?", flags
    ):
        return False
    if not isinstance(plan, str) or len(plan) > 2_000_000:
        return False
    try:
        data = json.loads(plan)
    except (ValueError, RecursionError):
        return False
    if not isinstance(data, dict) or data.get("schema") != "rh-native-plan-v1" or data.get("mode") != "without_voice":
        return False
    fields = re.split(r"(?im)^[ \t]*(?:overall_soundscape|non_diegetic_music):", source)
    if len(fields) != 3 or not _BED.fullmatch(fields[1].strip()) or not re.fullmatch(r"(?i)(?:none|n/a)\.?", fields[2].strip()):
        return False
    if re.findall(r"(?im)^[ \t]*(overall_soundscape|non_diegetic_music):", source.lower()) != ["overall_soundscape", "non_diegetic_music"]:
        return False
    sections = re.split(r"(?im)^\[Shot [1-9]\d*\]", fields[0])
    segments = data.get("segments")
    if not isinstance(segments, list) or not 0 < len(segments) == len(sections) - 1 == data.get("count"):
        return False
    if _PROTECTED.search(re.sub(r"(?i)\bNo dialogue\.", "", fields[0])):
        return False
    for i, (section, seg) in enumerate(zip(sections[1:], segments)):
        if not re.search(r"(?i)\bNo dialogue\.", section) or not isinstance(seg, dict):
            return False
        if seg.get("shot") != i or seg.get("text") != "" or seg.get("source_blocks") != []:
            return False
        if seg.get("visual_only") is not True or seg.get("native_audio") is not True or seg.get("guide_enabled") is not False:
            return False
    return True


def _bed(n, rate, channels):
    rng = np.random.default_rng(47303)
    t = np.arange(n) / rate

    def layer():
        x = np.zeros(n)
        for hz, weight in ((260, 0.55), (830, 0.44), (2800, 0.25), (8200, 0.09)):
            control = np.arange(int(n * hz / rate) + 2) / hz
            x += weight * np.interp(t, control, rng.standard_normal(len(control)))
        x -= x.mean()
        return x

    shared = layer()
    out = np.stack([shared + 0.45 * layer() for _ in range(channels)])
    out *= 10 ** (-46 / 20) / np.sqrt(np.mean(out ** 2))
    ramp = np.sin(np.linspace(0, np.pi / 2, rate // 25)) ** 2
    out[:, :len(ramp)] *= ramp
    out[:, -len(ramp):] *= ramp[::-1]
    return out.astype(np.float32)


class PPCIndoorRoomTone:
    CATEGORY = "PPC/audio"
    FUNCTION = "render"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "synthesized")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",), "enabled": ("BOOLEAN", {"default": False}),
            **{k: ("STRING", {"forceInput": True}) for k in ("source", "plan", "flags")},
        }}

    def render(self, audio, enabled, source, plan, flags):
        if enabled is not True or not _eligible(source, plan, flags) or not isinstance(audio, dict):
            return audio, False
        x, rate = audio.get("waveform"), audio.get("sample_rate")
        if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.shape[:2] not in ((1, 1), (1, 2)):
            return audio, False
        if type(rate) is not int or rate not in (24000, 32000, 44100, 48000) or not rate <= x.shape[-1] <= rate * 32:
            return audio, False
        if x.dtype != torch.float32 or not torch.isfinite(x).all():
            return audio, False
        y = torch.from_numpy(_bed(x.shape[-1], rate, x.shape[1])).unsqueeze(0).to(x.device)
        return {**audio, "waveform": y}, True


NODE_CLASS_MAPPINGS = {"PPCIndoorRoomTone": PPCIndoorRoomTone}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCIndoorRoomTone": "PPC Synthetic Indoor Room Tone"}
