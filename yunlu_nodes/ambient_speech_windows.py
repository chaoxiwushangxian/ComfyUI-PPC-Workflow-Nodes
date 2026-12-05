"""Suppress detected speech only on an explicitly selected ambience track."""

import math
import re

import torch

from .scene_ambience_repair import PPCSceneAmbienceRepair


class PPCAmbientSpeechWindows:
    CATEGORY = "PPC/audio"
    FUNCTION = "apply"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "enabled": ("BOOLEAN", {"default": False}),
            "time_segments": ("STRING", {"default": ""}),
            "fade_ms": ("FLOAT", {"default": 25.0, "min": 0.0, "max": 100.0}),
        }}

    def apply(self, audio, enabled, time_segments, fade_ms):
        if not enabled or not isinstance(time_segments, str) or not time_segments.strip():
            return audio, False
        wave = audio["waveform"]
        rate = audio["sample_rate"]
        if wave.ndim != 3 or wave.shape[0] != 1 or not wave.is_floating_point() or rate <= 0:
            return audio, False
        count = wave.shape[-1]
        windows = []
        for token in time_segments.split(","):
            match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*", token)
            if not match:
                return audio, False
            start, end = map(float, match.groups())
            if not 0 <= start < end <= count / rate + 0.01:
                return audio, False
            left, right = round(start * rate), min(count, round(end * rate))
            if left >= right:
                return audio, False
            windows.append((left, right))
        if not math.isfinite(fade_ms) or not 0 <= fade_ms <= 100:
            return audio, False
        fade = round(rate * fade_ms / 1000)
        gain = torch.ones(count, device=wave.device, dtype=torch.float32)
        for left, right in windows:
            begin, stop = max(0, left - fade), min(count, right + fade)
            gain[left:right] = 0
            if fade:
                before = torch.arange(left - begin, 0, -1, device=wave.device) / fade
                after = torch.arange(stop - right, device=wave.device) / fade
                gain[begin:left] = torch.minimum(gain[begin:left], before)
                gain[right:stop] = torch.minimum(gain[right:stop], after)
        return {**audio, "waveform": wave * gain.to(wave.dtype)}, True


NODE_CLASS_MAPPINGS = {
    "PPCAmbientSpeechWindows": PPCAmbientSpeechWindows,
    "PPCSceneAmbienceRepair": PPCSceneAmbienceRepair,
}
