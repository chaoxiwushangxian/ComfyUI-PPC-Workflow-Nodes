"""Validate speech intervals against the paired H3 decoder outputs."""
import math
import re

import torch


INTERVAL = re.compile(r"\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*")


def decoded_speech_clock(audio, vad, frame_count, fps):
    if fps != 24 or not isinstance(audio, dict) or not isinstance(vad, str):
        return None
    waveform, rate = audio.get("waveform"), audio.get("sample_rate")
    if (rate != 32000 or not isinstance(waveform, torch.Tensor)
            or waveform.ndim != 3 or waveform.shape[0] != 1 or not waveform.shape[1]):
        return None
    seconds = waveform.shape[-1] / rate
    if abs(seconds - frame_count / fps) > 1 / fps + 1e-8:
        return None
    intervals = []
    for part in vad.split(","):
        match = INTERVAL.fullmatch(part)
        if match is None:
            return None
        left, right = map(float, match.groups())
        if not 0 <= left < right <= seconds + 1 / rate:
            return None
        # Round outward so partial video frames remain protected.
        intervals.append((math.floor(left * fps), math.ceil(min(seconds, right) * fps)))
    return waveform, rate, intervals


def quiet_frame_region(waveform, rate, fps, start, end):
    start_sample = start * rate // fps
    end_sample = (end * rate + fps - 1) // fps
    if not 0 <= start_sample < end_sample <= waveform.shape[-1]:
        return False
    return float(waveform[..., start_sample:end_sample].abs().amax()) <= .02
