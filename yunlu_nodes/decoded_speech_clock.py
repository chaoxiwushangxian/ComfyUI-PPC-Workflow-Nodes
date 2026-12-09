"""Validate speech intervals against the paired H3 decoder outputs."""
import json
import math
import re

import torch


INTERVAL = re.compile(r"\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*")


def spoken_characters(text):
    return "".join(char for char in text.casefold() if char.isalnum())


def transcript_speech_intervals(raw, authored_shots):
    """Read an AVASRTimestamp result for the authored lines without dropping any reported speech."""
    if not authored_shots or len(raw) > 256_000:
        return None
    try:
        report = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(report, dict):
        return None
    text, stamps = report.get("text"), report.get("timestamp")
    if not isinstance(text, str) or not isinstance(stamps, list):
        return None
    tokens = text.split()
    if not 0 < len(tokens) == len(stamps):
        return None
    spoken = spoken_characters(text)
    lines = []
    for shot in authored_shots:
        for turn in shot.get("dialogue", ()):
            if not isinstance(turn, dict) or not isinstance(turn.get("text"), str):
                return None
            line = spoken_characters(turn["text"])
            if not line:
                return None
            lines.append(line)
    if not lines or len(spoken) != sum(map(len, lines)):
        return None
    offset = 0
    for line in lines:
        heard = spoken[offset:offset + len(line)]
        # Permit isolated homophones without accepting omitted lines or additional words.
        matches = sum(a == b for a, b in zip(line, heard))
        if 4 * matches < 3 * len(line):
            return None
        offset += len(line)

    intervals = []
    previous_end = 0
    for stamp in stamps:
        if (not isinstance(stamp, list) or len(stamp) != 2
                or any(type(time) is not int for time in stamp)):
            return None
        start, end = stamp
        if not previous_end <= start < end:
            return None
        if intervals and start - previous_end <= 160:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
        previous_end = end
    return [(a / 1000, b / 1000) for a, b in intervals]


def vad_speech_intervals(vad):
    spans = []
    for part in vad.split(","):
        match = INTERVAL.fullmatch(part)
        if match is None:
            return None
        spans.append(tuple(map(float, match.groups())))
    return spans


def decoded_speech_clock(audio, vad, frame_count, fps, *, authored_shots=None):
    if fps != 24 or not isinstance(audio, dict) or not isinstance(vad, str):
        return None
    waveform, rate = audio.get("waveform"), audio.get("sample_rate")
    if (rate != 32000 or not isinstance(waveform, torch.Tensor)
            or waveform.ndim != 3 or waveform.shape[0] != 1 or not waveform.shape[1]):
        return None
    seconds = waveform.shape[-1] / rate
    if abs(seconds - frame_count / fps) > 1 / fps + 1e-8:
        return None
    spans = (transcript_speech_intervals(vad, authored_shots) if vad.lstrip().startswith("{")
             else vad_speech_intervals(vad))
    if not spans:
        return None
    intervals = []
    for left, right in spans:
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
