"""Repair detected speech in an explicitly eligible ambience stem using matching scenes."""

import json
import re

import torch


def _audio_layout(source, plan, vad, duration):
    """Return (destination start, source start, duration) for overlapping pieces."""
    if plan["mode"] != "without_voice" or not vad.strip():
        return []
    rows = plan["segments"]
    details = source.partition("detailed_description:")[2].partition("overall_soundscape:")[0]
    shots = re.split(r"(?m)^\[Shot (\d+)\]", details)
    if len(shots) != 2 * len(rows) + 1:
        return []
    scenes = []
    for index, row in enumerate(rows):
        number, body = int(shots[2*index+1]), shots[2*index+2]
        slots = set(re.findall(r"<Picture (\d+)>", body))
        if (number != index+1 or row.get("shot") != index or not row.get("visual_only")
                or not slots.issubset(set("123456789")) or len(slots) != 1 or row.get("text") or row.get("local_cut_frames")):
            return []
        owner = index
        repeat = re.search(r"room tone continues from Shot (\d+)\b", body, re.I)
        if repeat:
            parent = int(repeat[1])-1
            if not 0 <= parent < index or scenes[parent][1] != slots:
                return []
            owner = scenes[parent][0]
        start = row["output_start"]/24
        end = min(duration, (row["output_start"]+row["keep_count"])/24)
        if start >= end or (index and abs(scenes[-1][3]-start) > 0.001):
            return []
        scenes.append((owner, slots, start, end))
    if abs(scenes[-1][3]-duration) > .001 or scenes[0][2] != 0:
        return []
    windows = []
    for token in vad.split(","):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\s*", token)
        if not m:
            return []
        a, b = map(float, m.groups())
        if not 0 <= a < b <= duration+.01:
            return []
        a,b = max(0,a-.04),min(duration,b+.04)
        if windows and a < windows[-1][0]:
            return []
        if windows and a <= windows[-1][1]:
            windows[-1]=(windows[-1][0],max(b,windows[-1][1]))
        else:
            windows.append((a,b))
    edges = sorted({v for s in scenes for v in s[2:]} | {v for w in windows for v in w})
    pieces = []
    for a,b in zip(edges,edges[1:]):
        t=(a+b)/2
        owner=next(s[0] for s in scenes if s[2]<=t<s[3])
        affected=any(l<=t<r for l,r in windows)
        pieces.append((a,b,owner,affected))
    parts=[]
    for i,(a,b,owner,affected) in enumerate(pieces):
        left=a-(.01 if i else 0)
        length=b+(.01 if i+1<len(pieces) else 0)-left
        if length < .04:
            return []
        destination = left
        if affected:
            donors=[(l+.02,r-.02) for l,r,group,bad in pieces
                    if not bad and group==owner and r-l>=length+.04]
            if not donors:
                return []
            l,r=max(donors,key=lambda span:span[1]-span[0])
            left=r-length
        parts.append((destination,left,length))
    return parts


def select_audio_parts(source, plan, vad, duration):
    return [(start, length) for _, start, length in _audio_layout(source, plan, vad, duration)]


class PPCSceneAmbienceRepair:
    CATEGORY = "PPC/audio"
    FUNCTION = "repair"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "enabled": ("BOOLEAN", {"default": False}),
            "source": ("STRING", {"forceInput": True}),
            "plan": ("STRING", {"forceInput": True}),
            "time_segments": ("STRING", {"forceInput": True}),
        }}

    def repair(self, audio, enabled, source, plan, time_segments):
        if not enabled or not time_segments.strip():
            return audio, False
        wave, rate = audio["waveform"], audio["sample_rate"]
        if wave.ndim != 3 or wave.shape[0] != 1 or not wave.is_floating_point() or rate <= 0:
            return audio, False
        if not torch.isfinite(wave).all():
            return audio, False
        try:
            parts = _audio_layout(source, json.loads(plan), time_segments, wave.shape[-1] / rate)
        except (TypeError, ValueError, KeyError, IndexError, StopIteration, OverflowError):
            return audio, False
        if not parts:
            return audio, False
        fade = round(rate * .02)
        if fade < 2:
            return audio, False
        ramp = torch.linspace(0, 1, fade, dtype=wave.dtype, device=wave.device)
        result = torch.empty_like(wave)
        used = 0
        for index, (destination, start, _) in enumerate(parts):
            offset = round(start * rate)
            begin = round(destination * rate)
            end = (round(parts[index + 1][0] * rate) + fade
                   if index + 1 < len(parts) else wave.shape[-1])
            size = end - begin
            if (offset < 0 or size < fade or offset + size > wave.shape[-1]
                    or begin < 0 or begin + size > wave.shape[-1]):
                return audio, False
            clip = wave[..., offset:offset + size]
            if index:
                result[..., begin:used].lerp_(clip[..., :fade], ramp)
                result[..., used:begin + size] = clip[..., fade:]
            else:
                result[..., :size] = clip
            used = begin + size
        return {**audio, "waveform": result}, True
