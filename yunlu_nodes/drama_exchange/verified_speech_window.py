"""Propose a quiet A/V boundary, then verify the actual cropped audio independently."""
import json
import math
import re

from .final_cut_node import transcript_units
from .terminal_speech_policy import explicit_tail
from .verified_tail import spoken_text


FPS = 24
MINIMUM_FRAMES = 5 * FPS
DIALOGUE = re.compile(r"<d>\s*(?:\[[^\]]+\]\s*)?(.*?)</d>", re.I | re.S)
FILLERS = {"哎", "嗳", "嗯", "呃", "啊", "哼"}


def dialogue_contract(script):
    lines = DIALOGUE.findall(script)
    if not lines or explicit_tail(script, lines[-1]) != ("authored", 0):
        return ""
    return spoken_text("".join(lines))


def transcript_record(encoded, duration):
    try:
        row = json.loads(encoded)
    except (TypeError, ValueError):
        return None
    if not isinstance(row, dict) or not isinstance(row.get("text"), str):
        return None
    stamps = row.get("timestamp")
    if not isinstance(stamps, list) or not stamps:
        return None
    previous = -120
    for pair in stamps:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in pair)
                or pair[0] < previous or pair[1] <= pair[0]):
            return None
        previous = pair[1]
    if previous > (duration + 0.12) * 1000:
        return None
    units = transcript_units(row["text"], row, stamps)
    if not units:
        return None
    return units, stamps


def isolated_edges(record, expected):
    units, stamps = record
    variants = [(first, last) for first in (0, 1) for last in (0, 1)
                if (not first or units[0] in FILLERS) and (not last or units[-1] in FILLERS)
                and "".join(units[first:len(units) - last]) == expected]
    if len(variants) != 1:
        return None
    first, last = variants[0]
    head = units[0] if first else None
    tail = units[-1] if last else None
    return head, tail, stamps[first][0] / 1000, stamps[len(units) - last - 1][1] / 1000


def quiet_at(waveform, rate, frame):
    inside = waveform[..., (frame - 1) * rate // FPS:math.ceil((frame + 1) * rate / FPS)].float()
    return (inside.numel() > 0 and float(inside.abs().amax()) <= 0.032
            and float(inside.square().mean().sqrt()) <= 0.008)


def propose(script, primary_asr, secondary_asr, audio, video_frames, planned_start_frames, automatic):
    if not automatic or not 0 <= planned_start_frames < video_frames:
        return None
    expected = dialogue_contract(script)
    if not expected:
        return None
    waveform, rate = audio["waveform"], audio["sample_rate"]
    if waveform.ndim != 3 or waveform.shape[0] != 1 or rate <= 0:
        return None
    duration = waveform.shape[-1] / rate
    if abs(duration - video_frames / FPS) > 1 / FPS:
        return None
    original = [transcript_record(asr, duration) for asr in (primary_asr, secondary_asr)]
    if any(record is None for record in original):
        return None
    edges = [isolated_edges(record, expected) for record in original]
    if any(edge is None for edge in edges) or edges[0][:2] != edges[1][:2]:
        return None
    head, tail = edges[0][:2]
    if not (head or tail):
        return None

    start = 0
    if head:
        # The offset is already authorized by the source preroll plan. Model
        # timestamps disagree on the first word; the cropped-PCM check is mandatory.
        start = planned_start_frames
        if start < 2 or not quiet_at(waveform, rate, start):
            return None
    end = video_frames
    if tail:
        # Use the later supported onset as a search bound, then require physical
        # quiet and independent recognition of the actual proposed output.
        first = max(start + MINIMUM_FRAMES, math.ceil(max(edge[3] for edge in edges) * FPS))
        last = min(video_frames - 2, math.floor(max(record[1][-1][0] for record in original) * FPS / 1000) + 2)
        end = next((frame for frame in range(last, first - 1, -1) if quiet_at(waveform, rate, frame)), 0)
    if end - start < MINIMUM_FRAMES:
        return None
    return start, end - start, expected


class PPCSpeechBoundaryProposal:
    CATEGORY = "PPC/Drama"
    FUNCTION = "evaluate"
    RETURN_TYPES = ("BOOLEAN", "INT", "INT", "STRING")
    RETURN_NAMES = ("has_proposal", "start_frame", "frame_count", "expected_spoken_text")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source_script": ("STRING", {"forceInput": True}),
                             "primary_asr": ("STRING", {"forceInput": True}),
                             "secondary_asr": ("STRING", {"forceInput": True}),
                             "audio": ("AUDIO",), "images": ("IMAGE",),
                             "planned_start_frames": ("INT", {"min": 0}), "automatic": ("BOOLEAN",)}}

    def evaluate(self, source_script, primary_asr, secondary_asr, audio, images, planned_start_frames, automatic):
        frame_count = images.shape[0]
        window = propose(source_script, primary_asr, secondary_asr, audio, frame_count, planned_start_frames, automatic)
        return (True, *window) if window else (False, 0, frame_count, "")


class PPCVerifySpeechBoundary:
    CATEGORY = "PPC/Drama"
    FUNCTION = "verify"
    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("deliver_proposed_window",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"has_proposal": ("BOOLEAN",), "expected_spoken_text": ("STRING", {"forceInput": True}),
                             "primary_asr": ("STRING", {"forceInput": True}),
                             "secondary_asr": ("STRING", {"forceInput": True}), "cropped_audio": ("AUDIO",),
                             "cropped_images": ("IMAGE",), "frame_count": ("INT", {"min": 0})}}

    def verify(self, has_proposal, expected_spoken_text, primary_asr, secondary_asr, cropped_audio,
               cropped_images, frame_count):
        if not has_proposal or not expected_spoken_text or frame_count < MINIMUM_FRAMES:
            return (False,)
        rate = cropped_audio["sample_rate"]
        if rate <= 0 or cropped_images.shape[0] != frame_count:
            return (False,)
        duration = cropped_audio["waveform"].shape[-1] / rate
        if abs(duration - frame_count / FPS) > 1 / FPS:
            return (False,)
        records = [transcript_record(asr, duration) for asr in (primary_asr, secondary_asr)]
        return (all(record and "".join(record[0]) == expected_spoken_text for record in records),)
