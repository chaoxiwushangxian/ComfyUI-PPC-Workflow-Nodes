"""Align proven silent hard cuts without adding an H3 sample or changing source order."""
from fractions import Fraction
import json
import re
import subprocess

import torch
import torch.nn.functional as F

from .decoded_speech_clock import decoded_speech_clock, quiet_frame_region
from .spoken_cut_timing import SPEECH_MARGIN, plan_spoken_cut_timing
from .visual_opening_guard import AUTHORED_SCREEN, silent_shot_body


FPS = 24
MIN_TEMPO = Fraction(17, 20)
MAX_TEMPO = Fraction(23, 20)
MAX_ANCHORED_PREFIX_TEMPO = Fraction(7, 6)
MAX_FINAL_QUIET_HOLD = 2
MAX_FINAL_QUIET_MOTION = 0.015
SYNC_TAG = re.compile(r"<(?:d\b|audio\s|video\s)|<\|(?:singing|lyrics)|sing\s+the\s+lyrics|口播|歌词", re.I)
PROTECTED_SPOKEN_SOURCES = (
    "source_blocks", "speaker_units", "original_slots", "guide_enabled",
    "continuation", "carry_image", "first_frame_enabled", "last_frame_enabled",
    "authored_insert_windows",
)


def requested_boundaries(segment, count):
    if (segment.get("submitted_authored_cut_group") is not True
            or segment.get("keep_count") != count or not 4 * FPS <= count <= 20 * FPS
            or any(segment.get(key) for key in (
                "source_blocks", "speaker_units", "text", "guide_enabled", "continuation",
                "carry_image", "first_frame_enabled", "last_frame_enabled", "authored_insert_windows",
            ))):
        return []
    prompt = segment.get("prompt", "")
    if not isinstance(prompt, str) or AUTHORED_SCREEN.search(prompt):
        return []
    # This inventory sentence uses a placeholder to declare an empty audio slot.
    if SYNC_TAG.search(prompt.replace("no <Audio N> exists in the uploaded materials.", "")):
        return []
    cuts = segment.get("local_cut_frames")
    windows = segment.get("authored_shot_windows")
    if (not isinstance(cuts, list) or not isinstance(windows, list) or len(cuts) < 2
            or len(cuts) != len(windows) or cuts[0] != 0
            or any(type(cut) is not int for cut in cuts)):
        return []
    edges = cuts + [count]
    if any(right - left < 8 for left, right in zip(edges, edges[1:])):
        return []
    if not all(window.get("start") == left and window.get("end") == right
               and silent_shot_body(window.get("metadata")).strip()
               for window, left, right in zip(windows, edges, edges[1:])):
        return []
    return edges


def verified_intervals(observed, target, max_tempo=MAX_TEMPO):
    expected = target[1:-1]
    if (len(observed) != len(expected) or any(type(cut) is not int for cut in observed)
            or any(abs(cut - planned) > FPS // 4 for cut, planned in zip(observed, expected))):
        return []
    frames = [0, *observed, target[-1]]
    result = list(zip(frames, frames[1:], target, target[1:]))
    if any(not (start < end and MIN_TEMPO <= Fraction(end - start, after - before) <= max_tempo)
           for start, end, before, after in result):
        return []
    return result


def verified_prefix_intervals(observed, target):
    matched = 0
    for actual, planned in zip(observed, target[1:-1]):
        if abs(actual - planned) > FPS // 4:
            break
        matched += 1
    if matched < 2 or matched >= len(target) - 2 or observed[:matched] == target[1:matched + 1]:
        return []
    # An extra candidate in the last matched window makes that cut ambiguous.
    next_expected = target[matched + 1]
    next_observed = observed[matched] if matched < len(observed) else next_expected
    if next_observed < next_expected - FPS // 4 or any(
        right - left <= FPS // 2 for left, right in zip(target[:matched + 1], target[1:matched + 2])
    ):
        return []
    margin = max(FPS // 4 + 1, (next_expected - target[matched] + 3) // 4)
    stop = min(next_expected, next_observed) - margin
    if stop <= max(observed[matched - 1], target[matched]) + 1:
        return []
    intervals = verified_intervals(observed[:matched], [*target[:matched + 1], stop])
    if intervals:
        return intervals

    # An exact hard cut lets us end at the same source and output frame.
    # Keep the entire unverified suffix untouched when using the wider bound.
    if observed[matched - 1] == target[matched]:
        return verified_intervals(observed[:matched - 1], target[:matched + 1], MAX_ANCHORED_PREFIX_TEMPO)
    return []


def detected_cuts(images):
    width = 160
    height = max(2, round(width * images.shape[1] / images.shape[2] / 2) * 2)
    if not 60 <= height <= 600:
        return []
    chunks = []
    for images_batch in images.split(32):
        rgb = F.interpolate(images_batch[..., :3].permute(0, 3, 1, 2).float(),
                            size=(height, width), mode="bicubic", align_corners=False, antialias=True)
        raw = rgb.permute(0, 2, 3, 1).mul_(255).round_().clamp_(0, 255).to(torch.uint8).cpu()
        chunks.append(raw.numpy().tobytes())
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "pipe:0",
         "-vf", "format=yuv420p,select='gt(scene,0.14)',showinfo", "-an", "-f", "null", "-"],
        input=b"".join(chunks), capture_output=True, timeout=25, check=True,
    )
    return [round(float(pts) * FPS) for pts in
            re.findall(rb"pts_time:(\d+(?:\.\d+)?)", result.stderr)]


def tempo(samples, rate, speed):
    channels = samples.shape[0]
    data = samples.transpose(0, 1).contiguous().numpy().tobytes()
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(rate), "-ac", str(channels),
         "-i", "pipe:0", "-af", f"atempo={float(speed):.12f}", "-f", "f32le", "pipe:1"],
        input=data, capture_output=True, timeout=15, check=True,
    )
    return torch.frombuffer(bytearray(result.stdout), dtype=torch.float32).reshape(-1, channels).T


def tempo_between_lines(samples, rate, speed, count):
    """Give atempo enough trailing audio to flush even very short gaps."""
    size = samples.shape[-1]
    tail_size = min(size, rate // 8)
    tail = samples[:, -tail_size:].flip(-1)
    repeats = (rate // 8 + tail_size - 1) // tail_size
    extended = torch.cat((samples, tail.repeat(1, repeats)), dim=-1)
    retimed = tempo(extended, rate, speed)
    if retimed.shape[-1] < count:
        return None
    retimed = retimed[:, :count].clone()
    # Anchor the gap endpoint on its original waveform before joining the
    # next interval. The crossfade lies entirely outside protected speech.
    blend = min(count, size, rate // 200)
    weights = torch.linspace(0, 1, blend, dtype=retimed.dtype)
    retimed[:, -blend:] = torch.lerp(retimed[:, -blend:], samples[:, -blend:], weights)
    return retimed


def align(images, audio, intervals, *, preserve_spoken_intervals=False):
    waveform = audio.get("waveform")
    rate = audio.get("sample_rate")
    if (not isinstance(waveform, torch.Tensor) or waveform.ndim != 3 or waveform.shape[0] != 1
            or waveform.shape[1] not in (1, 2) or type(rate) is not int or not 8000 <= rate <= 96000):
        return None
    def at(frame):
        return round(Fraction(frame * rate, FPS))

    pcm = waveform[0].detach().to(device="cpu", dtype=torch.float32)
    if abs(len(pcm[0]) - at(len(images))) > round(rate / FPS) or not torch.isfinite(pcm).all():
        return None
    chunks = []
    indices = []
    errors = []
    for start, end, before, after in intervals:
        speed = Fraction(end - start, after - before)
        source = pcm[:, at(start):at(end)]
        count = at(after) - at(before)
        if preserve_spoken_intervals and speed != 1:
            retimed = tempo_between_lines(source, rate, speed, count)
            if retimed is None:
                return None
        else:
            retimed = tempo(source, rate, speed) if speed != 1 else source
        residual = count - retimed.shape[-1]
        tolerance = min(round(rate / FPS), round(count * 0.02))
        if speed != 1 and tolerance < abs(residual) <= round(rate / FPS):
            # Correct atempo's block-length error with one pass over the
            # original samples. Keep both the tempo and final residual bounded.
            corrected_speed = speed * Fraction(retimed.shape[-1], count)
            if MIN_TEMPO <= corrected_speed <= MAX_TEMPO:
                retimed = tempo(source, rate, corrected_speed)
                residual = count - retimed.shape[-1]
        # atempo may pad or omit a short block. Bound the residual
        # before a small exact-length resample instead of adding silence.
        if abs(residual) > tolerance or not torch.isfinite(retimed).all():
            return None
        if preserve_spoken_intervals and speed == 1 and residual:
            # Frame-to-sample rounding can disagree by one sample after shifting
            # an interval. Keep all existing speech samples in their own order.
            if abs(residual) != 1:
                return None
            retimed = (torch.cat((retimed, retimed[:, -1:]), dim=-1) if residual > 0
                       else retimed[:, :count])
            residual = 0
        if residual:
            retimed = F.interpolate(retimed.unsqueeze(0), size=count, mode="linear", align_corners=False)[0]
        chunks.append(retimed)
        errors.append(residual)
        length = after - before
        span = end - start - 1
        indices.extend(start + round(Fraction(span * i, length - 1)) for i in range(length))
    stop = intervals[-1][1]
    updated_pcm = torch.cat(chunks, dim=1).unsqueeze(0).to(waveform)
    if stop < len(images):
        indices.extend(range(stop, len(images)))
        updated_pcm = torch.cat((updated_pcm, waveform[:, :, at(stop):]), dim=-1)
    return (
        images.index_select(0, torch.tensor(indices, device=images.device)),
        {**audio, "waveform": updated_pcm},
        errors,
    )


def final_quiet_hold_intervals(images, clock, shots, observed):
    """Make up a small remaining duration with a verified quiet ending."""
    count = len(images)
    if not observed or len(observed) != len(shots) - 1:
        return None, 0
    waveform, rate, speech = clock
    start = max(end for _, end in speech) + SPEECH_MARGIN
    if (start < observed[-1] or count - start < 2 * MAX_FINAL_QUIET_HOLD
            or not quiet_frame_region(waveform, rate, FPS, start, count)):
        return None, 0
    tail = images[start:, ::8, ::8, :3].float()
    motion = (tail[1:] - tail[:-1]).abs().mean(dim=(1, 2, 3))
    if not bool(torch.isfinite(motion).all()) or float(motion.max()) > MAX_FINAL_QUIET_MOTION:
        return None, 0
    for hold in range(1, MAX_FINAL_QUIET_HOLD + 1):
        target = count - hold
        trimmed_shots = [*shots[:-1], {**shots[-1], "end_frame": target}]
        intervals = plan_spoken_cut_timing(trimmed_shots, observed, speech, count, output_frames=target)
        if intervals:
            return intervals, hold
    return None, 0


def extend_quiet_ending(images, audio, hold):
    waveform = audio["waveform"]
    expected_samples = round(Fraction((len(images) + hold) * audio["sample_rate"], FPS))
    remaining = expected_samples - waveform.shape[-1]
    if not 0 < remaining <= min(waveform.shape[-1], -(-hold * audio["sample_rate"] // FPS)):
        return None
    # Reflect only verified quiet audio, starting at the existing end sample.
    tail = waveform[..., -remaining:].flip(-1)
    last_images = images[-1:].expand(hold, *images.shape[1:])
    return torch.cat((images, last_images)), {**audio, "waveform": torch.cat((waveform, tail), dim=-1)}


class PPCAuthoredAVCutAlign:
    CATEGORY = "PPC/Shot isolation"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "alignment_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "audio": ("AUDIO",),
                             "segment_json": ("STRING", {"forceInput": True})},
                "optional": {"enabled": ("BOOLEAN", {"default": False}),
                             "align_verified_prefix": ("BOOLEAN", {"default": False}),
                             "align_spoken": ("BOOLEAN", {"default": False}),
                             "spoken_vad": ("STRING", {"default": "", "forceInput": True})}}

    def apply(self, images, audio, segment_json, enabled=False, align_verified_prefix=False,
              align_spoken=False, spoken_vad=""):
        def skipped(reason, **extra):
            return images, audio, json.dumps({"applied": False, "reason": reason, **extra})

        if not enabled:
            return skipped("disabled")
        try:
            segment = json.loads(segment_json)
            spoken = align_spoken and segment.get("text_only_authored_take") is True
            if spoken:
                if (segment.get("keep_count") != len(images) or segment.get("keep_start") != 0
                        or segment.get("raw_passthrough") is not True
                        or any(segment.get(key) for key in PROTECTED_SPOKEN_SOURCES)):
                    return skipped("incompatible_spoken_cut_group")
                shots = segment["authored_shots"]
                clock = decoded_speech_clock(audio, spoken_vad, len(images), FPS, authored_shots=shots)
                if clock is None:
                    return skipped("speech_clock_unverified")
                target = [shot["start_frame"] for shot in shots] + [len(images)]
            else:
                target = requested_boundaries(segment, len(images))
            if not target:
                return skipped("not_a_protected_silent_cut_group")
            observed = detected_cuts(images)
            if observed == target[1:-1]:
                return skipped("already_aligned", observed=observed)
            final_hold = 0
            if spoken:
                intervals = plan_spoken_cut_timing(shots, observed, clock[2], len(images))
                if not intervals:
                    intervals, final_hold = final_quiet_hold_intervals(images, clock, shots, observed)
            else:
                intervals = verified_intervals(observed, target)
                if not intervals and align_verified_prefix:
                    intervals = verified_prefix_intervals(observed, target)
            if not intervals:
                return skipped("ambiguous_or_excessive_cut_shift", observed=observed, planned=target[1:-1])
            output = (align(images, audio, intervals, preserve_spoken_intervals=True)
                      if spoken else align(images, audio, intervals))
            if output is None:
                return skipped("audio_alignment_unverified", observed=observed, planned=target[1:-1])
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError, RuntimeError, KeyError):
            return skipped("alignment_unavailable")
        updated_images, updated_audio, residuals = output
        report = {
            "applied": True, "observed": observed, "planned": target[1:-1],
            "aligned_until_frame": intervals[-1][1],
            "audio_residual_samples": residuals, "frames": len(updated_images),
        }
        if final_hold:
            extended = extend_quiet_ending(updated_images, updated_audio, final_hold)
            if extended is None:
                return skipped("audio_alignment_unverified", observed=observed, planned=target[1:-1])
            updated_images, updated_audio = extended
            report.update(final_quiet_hold_frames=final_hold, frames=len(updated_images))
        return updated_images, updated_audio, json.dumps(report)


NODE_CLASS_MAPPINGS = {"PPCAuthoredAVCutAlign": PPCAuthoredAVCutAlign}
