import json
import math
from .terminal_speech_policy import explicit_tail
from .verified_tail import LEADING_TRANSCRIPTION, final_cut, spoken_text


def transcript_units(heard, result, stamps):
    normalized = spoken_text(heard)
    if "tokens" in result:
        tokens = result["tokens"]
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            return None
        units = [spoken_text(token) for token in tokens]
    else:
        # Without token identities, accept a one-character clock only when
        # normalizing each source character reproduces the exact transcript.
        units = [unit for character in heard if (unit := spoken_text(character))]
        if any(len(unit) != 1 for unit in units):
            return None

    if len(units) != len(stamps) or not all(units) or "".join(units) != normalized:
        return None
    return units


def leading_span(expected, heard, result, stamps, duration):
    """Map a strictly anchored prefix to a contiguous range of ASR token times."""
    prefix_end = len(spoken_text(heard)) - len(spoken_text(expected))
    if not math.isfinite(duration) or stamps[-1][1] > duration * 1000:
        return None
    units = transcript_units(heard, result, stamps)
    if not units:
        return None
    offset = 0
    for index, unit in enumerate(units):
        offset += len(unit)
        if offset == prefix_end:
            return stamps[0][0], stamps[index][1]
        if offset > prefix_end:
            break
    return None


def trailing_filler_boundary(expected, result):
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        return None
    heard = spoken_text(result["text"])
    if not expected or not heard.startswith(expected) or heard[len(expected):] not in {"嗯", "呃", "啊", "哼"}:
        return None
    stamps = result.get("timestamp")
    if not isinstance(stamps, list) or len(stamps) < 2:
        return None
    previous = 0
    for pair in stamps:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in pair)
                or pair[0] < previous or pair[1] <= pair[0]):
            return None
        previous = pair[1]
    units = transcript_units(result["text"], result, stamps)
    if not units or "".join(units[:-1]) != expected:
        return None
    return stamps[-2][1] / 1000, stamps[-1][0] / 1000, units[-1]


def cut_before_verified_filler(expected, primary, secondary, audio, images, fps):
    try:
        second = json.loads(secondary)
    except (TypeError, ValueError):
        return None
    left = trailing_filler_boundary(expected, primary)
    right = trailing_filler_boundary(expected, second)
    if left is None or right is None or left[2] != right[2] or fps != 24:
        return None
    rate = audio["sample_rate"]
    wave = audio["waveform"]
    if rate <= 0 or len(wave.shape) != 3 or abs(wave.shape[-1] / rate - images.shape[0] / fps) > 1 / fps:
        return None
    end = max(left[0], right[0])
    extra = min(left[1], right[1])
    cut = math.ceil(end * fps - 1e-8)
    if not 120 <= cut < images.shape[0] or (cut + 2) / fps >= extra:
        return None
    start_sample = math.floor((cut - 2) * rate / fps)
    end_sample = math.ceil((cut + 2) * rate / fps)
    if end_sample > wave.shape[-1]:
        return None
    quiet = wave[..., start_sample:end_sample].float()
    if not float(quiet.abs().amax()) <= 0.02 or not float(quiet.square().mean().sqrt()) <= 0.004:
        return None
    return cut


class PPCVerifiedFinalCut:
    CATEGORY = "PPC/Drama"
    FUNCTION = "evaluate"
    RETURN_TYPES = ("BOOLEAN", "INT", "STRING")
    RETURN_NAMES = ("delivery_ready", "cut_frame", "reason")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "expected_spoken_text": ("STRING", {"forceInput": True}),
            "asr_json": ("STRING", {"forceInput": True}),
            "audio": ("AUDIO",), "images": ("IMAGE",),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0}),
            "tail_seconds": ("FLOAT", {"default": 0.5, "min": 0.0}),
            "fixed_frames": ("INT", {"default": 0, "min": 0}),
        }, "optional": {
            "detailed_reason": ("BOOLEAN", {"default": False, "tooltip": "Display-only transcript rejection detail. Leave off if callers compare legacy reason text."}),
            "immediate_cut_secondary_asr": ("STRING", {"forceInput": True}),
            "immediate_cut_source_script": ("STRING", {"forceInput": True}),
        }}

    def evaluate(self, expected_spoken_text, asr_json, audio, images, fps, tail_seconds, fixed_frames,
                 detailed_reason=False, immediate_cut_secondary_asr="", immediate_cut_source_script=""):
        # Compare all utterances in the shot so an extra final remark cannot pass.
        try:
            result = json.loads(asr_json)
        except (TypeError, ValueError):
            return False, 0, "invalid recognition JSON"
        if not isinstance(result, dict):
            return False, 0, "invalid recognition record"
        if tail_seconds == 0 and fixed_frames == 0 and immediate_cut_secondary_asr and immediate_cut_source_script:
            final_line = next((line.strip() for line in reversed(expected_spoken_text.splitlines())
                               if line.strip()), "")
            if final_line and explicit_tail(immediate_cut_source_script, final_line) == ("authored", 0):
                cut = cut_before_verified_filler(spoken_text(expected_spoken_text), result,
                                                 immediate_cut_secondary_asr, audio, images, fps)
                if cut is not None:
                    return True, cut, "script verified by both transcripts; quiet cut before isolated trailing filler"
        recognized = result.get("text")
        stamps = result.get("timestamp")
        if not isinstance(recognized, str) or not isinstance(stamps, list) or not stamps:
            return False, 0, "recognition or timing unavailable"
        previous = 0
        for pair in stamps:
            if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in pair)):
                return False, 0, "invalid timestamp data"
            start, end = pair
            if start < previous or end <= start:
                return False, 0, "invalid timestamp order"
            previous = end
        duration = audio["waveform"].shape[-1] / audio["sample_rate"]
        decision = final_cut(expected_spoken_text, recognized, previous / 1000,
                             duration, images.shape[0], fps, tail_seconds, fixed_frames or None,
                             detailed_reason=detailed_reason)
        reason = decision.reason
        if detailed_reason and reason == LEADING_TRANSCRIPTION:
            span = leading_span(expected_spoken_text, recognized, result, stamps, duration)
            if span is not None:
                reason += f" (leading span {span[0]:.15g}–{span[1]:.15g} ms)"
        return decision.deliver, decision.cut_frame or 0, reason
