import json
import math
from .verified_tail import LEADING_TRANSCRIPTION, final_cut, spoken_text


def leading_span(expected, heard, result, stamps, duration):
    """Map a strictly anchored prefix to a contiguous range of ASR token times."""
    normalized = spoken_text(heard)
    prefix_end = len(normalized) - len(spoken_text(expected))
    if not math.isfinite(duration) or stamps[-1][1] > duration * 1000:
        return None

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
    offset = 0
    for index, unit in enumerate(units):
        offset += len(unit)
        if offset == prefix_end:
            return stamps[0][0], stamps[index][1]
        if offset > prefix_end:
            break
    return None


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
        }}

    def evaluate(self, expected_spoken_text, asr_json, audio, images, fps, tail_seconds, fixed_frames,
                 detailed_reason=False):
        # Compare all utterances in the shot so an extra final remark cannot pass.
        try:
            result = json.loads(asr_json)
        except (TypeError, ValueError):
            return False, 0, "invalid recognition JSON"
        if not isinstance(result, dict):
            return False, 0, "invalid recognition record"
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
