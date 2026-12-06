import json
import math
from .terminal_speech_policy import explicit_tail
from .verified_tail import LEADING_TRANSCRIPTION, final_cut, spoken_text


def timestamp_units(heard, result, stamps):
    if "tokens" in result:
        tokens = result["tokens"]
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            return None
        units = [spoken_text(token) for token in tokens]
    else:
        # Without token identities, require a one-character clock for the exact transcript.
        units = [unit for character in heard if (unit := spoken_text(character))]
        if any(len(unit) != 1 for unit in units):
            return None
    if len(units) != len(stamps) or not all(units) or "".join(units) != spoken_text(heard):
        return None
    return units


def timestamp_error(stamps):
    previous = 0
    for pair in stamps:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in pair)):
            return "invalid timestamp data"
        start, end = pair
        if start < previous or end <= start:
            return "invalid timestamp order"
        previous = end
    return None


def leading_span(expected, heard, result, stamps, duration):
    """Map a strictly anchored prefix to a contiguous range of ASR token times."""
    prefix_end = len(spoken_text(heard)) - len(spoken_text(expected))
    if not math.isfinite(duration) or stamps[-1][1] > duration * 1000:
        return None
    units = timestamp_units(heard, result, stamps)
    if units is None:
        return None
    offset = 0
    for index, unit in enumerate(units):
        offset += len(unit)
        if offset == prefix_end:
            return stamps[0][0], stamps[index][1]
        if offset > prefix_end:
            break
    return None


def isolated_filler_cut(script, heard, result, stamps, audio, duration, native_frames, fps, tail_seconds):
    """Only cut a distinct, unscripted final filler after a quiet boundary."""
    expected = spoken_text(script)
    if (not expected or spoken_text(heard) != expected + "嗯"
            or len(stamps) < 2 or not math.isfinite(tail_seconds) or tail_seconds < 0.5):
        return None
    units = timestamp_units(heard, result, stamps)
    if units is None or units[-1] != "嗯" or stamps[-1][1] > duration * 1000:
        return None
    decision = final_cut(script, script, stamps[-2][1] / 1000, duration,
                         native_frames, fps, tail_seconds)
    if not decision.deliver:
        return None
    cut = decision.cut_frame / fps
    margin = 0.08
    if cut + margin > stamps[-1][0] / 1000:
        return None
    waveform = audio["waveform"]
    rate = audio["sample_rate"]
    if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2):
        return None
    boundary = waveform[..., round((cut - margin) * rate):round((cut + margin) * rate)]
    # Reject audible activity on either channel at the edit, including room effects.
    if not boundary.numel() or not (boundary.float().square().mean(dim=-1).max().item() <= 10 ** (-42 / 10)):
        return None
    return decision.cut_frame


def immediate_filler_cut(script, result, corroborating_json, audio, duration, native_frames, fps):
    """Use two recognizers and an acoustic gap for an explicitly immediate ending."""
    try:
        corroborating = json.loads(corroborating_json)
    except (TypeError, ValueError):
        return None
    if not isinstance(corroborating, dict) or not math.isfinite(fps) or fps <= 0:
        return None
    expected = spoken_text(script)
    clocks = []
    for record in (result, corroborating):
        text, stamps = record.get("text"), record.get("timestamp")
        if (not expected or not isinstance(text, str) or spoken_text(text) != expected + "嗯"
                or not isinstance(stamps, list) or len(stamps) < 2 or timestamp_error(stamps)):
            return None
        units = timestamp_units(text, record, stamps)
        if units is None or units[-1] != "嗯" or stamps[-1][1] > duration * 1000 + 80:
            return None
        clocks.append((stamps[-2], stamps[-1][0]))
    first_filler, second_filler = sorted(filler / 1000 for _, filler in clocks)
    if second_filler - first_filler > 0.04 or second_filler >= duration:
        return None
    frame = math.floor((first_filler - 0.075) * fps + 1e-8)
    cut = frame / fps
    earliest_end = min(word[1] for word, _ in clocks) / 1000
    latest_start = max(word[0] for word, _ in clocks) / 1000
    if not (0 < frame < native_frames and 0.075 <= cut - earliest_end <= 0.4
            and latest_start < earliest_end and cut + 0.075 <= first_filler + 1e-8):
        return None
    waveform, rate = audio["waveform"], audio["sample_rate"]
    if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2):
        return None
    boundary = waveform[..., round((cut - 0.075) * rate):round(first_filler * rate)]
    # Reject even a brief acoustic event in the interval, including either stereo channel.
    if not boundary.numel() or not (boundary.float().abs().max().item() <= 10 ** (-40 / 20)):
        return None
    return frame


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
            "allow_isolated_filler_cut": ("BOOLEAN", {"default": False,
                "tooltip": "Allow an automatic cut before an isolated unscripted final 嗯, only in a quiet gap after all words."}),
            "authored_source": ("STRING", {"forceInput": True, "default": ""}),
            "corroborating_asr_json": ("STRING", {"forceInput": True, "default": ""}),
        }}

    def evaluate(self, expected_spoken_text, asr_json, audio, images, fps, tail_seconds, fixed_frames,
                 detailed_reason=False, allow_isolated_filler_cut=False, authored_source="",
                 corroborating_asr_json=""):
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
        if error := timestamp_error(stamps):
            return False, 0, error
        duration = audio["waveform"].shape[-1] / audio["sample_rate"]
        decision = final_cut(expected_spoken_text, recognized, stamps[-1][1] / 1000,
                             duration, images.shape[0], fps, tail_seconds, fixed_frames or None,
                             detailed_reason=detailed_reason)
        if not decision.deliver and allow_isolated_filler_cut and not fixed_frames:
            isolated_cut = isolated_filler_cut(expected_spoken_text, recognized, result, stamps, audio,
                                               duration, images.shape[0], fps, tail_seconds)
            if isolated_cut is not None:
                return True, isolated_cut, "verified isolated closing filler excluded"
            if tail_seconds == 0 and authored_source and corroborating_asr_json:
                policy, seconds = explicit_tail(authored_source, expected_spoken_text)
                if policy == "authored" and seconds == 0:
                    cut = immediate_filler_cut(expected_spoken_text, result, corroborating_asr_json,
                                               audio, duration, images.shape[0], fps)
                    if cut is not None:
                        return True, cut, "verified immediate close before isolated filler"
        reason = decision.reason
        if detailed_reason and reason == LEADING_TRANSCRIPTION:
            span = leading_span(expected_spoken_text, recognized, result, stamps, duration)
            if span is not None:
                reason += f" (leading span {span[0]:.15g}–{span[1]:.15g} ms)"
        return decision.deliver, decision.cut_frame or 0, reason
