import json
import math
from .verified_tail import final_cut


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
        return decision.deliver, decision.cut_frame or 0, decision.reason
