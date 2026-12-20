"""Stop the terminal multi-reference script chain at a failed runner."""
from .guard import public_input_hint

STAGES = (
    "760011", "1801", "500000", "760017", "400442", "500007", "500009", "500012",
    "7801501", "7801502", "500050", "720010", "720003", "500024", "500021", "414013", "7801602", "982064522", "400275", "400457", "400501", "400478", "400289",
    "500030", "500031",
)

SAFE_REASONS = frozenset({
    "ambiguous_voice_ownership", "dialogue_tag_boundaries", "empty_dialogue",
    "shot_order_invalid", "prompt_invalid", "invalid_inventory", "invalid_voice_mode",
    "storyboard_clock_order", "caption_mode_invalid", "bad_json", "selected_outside4_30",
    "invalid_h3_fields", "empty_explicit_dialogue", "missing_measured_clock",
    "invalid_clock_mode", "prompt_empty_or_over_24000_characters",
    "reference_alias_conflict", "missing_reference", "silent_hold_without_duration",
    "invalid_silent_hold", "invalid_source_schema", "invalid_authored_clock",
    "conflicting_beat_start", "empty_spoken_dialogue", "dialogue_split_changed_words",
    "grouped_delivery_frame_mismatch", "grouped_speech_boundary_unverified", "grouped_speech_near_cut",
    "authored_visual_frame_mismatch",
    "grouped_reference_voice_mismatch",
    "unwritten_final_line_repeat",
    "invalid_measured_clock", "clock_queue_mismatch", "invalid_speech_edges",
    "invalid_measurement_queue", "empty_measurement_queue", "invalid_measurement_reference_windows",
    "invalid_speech_measurement_duration", "unreliable_speech_measurement_edges",
    "invalid_speech_trim_duration", "invalid_speech_measurement_fields",
    "clock_queue_progress_limit", "authored_single_pause_requires_separate_visual_window",
    "unsplittable_spoken_token_over30", "total_over120",
})
SAFE_ERROR_TYPES = frozenset({
    "AssertionError", "AttributeError", "IndexError", "JSONDecodeError", "KeyError",
    "RuntimeError", "TypeError", "ValueError", "ZeroDivisionError",
})


class PPCRequireRunnerSuccess:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "result_text": ("STRING", {"forceInput": True}),
            "has_error": ("BOOLEAN", {"forceInput": True}),
            "source_node": (list(STAGES),),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result_text",)
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"

    def run(self, result_text, has_error, source_node):
        if source_node not in STAGES:
            raise ValueError("PPC_FIRST_ERROR: invalid_source_node")
        if has_error is False:
            return (result_text,)

        error_type, _, detail = result_text.partition(": ") if isinstance(result_text, str) else ("", "", "")
        kind = error_type if error_type in SAFE_ERROR_TYPES else "RunnerError"
        code = detail.partition(": ")[0]
        reason = f" {code}" if code in SAFE_REASONS else ""
        hint = public_input_hint(detail) if reason else ""
        message = f"PPC_FIRST_ERROR node={source_node} type={kind}{reason}"
        if source_node in ("500030", "500031") and code == "total_over120":
            hint = "按分镜和语音排程后总时长超过120秒，请减少镜头或拆分为多条视频。"
        if hint:
            message += f"\n{hint}"
        raise ValueError(message)
