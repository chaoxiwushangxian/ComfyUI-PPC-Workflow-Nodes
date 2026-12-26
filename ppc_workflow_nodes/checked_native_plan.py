"""Run the fixed native timing chain, stopping before a failed result is parsed."""

from . import auto_duration_plan as original
from .duration_adjust import run_custom_duration

# Only static public reasons can leave this node. Never echo a script, JSON
# fragment, file name or a downstream exception message.
_HINTS = {
    (
        "720008",
        "content_requires_over60_seconds",
    ): "口播与动作预计超过 60 秒，当前无参考音频分支无法完整排入。请核对时长限制或分段生成。",
    (
        "720008",
        "frame_grid_requires_over60_seconds",
    ): "按完整镜头排帧后超过 60 秒，请核对镜头时长或分段生成。",
    (
        "760012",
        "custom_seconds_outside4_60",
    ): "当前分支的自定义时长须在 4 至 60 秒之间。",
    (
        "770008",
        "action_and_speech_window_over30",
    ): "单镜的动作和台词超过 30 秒，请拆分该镜头。",
    ("500020", "invalid_authored_clock"): "请核对分镜起止时间和镜头顺序。",
    (
        "500020",
        "too_many_shots_for_duration",
    ): "当前时长不能容纳所有分镜，请调整分镜或时长。",
    ("500020", "dialogue_changed"): "分段后台词与原文不一致，已停止生成。",
}


def _stop(stage, result=""):
    reason = result.removeprefix("AssertionError: ") if type(result) is str else ""
    hint = _HINTS.get((stage, reason))
    if hint:
        raise ValueError(f"PPC_FIRST_ERROR node={stage} {reason}\n{hint}")
    raise ValueError(
        f"PPC_FIRST_ERROR node={stage}\n时长规划未完成，请核对分镜、台词与时长设置。"
    )


class PPCCheckedNativePlan:
    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("result_text", "result_json", "has_error")
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"
    DESCRIPTION = "Check native planning results before parsing."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_text": ("STRING", {"forceInput": True}),
                "input_json": ("STRING", {"forceInput": True}),
                "source_error": ("BOOLEAN", {"forceInput": True}),
                "timing_error": ("BOOLEAN", {"forceInput": True}),
                "estimate_error": ("BOOLEAN", {"forceInput": True}),
            },
        }

    def run(
        self,
        input_text,
        input_json,
        source_error,
        timing_error,
        estimate_error,
    ):
        for stage, flag in (
            ("720010", source_error),
            ("720003", timing_error),
            ("720007", estimate_error),
        ):
            if flag is not False:
                _stop(stage)
        steps = (
            ("760012", run_custom_duration),
            ("720011", original.run_long_estimate_split),
            ("770008", original.run_native_windows),
            ("720008", original.run_frame_grid),
            ("500020", original.run_without_voice_plan),
        )
        for stage, fn in steps:
            try:
                value = fn(input_text, input_json)
            except (
                ValueError,
                TypeError,
                AttributeError,
                AssertionError,
                LookupError,
                ArithmeticError,
                RuntimeError,
            ):
                value = None
            if (
                type(value) is not tuple
                or len(value) != 3
                or type(value[0]) is not str
                or type(value[1]) is not str
                or type(value[2]) is not bool
                or (not value[2] and (not value[0].strip() or value[0] != value[1]))
            ):
                _stop(stage)
            if value[2]:
                _stop(stage, value[0])
            input_json = value[0]
        return value
