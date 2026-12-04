"""Apply the terminal multi-reference delivery minimum before video sampling."""

import json
import math


FPS = 24
MINIMUM_FRAMES = 5 * FPS
MODEL_FRAME_STEP = 17
NATIVE_FRAME_SHORTFALL = 8


class PPCTerminalCustomMinimumDuration:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seconds": ("FLOAT", {"forceInput": True}),
            "duration_mode": ("STRING", {"forceInput": True}),
        }}

    RETURN_TYPES = ("FLOAT",)
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"

    def run(self, seconds, duration_mode):
        if duration_mode == "自定义时长" and math.isfinite(seconds) and 0 < seconds < 5:
            return (5.0,)
        return (seconds,)


class PPCTerminalMinimumDelivery:
    """Extend the existing last shot with a generated, dialogue-free ending."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plan_text": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"

    def run(self, plan_text):
        plan = json.loads(plan_text)
        segments = plan["segments"]
        if plan["schema"] != "rh-native-plan-v1" or not segments:
            raise ValueError("无法读取成片时长计划。请保留任务号以便核查。")
        frames = sum(segment["keep_count"] for segment in segments)
        if frames >= MINIMUM_FRAMES:
            return (plan_text,)

        last = segments[-1]
        extra = MINIMUM_FRAMES - frames
        authored_windows = last.get("authored_shot_windows")
        if authored_windows and authored_windows[-1]["end"] != last["keep_count"]:
            raise ValueError("末镜补足时长与原镜头时窗不一致。请保留任务号以便核查。")
        tail_start = (last["keep_start"] + last["keep_count"]) / FPS
        last["keep_count"] += extra
        needed = last["keep_start"] + last["keep_count"] + NATIVE_FRAME_SHORTFALL
        model_frames = max(last["model_frames"], needed)
        last["model_frames"] = model_frames + (5 - model_frames) % MODEL_FRAME_STEP
        if "delivered_frames" in last:
            if last.get("preserve_native_spoken_output"):
                last["delivered_frames"] = last["model_frames"]
            else:
                last["delivered_frames"] = last["keep_count"]
            last["measured_seconds"] = last["keep_count"] / FPS
        if authored_windows:
            authored_windows[-1]["end"] = last["keep_count"]
        insert_windows = last.get("authored_insert_windows")
        if insert_windows and insert_windows[-1]["end"] == last["keep_count"] - extra:
            # A short clip ending on an authorized still holds that same still
            # through the dialogue-free delivery tail.
            insert_windows[-1]["end"] = last["keep_count"]
        if (last.get("exact_group_delivery_clock")
                and (last.get("speaker_units") or last.get("text", "").strip())):
            last["protect_group_audio_crop"] = True
        tail_end = last["model_frames"] / FPS
        instruction = (
            f"From {tail_start:.3f}s through {tail_end:.3f}s of this clip, "
            "continue the same shot naturally. Visible characters keep their mouths "
            "closed. Add no speech. Preserve the existing ambient sound and music."
        )
        prompt = last["prompt"]
        detail, separator, sound = prompt.partition("\noverall_soundscape:")
        last["prompt"] = detail + "\n" + instruction + separator + sound
        plan["output_frames"] = MINIMUM_FRAMES
        plan["actual_seconds"] = MINIMUM_FRAMES / FPS
        return (json.dumps(plan, ensure_ascii=False),)


class PPCTerminalDeliveryFloorCheck:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"frames": ("INT", {"forceInput": True})}}

    RETURN_TYPES = ("INT",)
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"

    def run(self, frames):
        if frames < MINIMUM_FRAMES:
            raise ValueError("成片未达到 5 秒，已停止交付。请保留任务号以便核查。")
        return (frames,)
