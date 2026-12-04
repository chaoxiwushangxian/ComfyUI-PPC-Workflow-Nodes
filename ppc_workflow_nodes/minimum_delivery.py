"""Apply the terminal multi-reference delivery minimum before video sampling."""

import json
import math
import re


FPS = 24
MINIMUM_FRAMES = 5 * FPS
MODEL_FRAME_STEP = 17
NATIVE_FRAME_SHORTFALL = 8
COMPACT_SILENT_SHORTFALL = 4
EXPLICIT_TOTAL = re.compile(
    r"^(?:总时长|成片时长|total (?:film |video )?duration)[ \t]*[:：][ \t]*"
    r"(\d+(?:\.\d+)?)[ \t]*(?:秒|seconds?|s)[ \t]*[.。]?[ \t]*$", re.I | re.M)
FIRST_FOUR_SECONDS = re.compile(r"\b(?:during|in|for) the first (?:4|four) seconds\b", re.I)
SILENT_END = re.compile(r"\b(?:remains silent|stays silent|keeps (?:her|his|their) mouth closed)\b", re.I)
AFTER_ACTION = re.compile(r"\b(?:after the action|afterwards?|then holds?)\b", re.I)
NO_SPEECH = re.compile(
    r"^[ \t]*(?:no speech(?: throughout)?|全程(?:无对白|不说话))[.。!]?[ \t]*$", re.I | re.M)
SPOKEN_INSTRUCTION = re.compile(
    r"\b(?:speaks?|says?|whispers?|sings?|narrates?|spoken|speech|dialogue|narration|voice[- ]?over)\b|开口说|说话|对白|台词|旁白|哼唱|唱歌", re.I)


def padding_start_frame(plan, last):
    """Use an explicit content clock for raw single shots padded before delivery."""
    if (len(plan["segments"]) != 1 or last.get("raw_passthrough") is not True
            or last.get("submitted_authored_cut_group") or last["keep_start"] != 0
            or any(last.get(key) for key in ("source_blocks", "speaker_units", "text"))):
        return None
    prompt = last["prompt"]
    if re.search(r"<(?:d\b|video\s)", prompt, re.I):
        return None
    declared = {float(value) for value in EXPLICIT_TOTAL.findall(prompt)}
    if (not declared and FIRST_FOUR_SECONDS.search(prompt)
            and SILENT_END.search(prompt) and AFTER_ACTION.search(prompt)):
        declared = {4.0}
    if not declared:
        selected = plan.get("requested_content_seconds")
        if type(selected) in (int, float) and 0 < selected < 5:
            declared = {selected}
    if len(declared) == 1:
        seconds, = declared
        if 0 < seconds <= MINIMUM_FRAMES / FPS:
            return max(1, round(seconds * FPS))
    return None


def can_use_compact_silent_sample(plan, segment, windows):
    if (plan.get("mode") != "without_voice" or len(plan["segments"]) != 1
            or segment.get("submitted_authored_cut_group") is not True
            or segment.get("keep_start") != 0 or not windows
            or len(windows) != len(segment.get("local_cut_frames", []))
            or len(windows) < 2 or segment.get("authored_insert_windows")):
        return False
    protected = ("guide_enabled", "continuation", "carry_image", "first_frame_enabled",
                 "last_frame_enabled", "source_blocks", "speaker_units", "text", "audio_context",
                 "preserve_native_spoken_output")
    if (any(segment.get(flag) for flag in protected)
            or re.search(r"<(?:d\b|audio\s|video\s|\|(?:singing|lyrics))", segment["prompt"], re.I)):
        return False
    for window in windows:
        metadata = window.get("metadata")
        if (not isinstance(metadata, dict) or metadata.get("visual_only") is not True
                or any(metadata.get(flag) for flag in protected)):
            return False
    return True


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
        return {"required": {"plan_text": ("STRING", {"forceInput": True})},
                "optional": {"compact_silent_sample": ("BOOLEAN", {"default": False})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"

    def run(self, plan_text, compact_silent_sample=False):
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
        content_start = padding_start_frame(plan, last)
        tail_start = (last["keep_start"] + (last["keep_count"] if content_start is None else content_start)) / FPS
        last["keep_count"] += extra
        if (content_start is not None and content_start < MINIMUM_FRAMES
                and NO_SPEECH.search(last["prompt"])
                and not SPOKEN_INSTRUCTION.search(NO_SPEECH.sub("", last["prompt"]))
                and not any(last.get(flag) for flag in ("guide_enabled", "continuation", "carry_image",
                                                       "first_frame_enabled", "last_frame_enabled"))):
            last["terminal_silent_tail_crop"] = True
            last["delivered_frames"] = MINIMUM_FRAMES
        reserve = NATIVE_FRAME_SHORTFALL
        if compact_silent_sample and can_use_compact_silent_sample(plan, last, authored_windows):
            reserve = COMPACT_SILENT_SHORTFALL
        needed = last["keep_start"] + last["keep_count"] + reserve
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
