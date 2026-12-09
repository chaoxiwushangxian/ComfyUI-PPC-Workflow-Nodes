"""Fixed RunningHub nodes for frame-aligned, single-scene narration."""

import bisect
import json
import os
import re
import tempfile
import uuid
from fractions import Fraction
from pathlib import Path


FPS = 24
RATE = 24_000
SAMPLES_PER_FRAME = RATE // FPS
FRAGMENT_DIR = "vip_single_internal"
CATEGORY = "PPC/Single Scene"


def quiet_windows(samples):
    import numpy as np

    quiet = (np.abs(samples) <= 10 ** (-37 / 20)).all(axis=0)
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    return [
        (round(first / SAMPLES_PER_FRAME), round(end / SAMPLES_PER_FRAME))
        for first, end in zip(edges[::2], edges[1::2])
        if end - first >= round(RATE * .21)
    ]


def choose_cuts(total, gaps, *, max_segment_seconds=None):
    """Choose pause midpoints. The existing short-segment contract stays the default."""
    explicit_limit = max_segment_seconds is not None
    short_limit = max_segment_seconds if explicit_limit else 14
    upper_limit = max_segment_seconds if explicit_limit else 16
    preferred = min(upper_limit, 26) if explicit_limit else 12.25
    if total <= short_limit * FPS:
        return [0, total]
    pause_length = {}
    for first, end in gaps:
        center = (first + end) // 2
        if 0 < center < total and first < center < end:
            pause_length[center] = end - first
    candidates = [0, *sorted(pause_length), total]
    score = {0: (0, 0.0)}
    parents = {}
    for end in candidates[1:]:
        first_choice = bisect.bisect_left(candidates, end - upper_limit * FPS)
        last_choice = bisect.bisect_right(candidates, end - (4 if end == total else 7) * FPS)
        choices = [
            (score[start][0] + int(explicit_limit), score[start][1] + ((end - start) / FPS - preferred) ** 2, start)
            for start in candidates[first_choice:last_choice]
            if start in score
        ]
        if choices:
            count, cost, parents[end] = min(choices)
            pause_penalty = max(0, 8 - pause_length[end]) * .05 if end in pause_length else 0
            score[end] = count, cost + pause_penalty
    if total not in parents:
        raise ValueError("连续讲话过长。请在语意完整处加句号或停顿，再生成。")
    cuts = [total]
    while cuts[-1]:
        cuts.append(parents[cuts[-1]])
    return cuts[::-1]


def read_plan(raw):
    plan = json.loads(raw)
    if not re.fullmatch(r"[a-f0-9]{32}", plan["scope"]):
        raise ValueError("本次分段标识无效。")
    return plan


class PPCSingleSceneAudioPlan:
    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("STRING", "INT", "AUDIO")
    RETURN_NAMES = ("timeline_json", "segment_count", "complete_audio")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",)}, "optional": {
            "max_video_seconds": ("INT", {"default": 600, "min": 5, "max": 600}),
            "max_segment_seconds": ("INT", {"default": 0, "min": 0, "max": 30}),
        }}

    def prepare(self, audio, max_video_seconds=600, max_segment_seconds=0):
        import numpy as np
        from torch.nn.functional import pad

        waveform = audio["waveform"]
        if audio["sample_rate"] != RATE or waveform.ndim != 3 or waveform.shape[:2] not in ((1, 1), (1, 2)):
            raise ValueError("请使用 24 kHz 的单条单声道或双声道口播。")
        samples = waveform.shape[-1]
        frames = (samples + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME
        if not 5 <= max_video_seconds <= 600 or not (
            max_segment_seconds == 0 or 7 <= max_segment_seconds <= min(30, max_video_seconds)
        ):
            raise ValueError("应用的口播时长设置无效，请刷新后重试。")
        if not 0 < frames <= max_video_seconds * FPS:
            raise ValueError(f"口播为空或超过 {max_video_seconds} 秒。请缩短台词后重新生成。")
        values = waveform[0].detach().cpu().float().contiguous().numpy()
        if not np.isfinite(values).all():
            raise ValueError("口播音轨含无效采样，请检查音频。")
        short_limit = max_segment_seconds or 14
        gaps = quiet_windows(values) if frames > short_limit * FPS else []
        cuts = choose_cuts(frames, gaps, max_segment_seconds=max_segment_seconds or None)
        spans = [
            {"index": index, "start_frame": start, "end_frame": end}
            for index, (start, end) in enumerate(zip(cuts, cuts[1:]))
        ]
        plan = {"scope": uuid.uuid4().hex, "count": len(spans), "frames": frames, "segments": spans}
        complete = {
            "sample_rate": RATE,
            "waveform": pad(waveform, (0, frames * SAMPLES_PER_FRAME - samples)),
        }
        return (json.dumps(plan), len(spans), complete)


class PPCSingleSceneSegment:
    CATEGORY = CATEGORY
    FUNCTION = "select"
    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("segment_audio", "segment_prompt", "temporary_prefix")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "timeline_json": ("STRING", {"forceInput": True}),
            "complete_audio": ("AUDIO",),
            "segment_index": ("INT", {"forceInput": True, "min": 0}),
            "original_prompt": ("STRING", {"forceInput": True}),
        }}

    def select(self, timeline_json, complete_audio, segment_index, original_prompt):
        plan = read_plan(timeline_json)
        span = plan["segments"][segment_index]
        start, end = (span[name] * SAMPLES_PER_FRAME for name in ("start_frame", "end_frame"))
        section = {
            "sample_rate": complete_audio["sample_rate"],
            "waveform": complete_audio["waveform"][..., start:end].contiguous(),
        }
        if plan["count"] > 1:
            cues = [
                original_prompt,
                "保持原始参考的座位、头身方向、放松手位和静止背景，以原姿态接镜。",
            ]
            if segment_index > 0:
                cues.append("在气口后的第一帧延续原姿态，遇到新重音再自然转头、转移视线或起手。")
            if segment_index + 1 < plan["count"]:
                cues.append("最后一个重音后完成手势回落和视线回归，在气口前回到原姿态。")
            original_prompt = "\n".join(cues)
        return (section, original_prompt, f"{FRAGMENT_DIR}/{plan['scope']}/segment")


class PPCSingleSceneFragment:
    CATEGORY = CATEGORY
    FUNCTION = "append"
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "timeline_json": ("STRING", {"forceInput": True}),
            "state": ("STRING", {"forceInput": True}),
            "segment_index": ("INT", {"forceInput": True, "min": 0}),
        }, "optional": {
            "filename": ("STRING", {"forceInput": True}),
            "images": ("IMAGE",),
        }}

    def append(self, timeline_json, state, segment_index, filename=None, images=None):
        import folder_paths

        entries = json.loads(state)
        plan = read_plan(timeline_json)
        if not 0 <= segment_index < plan["count"] or len(entries) != segment_index:
            raise ValueError("分段顺序不完整，请重新生成。")
        root = Path(folder_paths.get_temp_directory()).resolve(strict=True)
        scope = root / FRAGMENT_DIR / plan["scope"]
        span = plan["segments"][segment_index]
        if images is not None and not filename:
            clip = write_scoped_video(scope, segment_index, images, span["end_frame"] - span["start_frame"])
        elif images is None and filename:
            clip = (root / filename).resolve(strict=True)
        else:
            raise ValueError("请为本段接入画面帧或临时片段文件。")
        if clip.parent != scope or clip.suffix.lower() != ".mp4":
            raise ValueError("片段超出本次合片临时目录。")
        return (json.dumps([*entries, {**span, "path": str(clip)}]),)


def write_scoped_video(scope, index, images, expected_frames):
    """Encode the sampled frames once, directly into this job's private cache."""
    import av
    import numpy as np

    if images.ndim != 4 or images.shape[-1] != 3 or images.shape[0] != expected_frames:
        raise ValueError("本段画面帧数或颜色格式与口播计划不符。")
    _, height, width, _ = images.shape
    if height < 2 or width < 2 or height % 2 or width % 2:
        raise ValueError("本段画面的分辨率不能用于 H.264 编码。")
    scope.mkdir(parents=True, exist_ok=True)
    if scope.resolve(strict=True) != scope:
        raise ValueError("本次视频的临时目录异常。")
    target = scope / f"segment_{index + 1:05d}.mp4"
    with tempfile.NamedTemporaryFile(dir=scope, suffix=".part", delete=False) as scratch:
        temporary = Path(scratch.name)
    try:
        with av.open(str(temporary), "w", format="mp4", options={"video_track_timescale": "90000"}) as output:
            stream = output.add_stream("libx264", rate=FPS)
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "12"}
            for frame_index, image in enumerate(images):
                pixels = image.detach().cpu().float().numpy()
                if not np.isfinite(pixels).all():
                    raise ValueError("本段画面含无效像素，请重新生成。")
                rgb = np.ascontiguousarray(np.clip(pixels * 255, 0, 255).astype(np.uint8))
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pts = frame_index
                frame.time_base = Fraction(1, FPS)
                output.mux(stream.encode(frame))
            output.mux(stream.encode(None))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
