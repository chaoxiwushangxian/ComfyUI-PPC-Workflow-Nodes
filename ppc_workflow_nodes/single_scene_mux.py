"""Reassemble a single-scene job's temporary H.264 clips onto its master audio."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from fractions import Fraction
from pathlib import Path


_FPS = 24
_SAMPLE_RATE = 24_000
_SAMPLES_PER_FRAME = _SAMPLE_RATE // _FPS
_MAX_FRAMES = 600 * _FPS
_VIDEO_CLOCK = Fraction(1, 90_000)
_AUDIO_CLOCK = Fraction(1, _SAMPLE_RATE)
_VIDEO_TICKS_PER_FRAME = 90_000 // _FPS
_SCOPE = re.compile(r"[0-9a-f]{32}")
_FRAGMENT = re.compile(r"segment[A-Za-z0-9_-]*\.mp4", re.IGNORECASE)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _segments(source_video, timeline_json, root):
    try:
        receipt = json.loads(source_video)
        plan = json.loads(timeline_json)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("无法读取本次分段记录，请重新准备口播。") from exc

    _require(isinstance(plan, dict) and isinstance(receipt, list), "本次分段记录格式异常，请重新准备口播。")
    scoped_name = plan.get("scope")
    total = plan.get("frames")
    count = plan.get("count")
    spans = plan.get("segments")
    _require(isinstance(scoped_name, str) and _SCOPE.fullmatch(scoped_name), "缺少本次视频的临时目录编号。")
    _require(type(total) is int and 0 < total <= _MAX_FRAMES, "合片时长无效，请检查口播稿长度。")
    _require(
        type(count) is int and 0 < count <= total and isinstance(spans, list) and count == len(spans) == len(receipt),
        "本次生成的片段数量与口播计划不符，请检查任务状态。",
    )

    scope = root / "vip_single_internal" / scoped_name
    try:
        resolved_scope = scope.resolve(strict=True)
    except OSError as exc:
        raise ValueError("本次视频的临时片段目录不可用，请检查生成任务状态。") from exc
    _require(resolved_scope == scope and scope.is_dir(), "本次视频的临时片段目录异常。")

    clips = []
    seen = set()
    cursor = 0
    for index, (span, fragment) in enumerate(zip(spans, receipt, strict=True)):
        _require(isinstance(span, dict) and isinstance(fragment, dict), "分段记录格式异常，请重新准备口播。")
        start, end = span.get("start_frame"), span.get("end_frame")
        _require(
            type(start) is int and type(end) is int and start == cursor and start < end <= total,
            "口播的分段时间轴不连续，请重新准备口播。",
        )
        expected = {"index": index, "start_frame": start, "end_frame": end}
        _require(
            all(type(fragment.get(key)) is int and fragment[key] == value for key, value in expected.items())
            and type(span.get("index")) is int and span["index"] == index,
            "片段顺序或保留帧与本次口播计划不符，请检查任务状态。",
        )
        name = fragment.get("path")
        _require(isinstance(name, str) and name and "\x00" not in name, "片段路径缺失或无效。")
        path = Path(name)
        if not path.is_absolute():
            path = root / path
        _require(path.parent == scope and _FRAGMENT.fullmatch(path.name), "片段不属于本次视频的临时目录。")
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise ValueError("本次视频的片段文件不可用，请检查生成任务状态。") from exc
        _require(resolved == path and path.is_file() and path not in seen, "片段无效或重复，请检查生成任务状态。")
        clips.append((path, end - start))
        seen.add(path)
        cursor = end

    _require(cursor == total, "本次生成缺少部分口播帧，请检查任务状态。")
    return clips, total


def _track(container):
    _require(len(container.streams.video) == 1, "每个片段须含有一条视频轨。")
    stream = container.streams.video[0]
    _require(
        stream.codec_context.name == "h264" and stream.average_rate == _FPS,
        "片段必须使用 24 fps 的 H.264 编码，请检查生成设置。",
    )
    _require(stream.start_time is not None and stream.time_base is not None, "视频片段缺少有效时间戳。")
    return stream


def _signature(stream):
    codec = stream.codec_context
    return (
        codec.width, codec.height, codec.pix_fmt, bytes(codec.extradata or b""),
        stream.sample_aspect_ratio, stream.color_range, stream.color_primaries, stream.color_trc, stream.colorspace,
    )


def _audio_packets(sink, waveform):
    import av
    import numpy as np

    layout = "mono" if waveform.shape[0] == 1 else "stereo"
    stream = sink.add_stream("aac", rate=_SAMPLE_RATE)
    stream.layout = layout
    stream.bit_rate = 69_000 if layout == "mono" else 128_000
    stream.time_base = _AUDIO_CLOCK
    for start in range(0, waveform.shape[1], 1024):
        block = np.ascontiguousarray(waveform[:, start : start + 1024])
        frame = av.AudioFrame.from_ndarray(block, format="fltp", layout=layout)
        frame.sample_rate = _SAMPLE_RATE
        frame.time_base = _AUDIO_CLOCK
        frame.pts = start
        yield from stream.encode(frame)
    yield from stream.encode(None)


def _audit(path, signature, expected_frames, expected_payload):
    import av

    with av.open(str(path)) as saved:
        stream = _track(saved)
        _require(
            stream.start_time == 0 and stream.time_base == _VIDEO_CLOCK
            and stream.frames == expected_frames and _signature(stream) == signature,
            "合成后画面规格或帧数异常，已停止交付。",
        )
        frame_positions = set()
        payload = hashlib.sha256()
        previous_dts = None
        for packet in saved.demux(stream):
            if not packet.size:
                continue
            _require(
                packet.pts is not None and packet.dts is not None and packet.time_base == _VIDEO_CLOCK
                and packet.pts % _VIDEO_TICKS_PER_FRAME == 0
                and (previous_dts is None or packet.dts > previous_dts),
                "合成后视频时间戳不连续，已停止交付。",
            )
            position = packet.pts // _VIDEO_TICKS_PER_FRAME
            _require(0 <= position < expected_frames and position not in frame_positions, "合成后存在缺帧或重复帧。")
            frame_positions.add(position)
            previous_dts = packet.dts
            payload.update(bytes(packet))

        _require(
            len(frame_positions) == expected_frames and payload.digest() == expected_payload,
            "合成后画面数据与生成片段不一致，已停止交付。",
        )
        _require(len(saved.streams.audio) == 1, "合成后缺少完整口播音轨，已停止交付。")
        audio = saved.streams.audio[0]
        _require(
            audio.codec_context.name == "aac" and audio.codec_context.sample_rate == _SAMPLE_RATE
            and audio.start_time == 0 and audio.time_base is not None and audio.duration is not None
            and audio.duration * audio.time_base == Fraction(expected_frames, _FPS),
            "合成后口播音轨和画面时长不一致，已停止交付。",
        )


def _assemble(clips, waveform, target, frames):
    import av

    payload = hashlib.sha256()
    with av.open(str(clips[0][0])) as source, av.open(
        str(target), "w", format="mp4",
        options={"movie_timescale": "96000", "video_track_timescale": "90000"},
    ) as saved:
        template = _track(source)
        signature = _signature(template)
        video = saved.add_stream_from_template(template=template, opaque=True)
        video.time_base = _VIDEO_CLOCK
        sound = iter(_audio_packets(saved, waveform))
        next_sound = next(sound, None)
        cursor = 0
        previous_dts = None
        for path, count in clips:
            with av.open(str(path)) as clip:
                stream = _track(clip)
                _require(
                    _signature(stream) == signature and stream.frames == count,
                    "片段的保留帧或编码规格不一致，请检查清晰度和生成设置。",
                )
                origin = stream.start_time * stream.time_base
                positions = set()
                for packet in clip.demux(stream):
                    if not packet.size:
                        continue
                    _require(
                        packet.pts is not None and packet.dts is not None and packet.time_base is not None,
                        "生成片段缺少有效帧时间戳。",
                    )
                    position = (packet.pts * packet.time_base - origin) * _FPS
                    _require(
                        position.denominator == 1 and 0 <= position < count and position not in positions,
                        "生成片段未落在 24 fps 的连续帧轴上。",
                    )
                    if not positions:
                        _require(packet.is_keyframe and position == 0, "生成片段没有可独立解码的首帧。")
                    positions.add(position)
                    decode_time = packet.dts * packet.time_base - origin + Fraction(cursor, _FPS)
                    decode_tick = decode_time / _VIDEO_CLOCK
                    _require(
                        decode_tick.denominator == 1 and (previous_dts is None or decode_tick > previous_dts),
                        "相邻片段的解码时间戳冲突，已停止合片。",
                    )
                    previous_dts = decode_tick
                    while next_sound is not None and next_sound.dts * next_sound.time_base <= decode_time:
                        saved.mux(next_sound)
                        next_sound = next(sound, None)
                    payload.update(bytes(packet))
                    packet.pts = (cursor + position.numerator) * _VIDEO_TICKS_PER_FRAME
                    packet.dts = decode_tick.numerator
                    packet.duration = _VIDEO_TICKS_PER_FRAME
                    packet.time_base = _VIDEO_CLOCK
                    packet.stream = video
                    saved.mux(packet)
                _require(len(positions) == count, "生成片段的实际帧数与口播计划不一致。")
            cursor += count
        while next_sound is not None:
            saved.mux(next_sound)
            next_sound = next(sound, None)
    _audit(target, signature, frames, payload.digest())


class PPCSingleScenePacketMux:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_video": ("STRING", {"forceInput": True}),
            "timeline_json": ("STRING", {"forceInput": True}),
            "complete_audio": ("AUDIO",),
        }}

    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "mux"
    CATEGORY = "PPC/Single Scene"
    DESCRIPTION = "Join the current job's ordered fragments and master audio without encoding the picture again."

    def mux(self, source_video, timeline_json, complete_audio):
        import folder_paths
        import numpy as np
        from comfy_api.latest import InputImpl

        root = Path(folder_paths.get_temp_directory()).resolve(strict=True)
        clips, frames = _segments(source_video, timeline_json, root)
        tensor = complete_audio["waveform"]
        _require(
            complete_audio["sample_rate"] == _SAMPLE_RATE and tensor.ndim == 3
            and tensor.shape[0] == 1 and tensor.shape[1] in (1, 2)
            and tensor.shape[2] == frames * _SAMPLES_PER_FRAME,
            "完整母带须为与成片帧数一致的 24 kHz 音频，请重新准备口播。",
        )
        waveform = tensor[0].detach().cpu().float().contiguous().numpy()
        _require(np.isfinite(waveform).all(), "完整母带包含无效采样，请重新准备口播。")

        directory = Path(tempfile.mkdtemp(prefix="ppc_single_mux_", dir=root))
        target = directory / "single_scene.mp4"
        try:
            _assemble(clips, waveform, target, frames)
            return (InputImpl.VideoFromFile(str(target)),)
        except Exception:
            target.unlink(missing_ok=True)
            directory.rmdir()
            raise
