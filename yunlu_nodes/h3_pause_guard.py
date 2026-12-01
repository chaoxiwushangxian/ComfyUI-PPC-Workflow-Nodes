"""Low-resolution H3 denoising guard for abrupt motion before speech resumes."""
import math

import torch


VIDEO_FPS = 24
FRAMES_PER_TOKEN = (1, 4, 4, 4, 4)
SPEECH_BIN_SECONDS = 0.01
QUIET_DBFS = -52.0
VOICE_DBFS = -48.0
MIN_QUIET_BINS = 25
MIN_VOICE_BINS = 3
PRE_ROLL_SECONDS = 0.34
RESUME_TRANSITION_SECONDS = 4 / VIDEO_FPS


def pause_boundaries(audio):
    """Locate actual pauses followed by sustained speech in the delivered PCM."""
    waveform = audio["waveform"]
    sample_rate = audio["sample_rate"]
    if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] < 1:
        raise ValueError("Pass one normalized audio waveform as B × channels × samples.")
    hop = round(sample_rate * SPEECH_BIN_SECONDS)
    if hop <= 0:
        raise ValueError("Invalid audio sample rate.")
    count = waveform.shape[-1] // hop
    if count < MIN_QUIET_BINS + MIN_VOICE_BINS:
        return ()
    levels = (
        waveform[0, :, :count * hop].detach().to(device="cpu", dtype=torch.float32)
        .reshape(waveform.shape[1], count, hop).square().mean(dim=-1)
        .amax(dim=0).clamp_min(1e-12).log10().mul(10.0)
    ).tolist()
    quiet_start = None
    last_quiet = None
    voiced = 0
    has_spoken = False
    windows = []
    for index, level in enumerate(levels):
        if not math.isfinite(level):
            raise ValueError("Audio waveform contains non-finite values.")
        if level <= QUIET_DBFS:
            if quiet_start is None or last_quiet != index - 1:
                quiet_start = index
            last_quiet = index
            voiced = 0
            continue
        if level < VOICE_DBFS:
            voiced = 0
            if last_quiet is not None and index - last_quiet > MIN_VOICE_BINS:
                quiet_start = last_quiet = None
            continue
        voiced += 1
        if voiced != MIN_VOICE_BINS:
            continue
        onset = index - MIN_VOICE_BINS + 1
        if (has_spoken and quiet_start is not None and last_quiet is not None
                and last_quiet - quiet_start + 1 >= MIN_QUIET_BINS
                and onset - last_quiet <= MIN_VOICE_BINS + 1):
            windows.append((quiet_start * hop / sample_rate, onset * hop / sample_rate))
        quiet_start = last_quiet = None
        has_spoken = True
    return tuple(windows)


def protected_tokens(token_count, pauses):
    """Map the ends of pauses to H3 tokens that finish before speech starts."""
    result = []
    start_frame = 0
    for index in range(token_count):
        end_frame = start_frame + FRAMES_PER_TOKEN[index % len(FRAMES_PER_TOKEN)]
        if index >= 2:
            start = start_frame / VIDEO_FPS
            end = end_frame / VIDEO_FPS
            if any(pause <= start and resume - PRE_ROLL_SECONDS < end <= resume
                   for pause, resume in pauses):
                result.append(index)
        start_frame = end_frame
    return tuple(result)


def video_layout(packed, shapes):
    if len(shapes) != 2 or len(shapes[0]) != 5 or len(shapes[1]) != 4:
        raise ValueError("Expected a packed MiniMax H3 video/audio prediction.")
    video_shape, audio_shape = tuple(shapes[0]), tuple(shapes[1])
    batch, channels, length, _, _ = video_shape
    video_values = math.prod(video_shape[1:])
    audio_values = math.prod(audio_shape[1:])
    if (channels != 24 or audio_shape[1:3] != (32, 2) or audio_shape[0] != batch
            or packed.shape != (batch, 1, video_values + audio_values)):
        raise ValueError("Packed H3 prediction and latent stream dimensions disagree.")
    return video_shape, video_values


def limit_pose_step(packed, shapes, tokens):
    """Preserve the speech stream. Bound a new video step to recent quiet motion."""
    if not tokens:
        return packed
    video_shape, video_values = video_layout(packed, shapes)
    length = video_shape[2]
    if any(index < 2 or index >= length for index in tokens):
        raise ValueError("Motion guard index is outside the video latent stream.")
    result = packed.clone()
    video = result[:, :, :video_values].reshape(video_shape)
    for index in tokens:
        second_previous = video[:, :, index - 2]
        previous = video[:, :, index - 1]
        value = video[:, :, index]
        recent = (previous - second_previous).float()
        proposed = (value - previous).float()
        # A narrow relative cap preserves stationary frames and leaves ordinary constant motion alone.
        recent_norm = recent.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        proposed_norm = proposed.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        scale = (1.25 * recent_norm / proposed_norm.clamp_min(1e-6)).clamp(max=1.0)
        limited = (previous.float() + proposed * scale).to(value.dtype)
        value.copy_(torch.where(scale < 1, limited, value))
    return result


class YunluH3PauseMotionGuard:
    """Connect the output to SelfLift low_res_model and keep high_res_model original."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "original_audio": ("AUDIO",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "Yunlu/H3"

    def apply(self, model, original_audio):
        pauses = pause_boundaries(original_audio)
        if not pauses:
            return (model,)
        candidate = model.clone()

        def before_step(args):
            shapes = getattr(args["model"], "latent_shapes", None)
            if not shapes or len(shapes[0]) != 5:
                raise RuntimeError("MiniMax H3 packed latent shape unavailable in the denoiser.")
            indices = protected_tokens(shapes[0][2], pauses)
            return limit_pose_step(args["denoised"], shapes, indices)

        candidate.set_model_sampler_post_cfg_function(before_step)
        return (candidate,)


def transition_tokens(token_count, pauses):
    """Return per-token caps across the last quiet frames and first voiced token."""
    result = []
    start_frame = 0
    for index in range(token_count):
        end_frame = start_frame + FRAMES_PER_TOKEN[index % len(FRAMES_PER_TOKEN)]
        if index >= 2:
            start = start_frame / VIDEO_FPS
            end = end_frame / VIDEO_FPS
            bounds = [
                1.08 if start < resume < end else 1.16 if start >= resume else 1.25
                for pause, resume in pauses
                if pause <= start and resume - PRE_ROLL_SECONDS < end
                and start < resume + RESUME_TRANSITION_SECONDS
            ]
            if bounds:
                result.append((index, min(bounds)))
        start_frame = end_frame
    return tuple(result)


def limit_spatial_pose_step(packed, shapes, tokens):
    """Preserve the speech stream. Bound a new video step to recent quiet motion."""
    if not tokens:
        return packed
    video_shape, video_values = video_layout(packed, shapes)
    length = video_shape[2]
    if any(index < 2 or index >= length for index, _ in tokens):
        raise ValueError("Motion guard index is outside the video latent stream.")
    result = packed.clone()
    video = result[:, :, :video_values].reshape(video_shape)
    for index, cap in tokens:
        second_previous = video[:, :, index - 2]
        previous = video[:, :, index - 1]
        value = video[:, :, index]
        recent = previous.float() - second_previous.float()
        proposed = value.float() - previous.float()
        # Preserve each channel's spatial mean so the guard cannot introduce a global latent offset.
        recent_motion = recent - recent.mean(dim=(-2, -1), keepdim=True)
        proposed_motion = proposed - proposed.mean(dim=(-2, -1), keepdim=True)
        recent_norm = recent_motion.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        proposed_norm = proposed_motion.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        scale = (cap * recent_norm / proposed_norm.clamp_min(1e-6)).clamp(max=1.0)
        limited = (value.float() + proposed_motion * (scale - 1.0)).to(value.dtype)
        value.copy_(torch.where(scale < 1, limited, value))
    return result


class YunluH3PauseMotionGuardV2:
    """Connect the output to SelfLift low_res_model and keep high_res_model original."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "original_audio": ("AUDIO",)},
                "optional": {"sampling_audio": ("AUDIO",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "Yunlu/H3"

    def apply(self, model, original_audio, sampling_audio=None):
        pauses = pause_boundaries(original_audio)
        if sampling_audio is not None:
            pauses += pause_boundaries(sampling_audio)
        if not pauses:
            return (model,)
        candidate = model.clone()

        def before_step(args):
            shapes = getattr(args["model"], "latent_shapes", None)
            if not shapes or len(shapes[0]) != 5:
                raise RuntimeError("MiniMax H3 packed latent shape unavailable in the denoiser.")
            indices = transition_tokens(shapes[0][2], pauses)
            return limit_spatial_pose_step(args["denoised"], shapes, indices)

        candidate.set_model_sampler_post_cfg_function(before_step)
        return (candidate,)


NODE_CLASS_MAPPINGS = {
    "YunluH3PauseMotionGuard": YunluH3PauseMotionGuard,
    "YunluH3PauseMotionGuardV2": YunluH3PauseMotionGuardV2,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YunluH3PauseMotionGuard": "Yunlu H3 Pause Motion Guard",
    "YunluH3PauseMotionGuardV2": "Yunlu H3 Pause Motion Guard V2",
}
