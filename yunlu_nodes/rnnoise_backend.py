"""RNNoise processing independent of the host's custom-node registry.

Adapted from Egregora Audio Super Resolution at 4d805f20b335100c1886e4a3a85d4dbd4fb4adc4.
See docs/licenses/Egregora-MIT.txt.
"""

import math


def denoise_reference(
    audio, frame_ms, stereo_mode, strength, mix_curve, adaptive_mode,
    adaptive_amount, vad_threshold, vad_smooth_ms, post_gain_db, limit_ceiling,
    ceiling,
):
    import numpy as np
    import torch
    from torchaudio.functional import resample

    if isinstance(audio, torch.Tensor):
        if audio.ndim not in (2, 3):
            raise ValueError("Tensor audio must be [C,T] or [B,C,T].")
        audio = {"waveform": audio, "sample_rate": 48000}

    waveform = audio["waveform"].float()
    rate = int(audio["sample_rate"])
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 3 or not waveform.numel():
        raise ValueError("Expected nonempty audio with shape [B,C,T].")

    target = waveform if rate == 48000 else resample(waveform, rate, 48000)
    if stereo_mode == "downmix_mono":
        target = target.mean(dim=1, keepdim=True)

    length = target.shape[-1]
    rendered = []
    for batch in target:
        channels = []
        for dry in batch:
            normalized = dry.detach().cpu().numpy()
            signal = _pcm16(normalized * 32767.0)
            padded = np.pad(signal, (0, (-length) % 480))
            wet, voice = _frames(padded)
            wet = wet[:length]
            if vad_smooth_ms > 0:
                alpha = math.exp(-10.0 / vad_smooth_ms)
                smoothed = np.empty_like(voice)
                value = voice[0]
                for index, probability in enumerate(voice):
                    value = alpha * value + (1.0 - alpha) * probability
                    smoothed[index] = value
                voice = smoothed
            voice = np.clip(voice, 0.0, 1.0)
            wet_strength = np.full_like(voice, strength)
            if adaptive_mode == "more_on_noise":
                wet_strength = strength + adaptive_amount * (1.0 - voice) * (1.0 - strength)
            elif adaptive_mode == "more_on_speech":
                wet_strength = strength + adaptive_amount * voice * (1.0 - strength)
            elif adaptive_mode == "gate_on_noise":
                wet_strength = np.where(
                    voice < vad_threshold,
                    strength + adaptive_amount * (1.0 - strength),
                    strength * (1.0 - adaptive_amount),
                )
            gains = np.repeat(np.clip(wet_strength, 0.0, 1.0), 480)[:length]
            if mix_curve == "equal_power":
                dry_gain = np.cos(0.5 * math.pi * gains, dtype=np.float32)
                wet_gain = np.sin(0.5 * math.pi * gains, dtype=np.float32)
            else:
                dry_gain = 1.0 - gains
                wet_gain = gains
            mixed = np.clip(dry_gain * normalized + wet_gain * (wet.astype(np.float32) / 32768.0), -1, 1)
            channels.append(torch.from_numpy(mixed).to(dry.device))
        rendered.append(torch.stack(channels))
    output = torch.stack(rendered)
    if rate != 48000:
        output = resample(output, 48000, rate)

    output = output * (10.0 ** (post_gain_db / 20.0))
    if limit_ceiling:
        peak = output.abs().max().item()
        if peak > ceiling:
            output = output * (ceiling / peak)

    metadata = dict(audio.get("meta", {}))
    metadata["rnnoise"] = {
        "frame_ms": int(frame_ms),
        "stereo_mode": str(stereo_mode),
        "strength": float(strength),
        "mix_curve": str(mix_curve),
        "adaptive_mode": str(adaptive_mode),
        "adaptive_amount": float(adaptive_amount),
        "vad_threshold": float(vad_threshold),
        "vad_smooth_ms": int(vad_smooth_ms),
        "post_gain_db": float(post_gain_db),
        "limit_ceiling": bool(limit_ceiling),
        "ceiling": float(ceiling),
    }
    return {"waveform": output.clamp(-1.0, 1.0).contiguous(), "sample_rate": rate, "meta": metadata}

def _frames(padded):
    """Process 48 kHz mono PCM without importing audiolab or its PyAV filters."""
    import ctypes as ct
    from importlib import metadata
    import platform
    import numpy as np

    try:
        dist = metadata.distribution("pyrnnoise")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("Install pyrnnoise==0.4.6 in the execution worker") from exc
    names = {"Linux": "librnnoise.so", "Windows": "rnnoise.dll", "Darwin": "librnnoise.dylib"}
    system = platform.system()
    if system not in names:
        raise RuntimeError(f"Unsupported RNNoise platform: {system}")
    binary = dist.locate_file("pyrnnoise/" + names[system])
    try:
        lib = ct.CDLL(str(binary.resolve(strict=True)))
        _check_native_api(lib)
    except (OSError, AttributeError, ValueError) as exc:
        raise RuntimeError(
            f"Incompatible pyrnnoise {dist.version} on {system}. "
            "Install pyrnnoise==0.4.6 with the 480-sample RNNoise library."
        ) from exc
    ptr = ct.POINTER(ct.c_float)
    lib.rnnoise_create.argtypes = [ct.c_void_p]
    lib.rnnoise_create.restype = ct.c_void_p
    lib.rnnoise_destroy.argtypes = [ct.c_void_p]
    lib.rnnoise_destroy.restype = None
    lib.rnnoise_process_frame.argtypes = [ct.c_void_p, ptr, ptr]
    lib.rnnoise_process_frame.restype = ct.c_float
    frames = np.array(padded, dtype=np.float32, order="C", copy=True).reshape(-1, 480)
    probabilities = np.empty(len(frames), dtype=np.float32)
    state = lib.rnnoise_create(None)
    if not state:
        raise RuntimeError("Cannot allocate RNNoise state")
    try:
        for idx, frame in enumerate(frames):
            buf = frame.ctypes.data_as(ptr)
            probabilities[idx] = lib.rnnoise_process_frame(state, buf, buf)
    finally:
        lib.rnnoise_destroy(state)
    if not np.isfinite(frames).all() or not np.isfinite(probabilities).all():
        raise RuntimeError(f"Non-finite RNNoise output from pyrnnoise {dist.version}")
    return _pcm16(frames.ravel()), probabilities


def _pcm16(samples):
    """Leave headroom for overshoots without wrapping signed PCM or pumping per frame."""
    import numpy as np

    peak = float(np.max(np.abs(samples)))
    if not math.isfinite(peak):
        raise ValueError("Non-finite PCM input")
    if peak > 32767.0:
        samples = samples * (0.95 * 32767.0 / peak)
    return np.clip(samples, -32768, 32767).astype(np.int16)


def _check_native_api(lib):
    """Check the PCM API used here, independently of the Python wrapper version."""
    import ctypes as ct

    for name in ("rnnoise_create", "rnnoise_destroy", "rnnoise_process_frame",
                 "rnnoise_get_frame_size"):
        getattr(lib, name)
    lib.rnnoise_get_frame_size.argtypes = []
    lib.rnnoise_get_frame_size.restype = ct.c_int
    if lib.rnnoise_get_frame_size() != 480:
        raise ValueError("Unsupported RNNoise frame size")
