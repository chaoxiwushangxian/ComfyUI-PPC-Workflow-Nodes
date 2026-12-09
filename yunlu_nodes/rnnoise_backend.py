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
    from pyrnnoise import RNNoise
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
            signal = (np.clip(normalized, -1.0, 1.0) * 32767.0).astype(np.int16)
            padded = np.pad(signal, (0, (-length) % 480))
            engine = RNNoise(sample_rate=48000)
            probabilities_and_frames = list(engine.denoise_chunk(padded[np.newaxis, :]))
            if not probabilities_and_frames:
                raise RuntimeError("RNNoise returned no audio frames.")
            probs, frames = zip(*probabilities_and_frames)
            wet = np.concatenate([np.asarray(frame, dtype=np.int16).reshape(-1) for frame in frames])[:length]
            voice = np.asarray(probs, dtype=np.float32).reshape(-1)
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
