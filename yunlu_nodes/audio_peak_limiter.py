"""Peak-only protection without loudness normalization, resampling or time shift."""

import math
import subprocess


class PPCAudioPeakLimiter:
    CATEGORY = "PPC/Audio"
    FUNCTION = "limit"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "ceiling": ("FLOAT", {"default": 0.84, "min": 0.1, "max": 1.0, "step": 0.01}),
        }, "optional": {
            "suppress_isolated_bursts": ("BOOLEAN", {"default": False}),
        }}

    def limit(self, audio, ceiling=0.84, suppress_isolated_bursts=False):
        import numpy as np
        import torch

        wave = audio["waveform"]
        sr = audio["sample_rate"]
        if not math.isfinite(ceiling) or not 0.1 <= ceiling <= 1:
            raise ValueError("Invalid peak ceiling")
        if (wave.ndim != 3 or wave.shape[1] not in (1, 2) or not wave.is_floating_point()
                or not isinstance(sr, int) or not 8000 <= sr <= 192000):
            raise ValueError("Expected floating mono/stereo audio at 8 to 192 kHz")
        if not torch.isfinite(wave).all():
            raise ValueError("Non-finite input audio")
        if suppress_isolated_bursts and wave.numel():
            clean = None
            for idx, sample in enumerate(wave):
                data = sample.detach().float().cpu().numpy()
                for start, stop, hop in _isolated_bursts(data, sr):
                    if clean is None:
                        clean = wave.clone()
                    fade = torch.linspace(1., 0., hop, device=wave.device, dtype=wave.dtype)
                    clean[idx, :, start-hop:start] *= fade
                    clean[idx, :, start:stop] = 0
                    clean[idx, :, stop:stop+hop] *= fade.flip(0)
            if clean is not None:
                wave = clean
                audio = {**audio, "waveform": wave}
        if not wave.numel() or wave.abs().max() <= ceiling:
            return (audio,)
        result = wave.clone()
        for idx, sample in enumerate(wave):
            if sample.abs().max() <= ceiling:
                continue
            data = sample.detach().float().cpu().T.contiguous().numpy()
            # Supply extra silence so the lookahead can flush even for tiny clips.
            padded = np.pad(data, ((0, sr // 50), (0, 0)))
            command = [
                "ffmpeg", "-nostdin", "-v", "error", "-f", "f32le",
                "-ar", str(sr), "-ac", str(data.shape[1]), "-i", "pipe:0",
                "-af", f"alimiter=limit={float(ceiling)}:attack=5:release=60:level=0:latency=1",
                "-f", "f32le", "pipe:1",
            ]
            proc = subprocess.run(command, input=padded.astype("<f4", copy=False).tobytes(),
                                  capture_output=True, timeout=120, check=True)
            out = np.frombuffer(proc.stdout, dtype="<f4")
            if out.size != padded.size or not np.isfinite(out).all():
                raise RuntimeError("Invalid FFmpeg limiter output")
            limited = out.reshape(padded.shape)[:len(data)]
            result[idx] = torch.from_numpy(limited.T.copy()).clamp(-ceiling, ceiling)
        return ({**audio, "waveform": result},)


def _isolated_bursts(data, sr):
    """Conservative speech-only cleanup at quiet joins. Never shorten audio."""
    import numpy as np

    hop = round(sr * 0.005)
    n = data.shape[-1] // hop
    if n < 61 or sr < 16000:
        return
    energy = np.max(np.abs(data[:, :n * hop]), axis=0).reshape(n, hop)
    rms = np.sqrt(np.mean(energy.astype(np.float64) ** 2, axis=1))

    def ranges(mask):
        return np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])).reshape(-1, 2)

    active = rms > 10 ** (-42 / 20)
    # Bridge gaps up to 20 ms to avoid targeting components of a syllable.
    for i, j in ranges(~active):
        if j - i <= 4:
            active[i:j] = True
    for i, j in ranges(active):
        if i < 21 or j + 36 > n or j - i > 9:
            continue
        if rms[i-21:i].max() >= 0.01 or rms[j:j+36].max() >= 0.01:
            continue
        # Require near-digital silence after the event on every channel.
        if energy[j+4:j+36].max() > 0.0005:
            continue
        segment = data[:, i*hop:j*hop]
        if np.abs(segment).max() < 0.035:
            continue
        spectrum = np.abs(np.fft.rfft(segment * np.hanning(segment.shape[1]))) ** 2
        freq = np.fft.rfftfreq(segment.shape[1], 1 / sr)
        if np.any(spectrum[:, freq <= 2700].sum(axis=1) > 0.35 * spectrum.sum(axis=1)):
            continue
        yield (i-1)*hop, (j+1)*hop, hop


NODE_CLASS_MAPPINGS = {"PPCAudioPeakLimiter": PPCAudioPeakLimiter}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCAudioPeakLimiter": "PPC Audio Peak Limiter"}
