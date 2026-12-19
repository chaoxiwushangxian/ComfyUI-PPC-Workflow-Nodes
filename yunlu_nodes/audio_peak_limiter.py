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
        }}

    def limit(self, audio, ceiling=0.84):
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


NODE_CLASS_MAPPINGS = {"PPCAudioPeakLimiter": PPCAudioPeakLimiter}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCAudioPeakLimiter": "PPC Audio Peak Limiter"}
