import math

import numpy as np

from .quiet_window import select_quiet_window


class PPCNativeHoldWindow:
    """Select one synchronous native audio/video interval for downstream ASR."""
    CATEGORY = "PPC/Drama"
    FUNCTION = "select"
    RETURN_TYPES = ("IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("candidate_frames", "candidate_audio", "start_frame")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "audio": ("AUDIO",),
            "reference": ("IMAGE",), "previous_audio": ("AUDIO",),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0}),
            "frames": ("INT", {"default": 10, "min": 1})}}

    def select(self, images, audio, reference, previous_audio, fps, frames):
        if not math.isfinite(fps) or fps <= 0 or frames < 1:
            raise ValueError("Invalid frame window")
        if images.ndim != 4 or reference.ndim != 4 or not len(reference) or reference.shape[1:] != images.shape[1:]:
            raise ValueError("Reference and continuation must have matching dimensions")
        wav = audio["waveform"]
        prev = previous_audio["waveform"]
        sr, prev_sr = int(audio["sample_rate"]), int(previous_audio["sample_rate"])
        if min(sr, prev_sr) <= 0 or wav.ndim != 3 or prev.ndim != 3 or wav.shape[0] != 1 or prev.shape[0] != 1 or prev.shape[-1] < 1:
            raise ValueError("Expected one native audio batch")
        thumb = images[:, ::4, ::4, :].detach().float().cpu().numpy()
        ref = reference[-8:, ::4, ::4, :].detach().float().cpu().numpy()
        level = wav[0].detach().float().cpu().numpy()
        combined = np.sqrt(np.mean(level**2, axis=0))
        ambient = prev[..., -max(1, round(prev_sr*0.075)):].detach().float()
        start = select_quiet_window(thumb, combined, sr, fps, frames, ref, float(ambient.square().mean().sqrt()))
        lo, hi = round(start*sr/fps), round((start+frames)*sr/fps)
        return images[start:start+frames], {**audio, "waveform": wav[..., lo:hi]}, start
