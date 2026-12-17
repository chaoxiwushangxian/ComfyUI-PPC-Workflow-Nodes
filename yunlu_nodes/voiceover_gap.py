"""Optional delay for an isolated, pre-padded voiceover following live speech.

Only connect an automatic two-part take with separate clean speech tracks.
The live track defines the available sample budget. Never shorten either stem.
"""
import numpy as np


def _levels(audio):
    import torch

    if not isinstance(audio, dict) or type(audio.get("sample_rate")) is not int or audio["sample_rate"] != 32000:
        return None
    x = audio.get("waveform")
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.shape[0] != 1:
        return None
    if x.shape[1] not in (1, 2) or not 16000 <= x.shape[2] <= 320000:
        return None
    if not x.is_floating_point() or x.layout != torch.strided:
        return None
    samples = x.detach().cpu().float().numpy()[0]
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1.001:
        return None
    # Use the louder channel so opposite stereo phases cannot mask speech.
    remainder = samples.shape[-1] % 640
    if remainder:
        samples = np.pad(samples, ((0, 0), (0, 640 - remainder)))
    steps = samples.shape[-1] // 640
    blocks = samples[:, :steps * 640].reshape(len(samples), steps, 640)
    energy = np.mean(blocks * blocks, axis=2).max(axis=0)
    return 10 * np.log10(energy + 1e-12)


def _delay(a, b):
    estimates = []
    for threshold in (-36, -35, -34):
        live = np.flatnonzero(a > threshold)
        voice = np.flatnonzero(b > threshold)
        if min(len(live), len(voice)) < 8:
            return 0
        end, start = int(live[-1]) + 1, int(voice[0])
        if end <= start or start < 10 or len(a) - end < 10:
            return 0
        # Isolated knocks or a noise floor too high for a clear boundary.
        if end - live[-3] > 4 or voice[2] - start > 3:
            return 0
        if np.max(b[:start-5]) > -50 or np.max(a[end+5:]) > -43:
            return 0
        # A 180 ms pause rounded up to the 24 fps delivery clock.
        estimates.append(((end - start + 9) * 24 + 49) // 50)
    if max(estimates) > 12 or max(estimates) - min(estimates) > 1:
        return 0
    return max(estimates)


class PPCVoiceoverGap:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "live": ("AUDIO",), "voiceover": ("AUDIO",),
            "auto_pair": ("BOOLEAN", {"forceInput": True}),
            "protected": ("BOOLEAN", {"forceInput": True}),
            "enabled": ("BOOLEAN", {"default": False}),
        }}

    CATEGORY = "PPC/Audio"
    RETURN_TYPES = ("AUDIO", "INT")
    RETURN_NAMES = ("voiceover", "delay_samples")
    FUNCTION = "align"

    def align(self, live, voiceover, auto_pair, protected, enabled=False):
        unchanged = (voiceover, 0)
        if enabled is not True or auto_pair is not True or protected is not False:
            return unchanged
        a, b = _levels(live), _levels(voiceover)
        if a is None or b is None:
            return unchanged
        frames = _delay(a, b)
        dx = (frames * 32000 + 12) // 24
        x = voiceover["waveform"]
        if dx == 0 or x.shape[-1] + dx > live["waveform"].shape[-1]:
            return unchanged
        from torch.nn.functional import pad

        return (dict(voiceover, waveform=pad(x, (dx, 0))), dx)


NODE_CLASS_MAPPINGS = {"PPCVoiceoverGap": PPCVoiceoverGap}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCVoiceoverGap": "PPC Voiceover Gap"}
