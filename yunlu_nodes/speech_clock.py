"""Continuous, speech-aware duration fit with a common stereo clock."""

import re
import numpy as np


def fit_audio(audio, sr, seconds, protection=0.35, hop_ms=20, release=0.5):
    from scipy.ndimage import maximum_filter1d, gaussian_filter1d
    from scipy.signal import correlate

    a = np.asarray(audio, dtype=np.float64)
    if (
        a.ndim != 2
        or a.shape[1] not in (1, 2)
        or not np.isfinite(a).all()
        or sr < 8000
        or not len(a)
    ):
        raise ValueError("Invalid audio")
    target = int(round(sr * seconds))
    if target < 1 or len(a) > 2 * target:
        raise ValueError("Dialogue exceeds the available time")
    if np.max(np.abs(a)) < 0.0001:
        raise ValueError("Silent speech track")
    if len(a) <= target:
        return a.copy(), np.array([0, len(a) / sr]), np.array([0, len(a) / sr])
    hop = round(sr * 0.01)
    step = round(sr * hop_ms / 1000)
    search = round(step * 0.73)
    length = 2 * step
    if target < length * 3:
        raise ValueError("Duration is too short")
    channel = np.argmax(np.sum(a * a, axis=0))
    mono = a[:, channel]
    frames = mono[: len(a) // hop * hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1))

    env = maximum_filter1d(rms, size=5)
    weight = 0.30 + 0.70 * np.clip((20 * np.log10(env + 1e-6) + 46) / 23, 0, 1)
    quiet = rms < 0.004
    for i, j in np.where(np.diff(np.r_[0, quiet.astype(int), 0]))[0].reshape(-1, 2):
        if j - i >= 40:
            weight[i:j] = np.maximum(weight[i:j], 0.68)
    # Reserve time for fricatives, stops and voiced onsets wherever they occur.
    edge = np.sqrt(np.mean(np.diff(frames, axis=1) ** 2, axis=1)) / (rms + 1e-6)
    onset = np.maximum(0, np.diff(rms, prepend=0)) / (env + 1e-6)
    score = np.maximum(np.clip((edge - 0.14) * 2, 0, 1), onset) * (~quiet)
    weight *= 1 + protection * gaussian_filter1d(maximum_filter1d(score, 7), 3)
    # Give phrase endings extra time before long turn gaps.
    for i, j in np.where(np.diff(np.r_[0, quiet.astype(int), 0]))[0].reshape(-1, 2):
        if j - i >= 40 and i > 0:
            margin = np.arange(max(0, i - 55), i)
            weight[margin] *= 1 + release * np.exp(-(((i - margin - 21) / 19) ** 2))
    weight = gaussian_filter1d(weight, 2)
    weight[:10] = weight[-10:] = 1
    axis = np.linspace(0, len(a), len(weight) + 1)
    clock = np.r_[0, weight.cumsum()]
    clock *= target / clock[-1]
    y = np.zeros((target, a.shape[1]))
    y[:length] = a[:length]
    prev = 0
    starts = sorted(set(range(step, target - length + 1, step)) | {target - length})
    last = 0
    for o in starts:
        overlap = length - (o - last)
        center = round(np.interp(o + step, clock, axis) - step)
        lo = max(0, prev + 1, center - search)
        hi = min(len(a) - length - 1, center + search)
        if o == target - length:
            best = len(a) - length
        else:
            lo = min(lo, hi)
            ref = y[o : o + overlap, channel]
            part = mono[lo : hi + overlap]
            corr = correlate(part, ref, "valid", method="fft")
            ener = np.r_[0, (part**2).cumsum()]
            score = corr / np.sqrt(
                (ener[overlap:] - ener[:-overlap] + 1e-8) * (ref @ ref + 1e-8)
            )
            best = lo + np.argmax(
                score - 0.12 * ((np.arange(lo, hi + 1) - center) / search) ** 2
            )
        fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, overlap))[:, None]
        y[o : o + overlap] += fade * (a[best : best + overlap] - y[o : o + overlap])
        y[o + overlap : o + length] = a[best + overlap : best + length]
        prev, last = best, o
    return y * 0.92, axis / sr, clock / sr


class PPCSpeechAdaptiveClock:
    CATEGORY = "audio"
    RETURN_TYPES = ("AUDIO", "STRING")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "duration": ("FLOAT", {"min": 0.1, "default": 5.0}),
                "timeline": ("STRING", {"multiline": True}),
            }
        }

    def run(self, audio, duration, timeline):
        import torch

        wav = audio["waveform"]
        if wav.ndim != 3 or wav.shape[0] != 1:
            raise ValueError("One continuous clip required")
        y, src, dst = fit_audio(
            wav[0].detach().cpu().double().numpy().T, audio["sample_rate"], duration
        )

        def marker(match):
            start, end = map(float, match.groups())
            if not 0 <= start < end <= src[-1] + 0.05:
                raise ValueError("Check dialogue timestamps")
            a, b = np.interp([start, end], src, dst)
            if round(a, 2) >= round(b, 2):
                raise ValueError("Overlapping times")
            return f"{a:.2f}–{b:.2f} 秒"

        text = re.sub(r"⟦WX([0-9.]+)\|([0-9.]+)⟧", marker, timeline)
        if "⟦WX" in text:
            raise ValueError("Incomplete marker")
        return dict(
            audio,
            waveform=torch.as_tensor(
                y.T.copy(), device=wav.device, dtype=wav.dtype
            ).unsqueeze(0),
        ), text


NODE_CLASS_MAPPINGS = {"PPCSpeechAdaptiveClock": PPCSpeechAdaptiveClock}
