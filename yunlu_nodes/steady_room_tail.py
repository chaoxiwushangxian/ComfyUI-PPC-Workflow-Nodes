"""Optional treatment for isolated, stationary ambience before narration is mixed."""

import math
import re

import numpy as np
import torch


def levels(x, sr):
    m = sr // 100
    return 10 * np.log10(
        1e-12
        + np.mean(x[: len(x) // m * m].reshape(-1, m, x.shape[1]) ** 2, axis=(1, 2))
    )


def diffuse(x, sr):

    if (
        sr != 32000
        or x.ndim != 2
        or x.shape[1] != 2
        or x.dtype != np.float32
        or not np.all(np.isfinite(x))
        or not 1.8 <= len(x) / sr <= 4.2
    ):
        return x, "format"
    d = levels(x, sr)
    floor = np.median(d)
    if not -70 < floor < -42 or np.percentile(d, 20) < floor - 12 or d.max() > -18:
        return x, "unsafe"
    if d.max() - floor < 15:
        return x, "steady"
    # Estimate a stationary texture from quiet frames, discard phonetic time ordering.
    block = 4096
    frames = np.lib.stride_tricks.sliding_window_view(x, block, axis=0)[::1024]
    db = 10 * np.log10(1e-12 + np.mean(frames**2, axis=(1, 2)))
    quiet = frames[(db < floor + 4) & (db > floor - 10)]
    if len(quiet) < 10:
        return x, "sparse"
    spectra = np.fft.rfft(quiet * np.hanning(block), axis=-1)
    power = np.mean(abs(spectra) ** 2, axis=(0, 1))
    # Avoid synthesizing a tone from an isolated harmonic.
    if np.max(power) / np.sum(power) > 0.5:
        return x, "tone"
    bins = np.fft.rfftfreq(block, 1 / sr)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    kernel = np.exp(-0.5 * (np.arange(-8, 9) / 2) ** 2)
    drive = np.interp(
        f, bins, np.sqrt(np.convolve(power, kernel / kernel.sum(), mode="same"))
    )
    drive[f < 22] = 0
    rng = np.random.default_rng(135)
    noise = rng.standard_normal((len(x), 2))
    if np.min(np.std(quiet, axis=(0, 2))) < 1e-8:
        return x, "channel"
    rho = float(
        np.clip(
            np.corrcoef(quiet[:, 0].ravel(), quiet[:, 1].ravel())[0, 1], -0.98, 0.98
        )
    )
    if not np.isfinite(rho):
        return x, "channel"
    noise[:, 1] = noise[:, 0] * rho + noise[:, 1] * np.sqrt(1 - rho * rho)
    y = np.fft.irfft(np.fft.rfft(noise, axis=0) * drive[:, None], n=len(x), axis=0)
    y *= 10 ** ((floor - np.median(levels(y, sr))) / 20)
    fade = sr // 40
    ramp = np.linspace(0, np.pi / 2, fade)[:, None]
    for a, b in ((y, x), (y[::-1], x[::-1])):
        a[:fade] = a[:fade] * np.sin(ramp) + b[:fade] * np.cos(ramp)
    new = levels(y, sr)
    if (
        not np.all(np.isfinite(y))
        or abs(np.median(new) - floor) > 1
        or new.max() > floor + 8
    ):
        return x, "reject"
    return y.astype(np.float32), "texture"


def _eligible(script):
    if not isinstance(script, str) or not 0 < len(script) <= 20000:
        return False
    text = script.lower()
    if text.count("<d>") != 1 or text.count("</d>") != 1:
        return False
    if len(re.findall(r"\[shot\s+\d+\]", text)) != 2:
        return False
    if text.count("overall_soundscape:") != 1 or text.count("non_diegetic_music:") != 1:
        return False
    if not re.search(
        r"\boverall_soundscape:\s*(?:soft )?steady room tone\.?\s*non_diegetic_music:\s*n/a\.?\s*\Z",
        text,
    ):
        return False
    if not re.search(
        r"\[shot 1\][^\[]*?off[- ]screen[^\[]*?<d>[^<>]+</d>\s*\[shot 2\]", text
    ):
        return False
    front, tail = text.split("[shot 2]")
    if "no people or hands" not in front or "same angle" not in tail:
        return False
    if not re.search(r"\bno dialogue\.\s*overall_soundscape:", tail):
        return False
    if re.search(
        r"\b(?:slam|clap|rustle|buzz|beep|ring|bark|chirp|crack|clatter|whisper|whistle|rattle|footstep|scrape|applause|laugh|splash|squeak|thump|chatter|breath|shut|creak|drip|open|swish|whoosh|tink|tick|sigh)\w*",
        re.sub(r"<d>[^<>]+</d>", "", text),
    ):
        return False
    visible = re.sub(r"<d>[^<>]+</d>", "", text).partition("overall_soundscape:")[0]
    return not re.search(
        r"\b(?:sfx|foley|audio cues?|taps?|clicks?|clinks?|knocks?|music|sounds?|noise|wind|rain|rustl\w*|speech|live audio|original audio|preserve|footsteps?|hum|bell|fan|drop\w*|impact|chime|ding|pours?|steam|rotates?|turns?|moves?|zoom\w*|tilt\w*|pan|lift\w*|cut to|reaches?|enters?)\b|原声|现场|音效|音乐|拟音|敲击|动作|环境音",
        visible,
    )


class PPCSteadyRoomTail:
    CATEGORY = "PPC/audio"
    FUNCTION = "apply"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ambience": ("AUDIO",),
                "source": ("STRING", {"default": "", "multiline": True}),
                "first_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0}),
                "tail_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0}),
                "isolated_static_branch": ("BOOLEAN", {"default": False}),
                "enabled": ("BOOLEAN", {"default": False}),
            },
            "optional": {"local_transient_only": ("BOOLEAN", {"default": False})},
        }

    def apply(
        self,
        ambience,
        source,
        first_seconds,
        tail_seconds,
        isolated_static_branch=False,
        enabled=False,
        local_transient_only=False,
    ):
        # Caller supplies only an isolated ambient stem from a confirmed static route.
        skip = (ambience, False)
        if (
            enabled is not True
            or isolated_static_branch is not True
            or not _eligible(source)
        ):
            return skip
        if not isinstance(ambience, dict) or ambience.get("sample_rate") != 32000:
            return skip
        if not all(
            type(x) in (int, float) and math.isfinite(x) and 0 < x <= 120
            for x in (first_seconds, tail_seconds)
        ):
            return skip
        wave = ambience.get("waveform")
        if (
            not isinstance(wave, torch.Tensor)
            or wave.ndim != 3
            or tuple(wave.shape[:2]) != (1, 2)
            or wave.dtype != torch.float32
            or wave.layout != torch.strided
        ):
            return skip
        start = round(first_seconds * 32000)
        if (
            abs(wave.shape[-1] - start - round(tail_seconds * 32000)) > 2
            or not 1.8 <= tail_seconds <= 4.2
        ):
            return skip
        x = wave[0, :, start:].detach().cpu().T.contiguous().numpy()
        if local_transient_only is True:
            from .room_transient import eligible_tail, repair

            if not eligible_tail(source):
                return skip
            y, _ = repair(x, 32000)
        else:
            y, _ = diffuse(x, 32000)
        if y is x:
            return skip
        result = wave.clone()
        result[0, :, start:] = torch.from_numpy(y.T.copy()).to(wave.device)
        return {**ambience, "waveform": result}, True


NODE_CLASS_MAPPINGS = {"PPCSteadyRoomTail": PPCSteadyRoomTail}
