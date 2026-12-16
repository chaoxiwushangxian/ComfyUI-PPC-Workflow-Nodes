"""Patch one short transient in an explicitly stationary, isolated ambience track."""

import re

import numpy as np


def eligible_tail(script):
    # In addition to the parent node's script gate, reject unrecognized tail actions.
    visible = re.sub(r"<d>.*?</d>", "", script, flags=re.S | re.I)
    # Global directions can override a generic room-tone field. Ignore spoken
    # words and reference IDs, but preserve explicit soundtrack instructions.
    directions = re.sub(r"<audio\s+\d+>", "", visible, flags=re.I)
    if re.search(
        r"\b(?:original|location|live|source|production|direct|sync|ambient|background)"
        r"[\s_-]+(?:tracks?|recordings?|audio|ambience|vocals?|effects?|mix)\b"
        r"|\b(?:bgm|ost|soundtrack|doorbells?|jingles?|percussive|percussion|beats?|"
        r"thud\w*|clang\w*|pop(?:s|ped|ping)?|bang\w*|snap\w*|swoosh\w*|"
        r"bump\w*|clunk\w*|clink\w*|bleep\w*|ding\w*|rattl\w*|toll\w*)\b"
        r"|声|原音|配乐|鼓点|画外音|旁白|伴奏|音轨|音频|混音|叮|砰|咚",
        directions,
        flags=re.I,
    ):
        return False
    if re.search(
        r"(?i)\b(?:heard|audible|tapping|knocking|clicking|ticking|rustling|banging|popping|rumble|hiss|rubbing|clinking|ping|distant|background voices|vocal|singing|chimes?)\b|响声|敲|环境声|摩擦|脚步|铃声",
        visible,
    ):
        return False
    tail = (
        visible.lower()
        .partition("[shot 2]")[2]
        .partition("overall_soundscape:")[0]
        .strip()
    )
    return bool(
        re.fullmatch(
            r"(?:hold for [234] seconds\.\s*)?close[- ]up of the same [a-z][a-z -]{0,72} matching "
            r"<picture [1-9]> from the same angle\.\s*(?:its [a-z][a-z -]{0,36} remains on the same side\.\s*)?"
            r"no dialogue\.",
            tail,
        )
    )


def repair(x, sr):
    if (
        sr != 32000
        or x.dtype != np.float32
        or x.ndim != 2
        or x.shape[1] != 2
        or not 1.8 * sr <= len(x) <= 4.2 * sr
        or not np.isfinite(x).all()
    ):
        return x, None
    step = sr // 100
    blocks = x[: len(x) // step * step].reshape(-1, step, 2)
    d = 10 * np.log10(1e-12 + np.mean(blocks**2, (1, 2)))
    floor = np.median(d)
    if (
        not -70 < floor < -42
        or d.max() > -18
        or np.percentile(d, 20) < floor - 12
        or d.max() < floor + 9
    ):
        return x, None
    # Require a single, brief, broadband transient within the second shot.
    w = x[: len(x) // 640 * 640].reshape(-1, 640, 2)
    bands = abs(np.fft.rfft(w * np.hanning(640)[None, :, None], axis=1)) ** 2 / 640**2
    peaks = []
    for lo, hi in [(5, 18), (18, 80)]:
        p = 10 * np.log10(1e-12 + bands[:, lo:hi].sum((1, 2)))
        if p.max() - np.median(p) < 14:
            return x, None
        peaks.append(int(p.argmax()) * 2)
    if max(peaks + [int(d.argmax())]) - min(peaks + [int(d.argmax())]) > 10:
        return x, None
    loud = np.flatnonzero(d > floor + 7)
    if loud[-1] - loud[0] > 36 or np.max(np.diff(loud), initial=0) > 6:
        return x, None
    start = int(loud[0]) - 6
    stop = int(loud[-1]) + 10
    size = stop - start
    if start < 4 or stop > len(d) - 4 or size > len(d) // 5:
        return x, None
    # Match level, avoiding the shot boundary and any other peaks.
    detail = 10 * np.log10(1e-12 + bands[:, 18:160].sum((1, 2)))
    ceiling = np.median(detail) + 4
    candidates = []
    for pos in range(7, len(d) - size - 5):
        if pos + size + 4 > start and pos < stop + 4:
            continue
        if np.max(detail[pos // 2 : (pos + size + 1) // 2]) > ceiling:
            continue
        segment = d[pos : pos + size]
        if segment.max() > floor + 5 or segment.min() < floor - 12:
            continue
        score = (
            abs(np.median(segment) - floor)
            + 0.3 * abs(segment[:3].mean() - d[start : start + 3].mean())
            + 0.3 * abs(segment[-3:].mean() - d[stop - 3 : stop].mean())
        )
        candidates.append((score, pos))
    if not candidates:
        return x, None
    pos = min(candidates)[1]
    a, b = start * step, stop * step
    angle = np.full((b - a, 1), np.pi / 2)
    fade = np.linspace(0, np.pi / 2, step * 4)[:, None]
    angle[: len(fade)] = fade
    angle[-len(fade) :] = fade[::-1]
    out = x.copy()
    out[a:b] = x[a:b] * np.cos(angle) + x[pos * step : pos * step + b - a] * np.sin(
        angle
    )
    check = 10 * np.log10(1e-12 + np.mean(out[a:b].reshape(-1, step, 2) ** 2, (1, 2)))
    if (
        check.max() > floor + 6
        or check.min() < floor - 13
        or abs(np.median(check) - floor) > 2
    ):
        return x, None
    return out, (a, b, pos * step)
