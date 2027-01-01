"""Opt-in native Mandarin guidance. All timing is in the current sampler's 40 Hz clock."""

import math
import re


def parse(events, owners, original):
    """Map only explicit tone-marked syllables. Preserve the reference text for independent ASR."""
    from .pause_feedback import _explicit_pause

    if not 3 <= len(owners) <= 9 or owners != [1] * (len(owners) - 1) + [0]:
        raise ValueError("expected contiguous solo phrases followed by a hold")
    if not _explicit_pause(events[-1]) or events[0]["start_frame"] != 0:
        raise ValueError("requires automatic solo speech and explicit final silence")
    parts, i = [], 0
    diacritics = ("āēīōūǖ", "áéíóúǘ", "ǎěǐǒǔǚ", "àèìòùǜ")
    alphabet = "a-zü" + "".join(diacritics)
    for event in events[:-1]:
        (text,) = re.findall(r"<d>\[Chinese\]([^<>]+)</d>", event["local_prompt"])
        items = re.findall(
            r"[\u3400-\u9fff]|[" + alphabet + r"]+|[，。！？、；\s]", text
        )
        if "".join(items) != text:
            raise ValueError("unsupported syllable mapping")
        group = []
        for word in items:
            if re.match(r"[，。！？、；\s]", word):
                continue
            if i >= len(original):
                raise ValueError("reference length")
            tone = 0
            if word != original[i]:
                hits = [j for c in word for j, t in enumerate(diacritics, 1) if c in t]
                if (
                    len(hits) != 1
                    or len(word) > 7
                    or not re.fullmatch("[" + alphabet + "]+", word)
                ):
                    raise ValueError("reference misalignment")
                tone = hits[0]
            group.append(tone)
            i += 1
        if not 3 <= len(group) <= 32:
            raise ValueError("phrase length")
        parts.append(
            (
                event["start_frame"] * 40 / 24,
                event["end_frame_exclusive"] * 40 / 24,
                group,
            )
        )
    if i != len(original) or not re.fullmatch(r"[\u3400-\u9fff]{16,96}", original):
        raise ValueError("requires one character per syllable")
    return parts


def recover(db, wave, reference, raw_text, parts, models, length):
    """One extra paired check after an unconfirmed end. Never override a success."""
    from .pause_feedback import _runs, _normal, _complete_ending
    from scipy.signal import resample_poly

    script, mapping = reference
    sentences = re.findall("[^。！？]+[。！？]", raw_text)
    if len(sentences) < 2 or "".join(sentences) != raw_text:
        return None
    left, right = _normal("".join(sentences[:-1])), _normal(sentences[-1])
    if left + right != script or min(len(left), len(right)) < 16 or right in left:
        return None
    fences = [
        a
        for i, (a, b, tones) in enumerate(parts)
        if sum(len(r[2]) for r in parts[:i]) == len(left)
    ]
    if len(fences) != 1:
        return None
    runs = _runs(db, -37, gap=16)
    if not runs or not 380 <= runs[-1][1] <= 700 or runs[-1][1] - runs[-1][0] < 6:
        return None
    end = runs[-1][1]
    # No unresolved later speech. Keep room for the last phone.
    if end < parts[-1][0] + 6 or any(b > end + 10 for a, b in _runs(db, -42, gap=16)):
        return None
    choices = [
        v[0] - 8
        for u, v in zip(runs, runs[1:])
        if u[1] <= fences[0] <= v[0] + 10 and v[0] - u[1] >= 24
    ]
    if len(choices) != 1 or len(models) != 2 or models[0] is models[1]:
        return None
    samples = resample_poly(wave.detach().cpu().numpy(), 1, 2)
    cut = choices[0] * 400
    for reader in models:

        def read(chunk):
            text = reader.transcribe(
                chunk.copy(),
                language="zh",
                initial_prompt=None,
                temperature=0,
                fp16=False,
                verbose=None,
                condition_on_previous_text=False,
            )["text"]
            return _normal(text).translate(mapping)

        x, y = read(samples[:cut]), read(samples[cut : end * 400 + 3840])
        if y[-7:] != right[-7:] or not all(
            _complete_ending(a, b) for a, b in [(left, x), (right, y), (script, x + y)]
        ):
            return None
    return [(end + 10, length)], [(0, end)]


def match(parts, db, end):
    """Require a quiet boundary at each phrase break. Several runs may form one phrase."""
    from .pause_feedback import _runs

    groups = [[] for _ in parts]
    for a, b in _runs(db, -37, gap=16):
        if b > end or b - a < 5:
            return []
        candidates = [
            i
            for i, (l, r, _) in enumerate(parts)
            if a >= l - 20 and b <= r + 20 and l <= (a + b) / 2 < r
        ]
        if len(candidates) != 1:
            return []
        groups[candidates[0]].append((a, b))
    if not all(groups) or groups[-1][-1][1] != end:
        return []
    return groups


def _periods(mono, lo, hi):
    """Normalized short-time correlation on a 5ms grid. Reject weak or discontinuous voicing."""
    import numpy as np
    from scipy.signal import find_peaks

    y = mono[::4].astype("float64")
    pos = np.arange(max(160, lo // 4), min(hi // 4, len(y) - 160), 40)
    if len(pos) < 4:
        return np.array([]), np.array([])
    x = y[pos[:, None] + np.arange(-160, 160)]
    x = x - x.mean(1, keepdims=True)
    power = np.cumsum(x * x, axis=1)
    ac = np.fft.irfft(abs(np.fft.rfft(x, n=640)) ** 2, n=640)[:, :102]
    delay = np.arange(1, 102)
    corr = ac[:, 1:] / np.sqrt(
        np.maximum(1e-12, power[:, 319 - delay] * (power[:, -1:] - power[:, delay - 1]))
    )
    periods = np.zeros(len(pos))
    for i, row in enumerate(corr):
        peaks = find_peaks(row, height=0.68)[0]
        peaks = peaks[peaks >= 18]
        if power[i, -1] < 0.003 or not len(peaks):
            continue
        k = next(k for k in peaks if row[k] >= max(row[peaks]) - 0.09)
        periods[i] = 4 * (
            k
            + 1
            + np.clip(
                0.5
                * (row[k - 1] - row[k + 1])
                / (2 * row[k] - row[k + 1] - row[k - 1] + 1.0e-12),
                -0.5,
                0.5,
            )
        )
    return pos * 4, periods


def _voice(x, lo, hi, anchor):
    """Use only the contiguous periodic core under the proposed nucleus."""
    import numpy as np

    pos, p = _periods(x, lo, hi)
    if len(p) < 13:
        return
    # Bridge only an isolated low-correlation tick surrounded by consistent periods.
    for j in np.flatnonzero(p[1:-1] == 0) + 1:
        if p[j - 1] > 0 and 0.93 < p[j + 1] / p[j - 1] < 1.07:
            p[j] = 0.5 * (p[j - 1] + p[j + 1])
    k = int(np.argmin(abs(pos - anchor)))
    if not p[k]:
        return
    a = b = k
    while a > 0 and p[a - 1] and 0.87 < p[a - 1] / p[a] < 1.15:
        a -= 1
    while b + 1 < len(p) and p[b + 1] and 0.87 < p[b + 1] / p[b] < 1.15:
        b += 1
    if b - a < 12 or max(p[a : b + 1]) / min(p[a : b + 1]) > 1.75:
        return
    return pos[a : b + 1], p[a : b + 1]


def _pulse_guide(signal, voiced, extra, tone):
    """Pitch-synchronous overlap-add, shared marks for both channels, for an intermediate guide only."""
    import numpy as np

    pos, p = voiced
    a, b = int(pos[0]), int(pos[-1])
    mono = signal.mean(1)
    k = int(pos[len(pos) // 2])
    radius = int(p[len(pos) // 2] * 0.5)
    mid = k - radius + int(np.argmax(abs(mono[k - radius : k + radius])))
    marks = []
    for direction in (1, -1):
        j = mid
        while a - 480 <= j <= b + 480:
            marks.append(j)
            width = float(np.interp(j, pos, p))
            dest = round(j + direction * width)
            tol = round(0.16 * width)
            seg = mono[dest - tol : dest + tol + 1]
            if not len(seg):
                return
            j = dest - tol + int(np.argmax(seg if mono[mid] >= 0 else -seg))
    marks = np.array(sorted(set(marks)))
    if len(marks) < 10:
        return
    first = marks[np.argmin(abs(marks - a))]
    last = marks[np.argmin(abs(marks - b))]
    size = int(last - first)
    if size < 1760 or first < 1200 or last + 1200 >= len(signal):
        return
    src = signal[first:last]
    mix = np.zeros((size + extra, 2), dtype="float64")
    total = np.zeros(len(mix))
    cursor = 0.0
    while cursor < len(mix):
        t = cursor / len(mix)
        source = first + size * t
        center = marks[np.argmin(abs(marks - source))]
        period = np.interp(source, pos, p)
        w = int(round(period * 1.28))
        offset = np.arange(-w, w + 1)
        idx = offset + round(cursor)
        valid = (idx >= 0) & (idx < len(mix))
        window = 0.5 + 0.5 * np.cos(np.pi * offset[valid] / w)
        mix[idx[valid]] += window[:, None] * signal[center + offset[valid]]
        total[idx[valid]] += window
        # Relative pitch contour, never substitute an unrelated voice's absolute F0.
        bend = 0.0
        if tone == 2:
            bend = np.clip((t - 0.48) * 4.5, -1.65, 1.95)
        elif tone == 4:
            bend = np.clip((0.45 - t) * 4, -1.75, 1.45)
        elif tone == 3:
            bend = -1.5 * math.sin(math.pi * t)
        elif tone == 1:
            bend = np.clip(12 * math.log2(period / np.median(p)), -1.0, 1.0)
        cursor += period / 2 ** (bend / 12)
    if np.min(total) < 0.03:
        return
    mix /= total[:, None]
    scale = np.sqrt(np.mean(src**2) / (np.mean(mix**2) + 1.0e-12))
    if not 0.78 < scale < 1.28:
        return
    mix *= scale
    n = min(400, size // 5)
    fade = np.linspace(0, 1, n)[:, None]
    mix[:n] = src[:n] * (1 - fade) + mix[:n] * fade
    mix[-n:] = src[-n:] * fade + mix[-n:] * (1 - fade)
    if abs(mix).max() > max(0.99, abs(src).max() * 1.15):
        return
    return int(first), int(last), mix.astype(signal.dtype)


def guide(source, parts, groups, db, mask):
    """Bounded edits to the INTERNAL guide. The output AV is never supplied to this function."""
    import numpy as np

    if (
        source.ndim != 2
        or source.shape[1] != 2
        or len(source) < 640000
        or not np.isfinite(source).all()
    ):
        raise ValueError("invalid prediction")
    y = source.copy()
    mono = source.mean(1)
    weights = np.zeros(len(mask), np.float32)
    measures = []
    for i, ((left, right, tones), group) in enumerate(zip(parts, groups)):
        a, b = group[-1]
        # A tone index is trusted only when the phrase is a single contiguous run.
        # A final nucleus may be held briefly in a longer gap without shifting the next onset.
        gap = (groups[i + 1][0][0] if i + 1 < len(groups) else right) - b
        tail = (
            gap >= 26 and right - b >= 12 and max(db[b + 2 : b + 9], default=0.0) < -44
        )
        if len(group) == 1 and 4.6 <= (b - a) / len(tones) <= 13:
            targets = [(j, t) for j, t in enumerate(tones) if t]
        else:
            targets = []
        if tail and (not targets or targets[-1][0] != len(tones) - 1):
            targets.append((len(tones) - 1, 0))
        for j, tone in targets:
            hold = tail and j == len(tones) - 1
            stride = (b - a) / len(tones) if len(group) == 1 else 7.0
            stride = max(4.8, min(10.0, stride)) if hold else stride
            center = b - stride * (len(tones) - j - 0.5)
            if not tone:
                center = b - min(stride * 0.5, 3.5)
            l, r = (
                round(max(a, center - stride * 0.46) * 800),
                round(min(b, center + stride * 0.46) * 800),
            )
            voiced = _voice(mono, l, r, round(center * 800))
            if voiced is None and hold and not tone:
                # The last rhyme can end in an unvoiced release. Find its periodic core.
                for back in (4.0, 5.0, 6.0):
                    voiced = _voice(
                        mono,
                        round(max(a, b - 8) * 800),
                        b * 800,
                        round((b - back) * 800),
                    )
                    if voiced is not None:
                        break
            if voiced is None:
                continue
            pos, p = voiced
            if tone == 2 and np.median(p[:3]) / np.median(p[-3:]) > 1.19:
                tone = 0
            extra = min(1920, round(0.38 * (pos[-1] - pos[0]))) if hold else 0
            if not (tone or extra):
                continue
            edit = _pulse_guide(source, voiced, extra, tone)
            if edit is None:
                continue
            x, z, block = edit
            stop = (b + 6) * 800 if extra else z
            s0 = x // 800
            s1 = math.ceil(stop / 800)
            if any(mask[s0:s1]) or any(weights[s0:s1]) or stop > len(y):
                continue
            if extra:
                # Only consume low-energy room tone. Keep the next onset sample-exact.
                if np.max(abs(source[stop - extra - 400 : stop + 400])) > 0.012:
                    continue
                y[z + extra : stop] = source[z : stop - extra]
                fade = np.linspace(0, 1, 400)[:, None]
                y[stop - 400 : stop] = (
                    y[stop - 400 : stop] * (1 - fade) + source[stop - 400 : stop] * fade
                )
            y[x : z + extra] = block
            weights[s0:s1] = 0.78
            weights[s0] = weights[s1 - 1] = 0.35
            measures.append(
                dict(
                    event=i,
                    syllable=j,
                    tone=tone,
                    begin=x / 32000,
                    end=z / 32000,
                    extension_ms=round(extra / 32, 2),
                )
            )
    return y, weights, measures


def install_guide(vae, stereo, prediction, parts, db, end, mask, active):
    import torch
    from scipy.signal import resample_poly

    groups = match(parts, db, end)
    if not groups:
        return dict(state="ambiguous_clock", edits=[])
    y, w, edits = guide(stereo[0].detach().cpu().numpy(), parts, groups, db, mask)
    if not edits:
        return dict(state="no_reliable_nucleus", edits=[])
    rate = int(vae.audio_sample_rate)
    if not 8000 <= rate <= 96000 or rate % 40:
        raise ValueError("invalid guide sample rate")
    # Pad both ends equally so encoder context stays centred. Never touch video samples.
    n = len(mask)
    signal = torch.from_numpy(
        resample_poly(y, rate, 32000, axis=0) if rate != 32000 else y
    )
    step = rate // 40
    if abs(len(signal) - n * step) > step * 3:
        raise ValueError("guide clock mismatch")
    padded = signal.new_zeros((1, (n + 8) * step, 2))
    padded[0, 4 * step : 4 * step + len(signal)] = signal
    result = vae.encode(padded)
    if (
        result.shape[:-1] != prediction.shape[:-1]
        or not n + 6 <= result.shape[-1] <= n + 10
    ):
        raise ValueError("guide VAE mismatch")
    # The first real sample was placed at exactly four latent steps.
    latent = result[..., 4 : 4 + n].detach().clone()
    if latent.shape != prediction.shape or not torch.isfinite(latent).all():
        raise ValueError("invalid guide")
    active["guide"] = (latent, torch.from_numpy(w))
    return dict(state="prepared", edits=edits, ticks=int((w > 0).sum()))
