import numpy as np


def _change(a, b):
    delta = np.abs(a - b).mean(axis=-1)
    # Local patches catch a face or prop moving against a stable background.
    rows = np.array_split(delta, min(8, delta.shape[0]), axis=0)
    patches = [col.mean() for row in rows for col in np.array_split(row, min(8, row.shape[1]), axis=1)]
    return np.array([delta.mean(), np.percentile(patches, 95)])


def select_quiet_window(frames, waveform, sample_rate, fps, count, reference_frame, ambient_rms):
    """Inputs are normalized RGB frames and full-scale audio. Return one paired native interval."""
    history = np.asarray(reference_frame, dtype=np.float32)
    if history.ndim == 3:
        history = history[None]
    recent = history[-8:]
    motion = [_change(a, b) for a, b in zip(recent[:-1], recent[1:])]
    baseline = np.median(motion, axis=0) if motion else np.zeros(2)
    limit = np.clip(2.5 * baseline, np.array([2., 5.]) / 255, np.array([5., 14.]) / 255)
    cap = min(0.025, max(ambient_rms * 4, 0.012))
    block = max(1, round(sample_rate * 0.025))
    options = []
    for start in range(len(frames) - count + 1):
        lo, hi = round(start * sample_rate / fps), round((start + count) * sample_rate / fps)
        if not lo < hi <= len(waveform):
            continue
        audio = waveform[lo:hi]
        if not all(np.sqrt(np.mean(audio[i:i+block]**2)) <= cap for i in range(0, len(audio), block)):
            continue
        seam = _change(recent[-1], frames[start])
        if not np.all(seam <= limit):
            continue
        segment = frames[start:start+count]
        if all(np.all(_change(a, b) <= limit) for a, b in zip(segment[:-1], segment[1:])):
            options.append((float(np.max(seam / limit)), start))
    if not options:
        raise ValueError("No quiet, visually continuous native tail; retain source audio/video for review")
    return min(options)[1]
