import numpy as np


def select_quiet_window(frames, waveform, sample_rate, fps, count, reference_frame, ambient_rms):
    """Select paired native frames and samples after checking level and reference-frame continuity."""
    options = []
    cap = max(ambient_rms * 4, 0.012)
    for start in range(1, len(frames) - count + 1):
        lo, hi = round(start * sample_rate / fps), round((start + count) * sample_rate / fps)
        if hi > len(waveform):
            continue
        audio = waveform[lo:hi]
        block = max(1, round(sample_rate * 0.025))
        peak_rms = max(float(np.sqrt(np.mean(audio[i:i+block]**2))) for i in range(0,len(audio),block))
        motion = float(np.abs(frames[start].astype(np.float32) - reference_frame).mean())
        options.append((peak_rms > cap, max(0, peak_rms-cap), motion, start))
    if not options:
        raise ValueError("No quiet native window long enough; keep the original for review")
    return min(options)[-1]
