"""Optional recovery for a confirmed, silent, fast-to-steady shot."""
import re

import numpy as np
import torch


def try_late_motion(images, count, fallback, smooth, segment):
    if type(count) is not int or not 1 <= count <= 3 or len(images) - count < 12:
        return fallback
    if segment.get("visual_only") is not True or any(
        segment.get(k) for k in (
            "text", "guide_enabled", "speaker_units", "authored_shot_windows",
            "first_frame_enabled", "continuation", "action_provenance", "source_blocks",
            "carry_image", "raw_passthrough", "last_frame_enabled",
        )
    ):
        return fallback
    prompt = segment.get("prompt")
    if not isinstance(prompt, str) or prompt.count("[Shot 1]") != 1:
        return fallback
    body = prompt.split("[Shot 1]")[1].split("Follow the chosen total duration,")[0]
    if not body.strip() or re.search(
        r"(?i)\b(?:paus\w*|hold\w*|still|freez\w*|frozen|stop\w*|wait\w*|linger\w*|"
        r"motionless|beat\w*|sync\w*|timed|at \d|cut|transition|narrat\w*|voice[- ]?over)\b|[\u4e00-\u9fff]",
        body,
    ):
        return fallback
    clean = images[count:]
    h, w = clean.shape[1:3]
    if min(h, w) < 96 or h * w > 2200000 or not images.is_floating_point():
        return fallback
    try:
        import cv2 as cv
    except (ImportError, OSError):
        return fallback
    # Bound the transfer and leave the last three frames untouched for the next shot.
    step = max(1, max(h, w) // 448)
    frames = clean[:-3][:36, ::step, ::step].detach().float().cpu().numpy()
    if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 1:
        return fallback
    try:
        small = np.stack([
            cv.resize(f, (128, 224), interpolation=cv.INTER_AREA) for f in frames
        ]) * 255
    except cv.error:
        return fallback
    cells = small.reshape(len(small), 8, 28, 8, 16, 3)
    textured = cells.std((2, 4)).mean(-1) > 10
    diff = np.abs(np.diff(cells, axis=0)).mean((2, 4, 5))
    speed = diff.mean((1, 2))
    if speed[:5].max() < 22:
        return fallback
    run = 0
    span = 5 * count
    for j, value in enumerate(speed):
        # Require spatially distributed textured agreements across every transition.
        q = (diff[j] < 14) & textured[j] & textured[j + 1]
        if value > 46 or q.sum() < 8 or min(q.any(0).sum(), q.any(1).sum()) < 4:
            return fallback
        run = run + 1 if value < 17 else 0
        if run < span:
            continue
        start = j + 1 - span
        if start <= 0:
            return fallback
        # The existing smoother discards count leading frames, preserving the valid ones.
        tail = smooth(images[start:start + span + count + 1], count, None)
        if tail is None:
            return fallback
        return torch.cat([clean[:start], tail, clean[j + 2:]])
    return fallback
