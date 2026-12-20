"""Optional local motion compensation after a confirmed prefix removal."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


def smooth_prefix(images, count, fallback, *, speaking=False):
    """Preserve accepted frames in order. Only synthesize the removed count."""
    if (
        not isinstance(images, torch.Tensor)
        or images.ndim != 4
        or images.shape[-1] != 3
        or not images.is_floating_point()
        or not 1 <= count <= (2 if speaking else 8)
        or len(images) < count * 3 + 2
    ):
        return fallback
    h, w = images.shape[1:3]
    if min(h, w) < 96 or h * w > 2200000:
        return fallback
    try:
        import cv2 as cv
    except (ImportError, OSError):
        return fallback
    try:
        return _synthesize(cv, images, count, fallback, speaking, h, w)
    except (cv.error, ValueError, FloatingPointError, AttributeError):
        return fallback


def retry_small_motion(images, count, fallback):
    """Only after confirmed silent prefix removal and failed normal smoothing."""
    if (not isinstance(images, torch.Tensor) or images.ndim != 4
            or images.shape[-1] != 3 or not images.is_floating_point()
            or type(count) is not int or not 4 <= count <= 8
            or len(images) < count * 3 + 2):
        return fallback
    h, w = images.shape[1:3]
    if not 240 <= min(h, w) < 480 or max(h, w) > min(h, w)*2:
        return fallback
    try:
        import cv2 as cv
    except (ImportError, OSError):
        return fallback
    try:
        return _synthesize(cv, images, count, fallback, False, h, w, proxy=True)
    except (cv.error, ValueError, FloatingPointError, AttributeError):
        return fallback


def _synthesize(cv, images, count, fallback, speaking, h, w, *, proxy=False):
    clean = images[count:]
    limit = 4 if speaking else min(len(clean), 5 * count + 1)
    # Avoid transferring the full shot to the host.
    step = max(1, round(max(h, w) / (1200 if count > 4 else 600)))
    thumb = clean[:limit, ::step, ::step].detach().float().cpu().numpy()
    if not np.isfinite(thumb).all() or thumb.min() < 0 or thumb.max() > 1:
        return fallback
    small = np.rint(16 + thumb @ np.array([46.56, 156.63, 15.81], np.float32)).astype(
        np.uint8
    )
    motion = np.abs(np.diff(small.astype(np.float32), axis=0)).mean((1, 2))
    if proxy:
        # Stop before black/white transitions. Never retime the far side of a fade.
        level = small.mean((1, 2))
        flat = small.std((1, 2)) < 7
        limiters = np.flatnonzero((level < 32) | (level > 219) | flat)
        if len(limiters):
            motion = motion[:max(0, int(limiters[0]) - 1)]
    edges = np.flatnonzero(motion > 28)
    if len(edges):
        motion = motion[: edges[0]]
    if len(motion) < (3 if speaking else 2 * count - 1):
        return fallback
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)

    if proxy:
        scale = min(2., 600 / min(h,w))
        size = (round(w*scale), round(h*scale))
        proxy_frames = {}

        def enlarged(i):
            if i not in proxy_frames:
                proxy_frames[i] = cv.resize(small[i], size, interpolation=cv.INTER_CUBIC)
            return proxy_frames[i]

    def flow(i, j):
        if cv.absdiff(small[i], small[j]).mean() > 18:
            return None
        v = cv.calcOpticalFlowFarneback(
            enlarged(i) if proxy else small[i], enlarged(j) if proxy else small[j], None, 0.5, 4, 29 if step == 1 else 19, 4, 7, 1.5, 0
        )
        if proxy:
            v = cv.resize(v,(w,h)) * np.array([w/size[0],h/size[1]],np.float32)
        if (
            not np.isfinite(v).all()
            or np.percentile(np.linalg.norm(v[::5, ::5], axis=2), 99) * step
            > min(h, w) * 0.05
        ):
            return None
        return cv.resize(v, (w, h)) * step

    def warp(i, v, t):
        frame = clean[i].detach().float().cpu().numpy()
        if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
            raise ValueError("Invalid source frame")
        return cv.remap(
            frame, grid + t * v, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101
        )

    # Only the auxiliary CPU flow runs off-thread. Keep tensors on their owner thread.
    with ThreadPoolExecutor(max_workers=1) as pool:

        def paired(i, j, u, v):
            if proxy:
                for key in (i, j, u, v):
                    enlarged(key)
            if small[0].size < 100000:
                return flow(i, j), flow(u, v)
            try:
                second = pool.submit(flow, u, v)
            except RuntimeError:
                return flow(i, j), flow(u, v)
            return flow(i, j), second.result()

        return _compose(
            cv, images, count, fallback, speaking, h, w, clean, motion, paired, warp
        )


def _compose(cv, images, count, fallback, speaking, h, w, clean, motion, paired, warp):
    if speaking:
        # Do not shift any of the surviving lip movements.
        v, test = paired(0, 2, 1, 3)
        if v is None or test is None:
            return fallback
        target = clean[0].detach().float().cpu().numpy()

        def error(frame):
            return cv.blur(np.abs(target - frame).mean(axis=2), (29, 29))

        base = error(clean[1].detach().float().cpu().numpy())
        confidence = np.clip(
            4 * (base - error(warp(1, test, 0.5))) / (base + 0.0006), 0, 1
        )
        weights = cv.GaussianBlur(confidence, (21, 21), 5)
        if np.count_nonzero(weights > 0.1) < 0.01 * h * w:
            return fallback
        v *= weights[:, :, None]
        head = np.stack([warp(0, v, i / 2) for i in range(count, 0, -1)])
        if np.array_equal(head[-1], target):
            return fallback
        return torch.cat((torch.from_numpy(head).to(images), clean))

    insert = {}
    attempts = 0
    for i in sorted(range(len(motion)), key=lambda i: motion[i] + 0.035 * i):
        if motion[i] > 17 or any(abs(i - j) < 2 for j in insert):
            continue
        if attempts >= 2 * count:
            return fallback
        attempts += 1
        f, g = paired(i, i + 1, i + 1, i)
        if f is None or g is None:
            continue
        a, b = warp(i, f, -0.5), warp(i + 1, g, -0.5)
        if cv.absdiff(a, b).mean() > 9 / 255:
            continue
        frame = torch.from_numpy((a + b) * 0.5).to(images)
        if any(torch.equal(frame, clean[j]) for j in (i, i + 1)):
            continue
        insert[i] = frame[None]
        if len(insert) == count:
            break
    if len(insert) != count:
        return fallback
    parts = []
    start = 0
    for i in sorted(insert):
        parts.extend((clean[start : i + 1], insert[i]))
        start = i + 1
    return torch.cat([*parts, clean[start:]])
