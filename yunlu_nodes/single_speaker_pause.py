"""Single-shot, single-speaker pause correction. All coordinates are in image pixels."""

import numpy as np


def envelope(wave, sr, fps, count):
    """Detect internal speech breaks from 10 ms RMS windows in the original audio."""
    audio = np.asarray(wave, dtype=np.float32).reshape(-1, wave.shape[-1])
    hop = round(sr * 0.01)
    bins = audio.shape[-1] // hop
    gain = np.zeros(count)
    if not bins:
        return gain
    energy = np.mean(
        audio[:, : bins * hop].reshape(len(audio), bins, hop) ** 2, axis=(0, 2)
    )
    quiet = energy < 10 ** (-42 / 10)
    edges = np.diff(np.r_[0, quiet.astype(int), 0])
    time = (np.arange(count) + 0.5) / fps
    for i, j in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if j - i < 18 or i < 30 or j > bins - 15:
            continue
        if min(energy[i - 10 : i].max(), energy[j : j + 10].max()) < 1e-4:
            continue
        a, b = i * hop / sr, j * hop / sr
        ramp = min(0.265, (b - a) * 0.50)
        x = np.clip(np.minimum(time - a, b - time) / ramp, 0, 1)
        gain = np.maximum(
            gain, (0.65 * x + 0.35 * x * x * (3 - 2 * x)) * min(1, (b - a) / 0.33)
        )
    return gain


def pose(p):
    if p is None:
        return
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 468 or not np.isfinite(p).all():
        return
    eye = p[263] - p[33]
    size = np.linalg.norm(eye)
    if size < 48:
        return
    u = eye / size
    if u[0] < 0.82:
        return
    v = np.array([-u[1], u[0]])
    axes = np.stack([u, v])
    origin = (p[61] + p[291]) * 0.5
    yaw, pitch = axes @ (p[1] - origin) / size
    width = (p[291] - p[61]) @ u / size
    if abs(yaw) > 0.22 or width < 0.25 or width > 0.77:
        return
    gap = (p[14] - p[13]) @ v / size / width
    return origin, axes, size, np.array([yaw, pitch, width]), gap


def pairs(points, levels):
    """Pick one naturally closed mouth per pause, never across a track break."""
    poses = [pose(p) for p in points]
    closed = [
        i
        for i, z in enumerate(poses)
        if z
        and -0.02 < z[-1] < 0.022
        and not levels[i]
        and (points[i][17] - points[i][0]) @ z[1][1] < z[2] * z[3][2] * 0.51
    ]
    tracks = np.zeros(len(points), int)
    for k in range(1, len(poses)):
        left, right = poses[k - 1 : k + 1]
        boundary = (
            not left
            or not right
            or np.linalg.norm(left[0] - right[0]) > 0.35 * left[2]
            or abs(right[2] / left[2] - 1) > 0.18
        )
        tracks[k] = tracks[k - 1] + int(boundary)
    out = {}
    if not closed:
        return out
    edges = np.diff(np.r_[0, (levels > 0).astype(int), 0])
    for i, j in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        block = poses[i:j]
        if not all(block) or np.median([z[-1] for z in block]) < 0.075:
            continue
        a = np.median([z[3] for z in block], axis=0)

        def cost(t, a=a, i=i, j=j):
            b = poses[t]
            return (
                np.linalg.norm((b[3] - a) * [2.5, 1, 0.55])
                + 0.00012 * abs(t - (i + j) / 2)
                + (1 + 3 * (b[2] > 140)) * abs(b[-1])
                + max(0, 0.54 - b[3][2]) * 2 * (b[2] > 140)
            )

        eligible = [t for t in closed if tracks[t] == tracks[i]]
        if not eligible or tracks[i] != tracks[j - 1]:
            continue
        best = min(eligible, key=cost)
        if cost(best) > 0.27:
            continue
        for k in range(i, j):
            out[k] = best
    return out


def transfer(img, p, src, d, q):
    """Register a same-shot mouth sample in the local eye basis and feather the rim."""
    c, r, s, z, _ = pose(p)
    o, b, t, zz, _ = pose(d)
    h, w = img.shape[:2]
    x0, y0 = np.floor(c - s * 0.5).astype(int)
    x1, y1 = np.ceil(c + s * 0.5).astype(int)
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    xy = (np.stack((xx, yy), -1) - c) @ r.T / s
    x, y = xy.transpose(2, 0, 1)
    scale = np.clip(z[2] / zz[2], 0.90, 1.10)
    uv = (xy / [scale, 1.0]) @ b * t + o
    tx, ty = uv.transpose(2, 0, 1)
    radius = np.hypot(x / (max(z[2], zz[2]) * 0.53), y / 0.198)
    mask = np.clip((1.45 - radius) / 0.58, 0, 1)
    if np.any((mask > 0) & ((tx < 0) | (ty < 0) | (tx >= w - 1) | (ty >= h - 1))):
        return
    tx = np.clip(tx, 0, w - 1.01)
    ty = np.clip(ty, 0, h - 1.01)
    i = tx.astype(int)
    j = ty.astype(int)
    fx = (tx - i)[..., None]
    fy = (ty - j)[..., None]
    tile = (1 - fy) * ((1 - fx) * src[j, i] + fx * src[j, i + 1]) + fy * (
        (1 - fx) * src[j + 1, i] + fx * src[j + 1, i + 1]
    )
    reg = (slice(y0, y1), slice(x0, x1))
    original = img[reg]
    # Move inner lips progressively before blending to a relaxed expression.
    if 0 < q < 1:
        moved = patch(img, p, 0.77 * q)
        if moved:
            rr, part = moved
            frame = img.copy()
            frame[rr] = part
            original = frame[reg]
    rim = (radius > 1.05) & (radius < 1.28)
    if not rim.any():
        return
    color = np.clip(np.median((original - tile)[rim], axis=0), -0.045, 0.045)
    alpha = q**1.55 * (mask * mask * (3 - 2 * mask))[..., None]
    return reg, np.clip(original + alpha * (tile + color - original), 0, 1)


class PPCSingleSpeakerPauseContact:
    """For one continuous take with one speaker. Pass all detected faces, no fallback."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "audio": ("AUDIO",),
                "face_landmarks": ("FACE_LANDMARKS",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
            },
            "optional": {
                "pause_only": ("BOOLEAN", {"default": False}),
                "measured_hold_v1": ("BOOLEAN", {"default": False}),
                "window": ("INT", {"forceInput": True}),
                "queue": ("STRING", {"forceInput": True}),
                "plan": ("STRING", {"forceInput": True}),
                "authored": ("STRING", {"forceInput": True}),
            },
        }

    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "modified_frames")
    CATEGORY = "PPC/Video"

    def apply(self, images, audio, face_landmarks, fps, pause_only=False,
              measured_hold_v1=False, window=None, queue=None, plan=None, authored=None):
        if measured_hold_v1 is True:
            if pause_only or fps != 24:
                return images, 0
            from .measured_hold import protect
            return protect(images, audio, face_landmarks, window, queue, plan, authored)
        return self._original(images, audio, face_landmarks, fps, pause_only)

    def _original(self, images, audio, face_landmarks, fps, pause_only):
        import torch

        n, h, w, c = images.shape
        frames = face_landmarks["frames"]
        if len(frames) != n or tuple(face_landmarks["image_size"]) != (h, w):
            raise ValueError("Landmarks and image batch differ")
        if (
            n < 5
            or not np.isfinite(fps)
            or fps <= 0
            or c != 3
            or any(len(f) > 1 for f in frames)
        ):
            return images, 0
        sr = int(audio["sample_rate"])
        wave = audio["waveform"]
        if (
            wave.shape[0] != 1
            or sr < 8000
            or abs(wave.shape[-1] / sr - n / fps) > 2 / fps
        ):
            return images, 0
        samples = wave.detach().float().cpu().numpy()
        if not np.isfinite(samples).all():
            return images, 0
        levels = envelope(samples, sr, fps, n)
        points = [
            np.asarray(f[0]["landmarks_xy"], dtype=np.float32) if f else None
            for f in frames
        ]
        if pause_only:
            return _quiet_frames(images, points, levels, fps)
        levels = motion_levels(points, levels, fps)
        links = pairs(points, levels)
        if not links:
            return images, 0
        # Reject scene changes even when both subjects occupy a similar position.
        thumb = (
            images[:, :: max(1, h // 24), :: max(1, w // 24), :]
            .detach()
            .float()
            .cpu()
            .numpy()
        )
        if (
            np.max(np.mean(np.abs(np.diff(thumb, axis=0)), axis=(1, 2, 3)), initial=0)
            > 0.30
        ):
            return images, 0
        actual = np.array(
            [level if k in links else 0 for k, level in enumerate(levels)]
        )
        adjustments = plan(points, actual)

        edited = None
        changed = 0

        def rgb(k):
            return images[k].detach().float().cpu().numpy()

        edges = np.diff(np.r_[0, (levels > 0).astype(int), 0])
        for i, j in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if i not in links:
                continue
            t = links[i]
            source = rgb(t)
            tiles = []
            for k in range(i, j):
                result = transfer(rgb(k), points[k], source, points[t], levels[k])
                if result is None:
                    break
                tiles.append(result)
            if len(tiles) != j - i:
                return images, 0
            if edited is None:
                edited = images.clone()
            for k, (region, tile) in enumerate(tiles, i):
                edited[k][region] = torch.as_tensor(
                    tile, device=images.device, dtype=images.dtype
                )
                changed += 1
        # All corrections use pre-filter frames, never feed output back into the filter.
        if adjustments:
            if edited is None:
                return images, 0
            frames = {}
            for k, entry in adjustments.items():
                for t in list(frames):
                    if t < k - 2:
                        del frames[t]
                for t in range(k - 2, k + 3):
                    if t not in frames:
                        frames[t] = (
                            edited[t].detach().float().cpu().numpy().copy() * 255
                        )
                result = stabilize(k, points, frames, entry)
                if result:
                    reg, tile = result
                    if k not in links:
                        changed += 1
                    edited[k][reg] = torch.as_tensor(
                        tile / 255.0, device=images.device, dtype=images.dtype
                    )
        return (edited if changed else images), changed


NODE_CLASS_MAPPINGS = {"PPCSingleSpeakerPauseContact": PPCSingleSpeakerPauseContact}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PPCSingleSpeakerPauseContact": "PPC Single Speaker Pause Contact"
}


def patch(image, xy, gain, *, gentle=False):
    if gain <= 0:
        return
    h, w = image.shape[:2]
    points = np.asarray(xy, dtype=float)
    if (
        points.ndim != 2
        or len(points) < 468
        or points.shape[1] != 2
        or not np.isfinite(points).all()
    ):
        return
    u = points[291] - points[61]
    span = np.linalg.norm(u)
    if span < 24 or span > w * 0.5:
        return
    u /= span
    v = np.array([-u[1], u[0]])
    center = (points[13] + points[14]) / 2
    if abs((points[1] - center) @ u) > 0.43 * span or abs(u[1]) > 0.55 or u[0] < 0:
        return
    gap = (points[14] - points[13]) @ v
    if gap < 1 or gap > span * 0.55:
        return
    top = points[[78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]] - center
    bot = points[[78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]] - center
    top = top[np.argsort(top @ u)]
    bot = bot[np.argsort(bot @ u)]
    left, y0 = np.floor(center - span * 0.75).astype(int)
    right, y1 = np.ceil(center + span * 0.75).astype(int)
    if min(left, y0) < 1 or right >= w - 1 or y1 >= h - 1:
        return
    yy, xx = np.mgrid[y0:y1, left:right]
    x = (xx - center[0]) * u[0] + (yy - center[1]) * u[1]
    y = (xx - center[0]) * v[0] + (yy - center[1]) * v[1]
    a = np.interp(x, top @ u, top @ v)
    b = np.interp(x, bot @ u, bot @ v)
    mid = 0.60 * a + 0.40 * b
    side = np.where(y < mid, a - mid, b - mid)
    width = np.abs(side)
    dist = np.abs(y - mid)
    close = gain * np.maximum(width + 0.45, 0)
    transition = np.clip((dist - width + close) / (0.37 * span), 0, 1)
    delta = (
        np.sign(side)
        * close
        * np.minimum(1, dist / np.maximum(width - close, 0.45))
        * (1 - transition**2 * (3 - 2 * transition))
    )
    fade = (
        np.clip(1 - (x / (span * 0.72)) ** 2, 0, 1) ** 2
        * np.clip(1 - (y / (span * 0.52)) ** 2, 0, 1) ** 2
    )
    widen = -x * (0.05 if gentle else 0.26) * gain * fade
    delta += gain * (y - mid) * (0.10 if gentle else 0.36) * fade
    sx = xx + delta * v[0] + widen * u[0]
    sy = yy + delta * v[1] + widen * u[1]
    sx = np.clip(sx, 0, w - 1.01)
    sy = np.clip(sy, 0, h - 1.01)
    i = sx.astype(int)
    j = sy.astype(int)
    fx = (sx - i)[..., None]
    fy = (sy - j)[..., None]
    tile = (1 - fy) * ((1 - fx) * image[j, i] + fx * image[j, i + 1]) + fy * (
        (1 - fx) * image[j + 1, i] + fx * image[j + 1, i + 1]
    )
    return (slice(y0, y1), slice(left, right)), tile


def motion_levels(points, levels, fps):
    """Settle on closure, start releasing earlier for a wide next vowel."""
    y = levels.copy()
    edges = np.diff(np.r_[0, (levels > 0).astype(int), 0])
    for i, j in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        shapes = [pose(p) for p in points[i:j]]
        if not all(shapes) or (j - i) / fps < 0.32:
            continue
        gaps = np.array([max(0, s[-1]) for s in shapes])
        strength = np.clip((np.percentile(gaps, 80) - 0.17) / 0.13, 0, 1) * np.clip(
            ((j - i) / fps - 0.4) / 0.18, 0, 1
        )
        # Constant-rate shoulder avoids switching from a closed donor in one frame.
        for k in range(i, j):
            half = min((j - i) * 0.5, fps * 0.33)
            f = 1 - min(1, (min(k - i, j - 1 - k) + 0.5) / max(half, 1))
            smooth = (1 - f) ** 1.18
            y[k] = (1 - strength) * y[k] + strength * min(1, smooth * 1.15)
    return y


def plan(points, levels):
    pp = [pose(p) for p in points]
    gap = np.array([max(0, z[-1]) if z else 0 for z in pp])
    gap *= 1 - np.clip(1.20 * levels, 0, 1)
    # Equal lookahead and lookbehind so no shift of the phoneme centre.
    radius = 2
    kernel = np.array([0.11, 0.235, 0.31, 0.235, 0.11])
    out = {}
    for k in range(radius, len(points) - radius):
        window = slice(k - radius, k + radius + 1)
        local = pp[window]
        if not all(local):
            continue
        origin, _axes, size, z, _ = pp[k]
        if any(
            np.linalg.norm(a - origin) > 0.40 * size
            or abs(s / size - 1) > 0.15
            or np.linalg.norm(b[:2] - z[:2]) > 0.18
            for a, _, s, b, _ in local
        ):
            continue
        g = gap[window]
        jump = np.abs(np.diff(g))
        strength = np.clip(
            (max(jump * np.array([0.62, 1, 1, 0.62])) - 0.085) / 0.077, 0, 1
        )
        if np.any(levels[window] > 0) and np.ptp(levels[window]) > 0.15:
            strength = max(0.86, strength)
        # Gradually engage even before/after a sudden closure, leaving stable speech alone.
        section = gap[max(0, k - 4) : k + 5]
        t = np.arange(len(section) - 1) + max(0, k - 4) + 0.5
        support = np.clip((4.5 - abs(t - k)) / 2.5, 0, 1)
        strength = max(
            strength,
            float(
                max(support * np.clip((abs(np.diff(section)) - 0.071) / 0.079, 0, 1))
            ),
        )
        if strength < 0.03:
            continue
        coeff = kernel * strength
        coeff[2] += 1 - strength
        out[k] = (coeff, g)
    return out


def bilinear(im, loc):
    h, w = im.shape[:2]
    x, y = loc.transpose(2, 0, 1)
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    i = x.astype(int)
    j = y.astype(int)
    a = (x - i)[..., None]
    b = (y - j)[..., None]
    return (1 - b) * ((1 - a) * im[j, i] + a * im[j, i + 1]) + b * (
        (1 - a) * im[j + 1, i] + a * im[j + 1, i + 1]
    )


def stabilize(k, points, frames, entry):
    """Smooth high-velocity lip changes with motion-compensated neighbour samples."""
    coeff, g = entry
    a, r, size, z, _ = pose(points[k])
    h, w = frames[k].shape[:2]
    x0, y0 = np.floor(a - size * 0.5).astype(int)
    x1, y1 = np.ceil(a + size * 0.5).astype(int)
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    xy = (np.stack((xx, yy), -1) - a) @ r.T / size
    x, y = xy.transpose(2, 0, 1)
    dist = np.hypot(x / (z[2] * 0.56), y / 0.188)
    mask = np.clip((1.33 - dist) / 0.5, 0, 1)
    alpha = (mask**2 * (3 - 2 * mask))[..., None]
    reg = (slice(y0, y1), slice(x0, x1))
    base = frames[k][reg].astype(float)
    blended = np.zeros_like(base)
    goal = g @ coeff
    for j, v in enumerate(coeff):
        t = k + j - 2
        c, b, s, zz, _ = pose(points[t])
        # Align pose and part of the corner motion, preserve the trajectory.
        uv = xy.copy()
        uv[..., 0] *= np.clip(1 + 0.51 * (zz[2] / z[2] - 1), 0.93, 1.07)
        amount = np.clip((g[j] - goal) * 0.48 * zz[2], -0.055, 0.055)
        uv[..., 1] += (
            amount
            * np.tanh(y / max(0.024, goal * 0.24))
            * np.clip(1 - (x / (z[2] * 0.55)) ** 2, 0, 1)
            * np.clip(1 - (y / 0.2) ** 2, 0, 1)
        )
        aligned = bilinear(frames[t], uv @ b * s + c)
        blended += aligned * v
    return reg, np.clip(base + alpha * (blended - base), 0, 255)


def pause_plan(points, levels):
    # Restrict both reads and writes to a contiguous quiet interval.
    pp = [pose(p) for p in points]
    out = {}
    for k in range(2, len(pp)-2):
        window = slice(k-2,k+3)
        if not np.all(levels[window] > 0):
            continue
        local = pp[window]
        if not all(local):
            continue
        origin, _, size, z, _ = pp[k]
        if any(np.linalg.norm(a-origin) > .35*size or abs(s/size-1) > .15 or
               np.linalg.norm(b[:2]-z[:2]) > .18 for a,_,s,b,_ in local):
            continue
        gaps = np.maximum(0, [p[-1] for p in local])
        # A transient reverses within the pause. Leave smooth openings and
        # anticipatory motion alone, including the first and last two frames.
        dl = gaps[2] - gaps[:2].mean()
        dr = gaps[2] - gaps[3:].mean()
        if dl*dr <= 0:
            continue
        excursion = min(abs(dl),abs(dr))
        if excursion <= .045:
            continue
        weight = min(.76,(excursion-.045)*9)
        coeff = np.array([.15,.35,0,.35,.15])*weight
        coeff[2] = 1-weight
        out[k] = coeff,gaps
    return out

def early_open(points, levels, fps):
    # Only intervene when the mouth opens early and stays wide during a long break.
    gains = {}
    edges = np.diff(np.r_[0,(levels>0).astype(int),0])
    for i,j in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
        if j-i < max(9, round(.47*fps)):
            continue
        seq = [pose(p) for p in points[i:j]]
        if not all(seq):continue
        if any(np.linalg.norm(a[0]-b[0])>.30*a[2] or abs(b[2]/a[2]-1)>.12 or
               np.linalg.norm(b[3][:2]-a[3][:2])>.11 for a,b in zip(seq,seq[1:])):
            continue
        gaps=np.array([z[-1] for z in seq])
        if min(gaps)<.018 or np.median(gaps[len(gaps)//2:-1])<.195:continue
        if max(np.diff(gaps))<.035:continue
        if np.max(gaps)-min(gaps[:len(gaps)//2])<.085:continue
        for k in range(i+1,j-1):
            u=(k-i)/(j-i-1)
            gains[k]=.74*np.sin(np.pi*u)**2
    return gains



def _quiet_frames(images, points, levels, fps):
    import torch

    n, h, w, _ = images.shape
    # Reject scene changes even when both subjects occupy a similar position.
    thumb = (
        images[:, :: max(1, h // 24), :: max(1, w // 24), :]
        .detach()
        .float()
        .cpu()
        .numpy()
    )
    if (
        np.max(np.mean(np.abs(np.diff(thumb, axis=0)), axis=(1, 2, 3)), initial=0)
        > 0.30
    ):
        return images, 0

    adjustments = pause_plan(points, levels)
    gains = early_open(points, levels, fps)
    if not adjustments and not gains:
        return images, 0
    result = images.clone()
    changed = 0
    for k, entry in adjustments.items():
        frames = {t:images[t].detach().float().cpu().numpy()*255 for t in range(k-2,k+3)}
        correction = stabilize(k,points,frames,entry)
        if correction is not None:
            reg,tile = correction
            result[k][reg] = torch.as_tensor(tile/255, device=images.device, dtype=images.dtype)
            changed += 1
    for k,gain in gains.items():
        tile=patch(result[k].detach().float().cpu().numpy(),points[k],gain,gentle=True)
        if tile is not None:
            reg,region=tile
            result[k][reg]=torch.as_tensor(region,device=images.device,dtype=images.dtype)
            if k not in adjustments:changed+=1
    return (result if changed else images), changed
