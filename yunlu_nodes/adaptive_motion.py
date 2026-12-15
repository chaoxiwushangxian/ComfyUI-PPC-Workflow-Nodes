"""Opt-in, bounded recovery after a rejected hand-only opening retime."""
import cv2
import numpy as np
import torch

from .motion import local_error, mae, pair


def recover(images, n, reason):
    if not isinstance(reason, dict) or 'local_error' not in reason:
        return None, reason
    if n not in (2, 3) or len(images) < 30 or images.ndim != 4 or images.shape[-1] != 3:
        return None, reason
    height, width = images.shape[1:3]
    if min(height, width) < 96 or height * width > 1280 * 720:
        return None, reason
    clip = images[n:25].detach().cpu().float()
    if not torch.isfinite(clip).all() or clip.max() > 1 or clip.min() < 0:
        return None, reason
    v = clip.mul(255).round().byte().numpy()
    delta = [mae(a, b) for a, b in zip(v, v[1:])]
    median = np.median(delta)
    if min(delta) < 1 or max(delta) > min(30, 3 * median):
        return None, reason
    # Avoid dissolves and exposure ramps. Reject localized cuts even if
    # global changes are small compared with movement elsewhere.
    means = np.array([x.mean() for x in v])
    if abs(means[-1] - means[0]) > 15 and abs(np.sign(np.diff(means)).mean()) > .8:
        return None, reason
    reduced = [cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA) for x in v]
    peaks = [float(cv2.blur(cv2.absdiff(a, b), (8, 8)).max())
             for a, b in zip(reduced, reduced[1:])]
    if max(peaks) > max(75, np.median(peaks) * 3):
        return None, reason

    tested = {}
    extra = {}

    def valid(j):
        if j not in tested:
            a, b, c = v[j-1:j+2]
            est = pair(a, c)(.5)
            peak = local_error(est, b)
            baseline = min(mae(a, b), mae(b, c), mae(cv2.addWeighted(a, .5, c, .5, 0), b))
            tested[j] = peak if peak <= 96 and mae(est, b) <= min(12, baseline * .96) else None
        return tested[j] is not None

    # Use separated intervals and cap optical-flow work even on rejection.
    for j in sorted(range(1, len(v)-2), key=lambda j: abs(delta[j] - median * .85)):
        if len(extra) == n or len(tested) >= 14:
            break
        if any(abs(k-j) < 2 for k in extra) or not .45 * median <= delta[j] <= 1.4 * median:
            continue
        if not valid(j) or not valid(j+1):
            continue
        mid = pair(v[j], v[j+1])(.5)
        if all(.2 * median <= mae(x, mid) <= 1.6 * median for x in v[j:j+2]):
            extra[j] = mid
    if len(extra) != n:
        return None, reason
    # Never requantize the retained source frames. Rejoin at the first
    # unchanged index, keeping the rest of the shot bit-exact.
    out = []
    for j in range(max(extra)+1):
        out.append(images[j+n])
        if j in extra:
            out.append(torch.from_numpy(extra[j]).to(images).div_(255))
    frames = torch.stack(out)
    if not _pin_onset(frames, images, v, n):
        return None, reason
    return frames, dict(fallback=reason, pairs=sorted(extra),
                                  peak=max(max(tested[j], tested[j+1]) for j in extra))


def _pin_onset(out, images, v, n):
    """Protect an early, stationary outlined lower caption on a quiet background."""
    h, w = v.shape[1:3]
    top = int(.65*h)
    band = slice(top, int(.95*h))
    radius = max(1, round(w / 336))
    kernel = np.ones((2*radius+1,)*2, np.uint8)

    def marks(frame):
        a = cv2.cvtColor(frame[band], cv2.COLOR_RGB2GRAY)
        return (a > 190) & (cv2.erode(a, kernel) < 65)

    masks = np.stack([marks(x) for x in v])
    area = max(24, h*w*.00045)
    count = masks.sum((1, 2))
    if count.max() < area:
        return True
    strong = count >= area
    start = int(np.argmax(strong))
    if start > 3 or not strong[start:].all():
        return False
    y, x = np.where(masks[:7].sum(0) >= 4)
    if len(x) < area or np.ptp(x) < .12*w or np.ptp(y) > .09*h:
        return False
    if not start:
        return True
    # Use only clean frames for the caption band. Never paste any pixels
    # from the rejected reference. Reject motion around the patch boundary.
    pad = 6 * radius
    x0, x1 = int(x.min())-pad, int(x.max())+pad+1
    y0, y1 = int(y.min())+top-pad, int(y.max())+top+pad+1
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h or n+start > len(out):
        return False
    roi = np.s_[y0:y1, x0:x1]
    ramp = np.ones((y1-y0, x1-x0), np.uint8)
    ramp[[0, -1], :] = ramp[:, [0, -1]] = 0
    distance = cv2.distanceTransform(ramp, cv2.DIST_L1, 3)
    alpha = torch.from_numpy(np.minimum(distance/(pad*.65), 1)).to(images)[..., None]
    for j in range(1, n+start):
        dest = out[j][roi]
        src = images[max(j, n)][roi]
        diff = (dest-src).abs().detach().cpu().float().numpy()
        if float(diff[distance < pad*.5].mean()) > .05:
            return False
        dest.copy_(torch.lerp(dest, src, alpha))
    return True
