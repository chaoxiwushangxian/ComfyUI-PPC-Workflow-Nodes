"""Detect an exact return to the preceding shot within a static product view."""
import torch

from .middle import eligible


def prior_echo(images, v, tail, row, script, report):
    if images.numel() * images.element_size() > 512 * 1024 * 1024:
        return images
    if not eligible(row, script, exact_static=True):
        return images
    if any(report.get(k) for k in ("fixed", "conflicts", "middle", "overlay", "veto", "review", "rebound")):
        return images
    if len(images) != len(v) or len(v) != row.get("keep_count") or len(v) < 12:
        return images
    if tail is None or tail.shape != (12, *v.shape[1:]):
        return images
    if not v.is_floating_point() or v.dtype != tail.dtype or v.device != tail.device:
        return images

    # Only one interior excursion from a stationary view, then a return.
    sample = v[:, ::3, ::3, :]
    jumps = (sample.diff(dim=0).abs().mean((1, 2, 3)) > .012).nonzero().flatten().tolist()
    if len(jumps) != 2:
        return images
    a, b = jumps[0] + 1, jumps[1] + 1
    if a < 4 or b > len(v) - 4 or not 1 <= b - a <= 3:
        return images
    context = torch.cat((v[a-3:a], v[b:b+3]))
    d = (context - v[a-1]).abs()
    if not (d.mean() <= .002 and d.max() <= .045):
        return images
    if not torch.isfinite(tail).all() or not torch.isfinite(v[a:b]).all():
        return images
    for x in v[a:b]:
        diff = (x - v[a-1]).abs()
        if not (diff.mean() > .012 and diff.max() > .18):
            return images
        if not any(torch.equal(x, y) for y in tail):
            return images

    # Do not replace over a local motion or caption change at native size.
    delta = (images[b] - images[a-1]).abs()
    if not (delta.mean() <= .002 and delta.max() <= .05):
        return images
    out = images.clone()
    out[a:b] = images[a-1].clone()
    report["fixed"].append([row["segment_index"], a, b, a-1, "previous_exact_static"])
    return out
