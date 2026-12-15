"""Detect an exact return to the preceding shot within a static product view."""
import torch

from .middle import eligible


def available_bytes():
    """Return conservative CPU headroom, respecting a container's memory limit."""
    import os
    if os.name == "nt":
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("free", ctypes.c_uint64),
                        ("commit", ctypes.c_uint64), ("commit_free", ctypes.c_uint64),
                        ("other", ctypes.c_uint64 * 3)]
        m = Memory()
        m.length = ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return 0
        return min(m.free, m.commit_free)

    from pathlib import Path
    free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    root = Path("/sys/fs/cgroup")
    for cap, used in (("memory.max", "memory.current"),
                      ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        if (root / cap).exists():
            limit = (root / cap).read_text().strip()
            if limit != "max":
                free = min(free, int(limit) - int((root / used).read_text()))
    return free


def can_copy(size, device):
    mib = 1024 ** 2
    if size <= 512 * mib:
        return True
    if device != "cpu" or size > 1024 * mib:
        return False
    try:
        return available_bytes() >= size * 2 + 4096 * mib
    except (OSError, ValueError, AttributeError, OverflowError):
        return False


def stable_edges(delta):
    if not (delta.mean() <= .002 and delta.max() <= 16 / 255):
        return False
    if delta.max() <= .05:
        return True
    # At native size tolerate two isolated low-amplitude codec outliers.
    if min(delta.shape[:2]) < 320:
        return False
    points = (delta.amax(dim=-1) > .05).nonzero()
    return len(points) < 2 or (len(points) == 2 and (points[0] - points[1]).abs().max().item() > 1)


def prior_echo(images, v, tail, row, script, report):
    size = images.numel() * images.element_size()
    if size > 1024 ** 3 or (size > 512 * 1024 ** 2 and images.device.type != "cpu"):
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
    if not stable_edges(delta):
        return images
    if not can_copy(size, images.device.type):
        return images
    out = images.clone()
    out[a:b] = images[a-1].clone()
    report["fixed"].append([row["segment_index"], a, b, a-1, "previous_exact_static"])
    return out
