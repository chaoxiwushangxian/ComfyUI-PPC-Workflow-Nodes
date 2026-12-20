"""Opt-in single frame checks. No audio changes or reference lookup."""
import re

import numpy as np


def protected(s):
    return any(s.get(k) for k in (
        "locked_first_frame", "locked_last_frame", "authored_insert", "protected_frames",
        "protected_ranges", "source_video", "reference_video", "guide_image", "guide_video",
        "transition", "authored_insert_enabled", "local_cut_frames", "authored_insert_windows",
        "authored_shot_windows", "same_take_group", "last_frame_enabled", "internal_split_origin",
    )) or re.search(
        r"(?i)\b(?:flashback|title card|strobe|insert|photo|opening frame|first frame|"
        r"poster|cutaway|slideshow|montage|flash frame|split.screen|illustration|certificate)\b",
        s.get("prompt", "").split("[Shot 1]")[-1]
    )


def printed_return(head, segment, fps):
    from . import return_panel as panel
    if fps != 24 or head.shape[2] > head.shape[1] or protected(segment):
        return False
    small = panel.cv2.resize
    def thumb(f):
        return small(f, (48, 48), interpolation=panel.cv2.INTER_AREA).astype(np.float32)
    prev = thumb(head[0])
    for i in range(1, len(head)):
        cur = thumb(head[i])
        change = np.mean(np.abs(cur - prev)) / 255
        if (i == 1 and change < .24) or (i > 1 and change > .07):
            return False
        prev = cur
    # The normal printed-panel tests still require distributed text bands,
    # one centered speaker and a stable sequence without a second cut.
    return panel.detect(panel.normalize(head[:14]), segment, fps, panel.LocalFaces(), single=True) == 1


def fast_to_steady(images, segment, fps):
    from . import silent_boundary_portrait as boundary
    if (fps != 24 or not isinstance(segment, dict) or not isinstance(segment.get("prompt"), str)
            or len(images) < 24 or len(images) != segment.get("keep_count")
            or type(segment.get("output_start")) is not int or segment["output_start"] <= 0
            or segment.get("keep_start") != 0 or protected(segment)
            or not all(k in segment for k in ("speaker_units", "text", "source_blocks", "guide_enabled", "continuation"))
            or not boundary.eligible(segment) or not segment.get("original_slots")
            or segment.get("boundary_image_inherit") or not images.is_floating_point()
            or min(images.shape[1:3]) < 180 or images.shape[1] * images.shape[2] > 2200000):
        return None
    body = segment["prompt"].split("[Shot 1]")[-1].split("Follow the chosen")[0]
    if not re.search(r"(?i)\b(?:settles?|stabili[sz]es?|comes to rest|lands?)\b", body):
        return None
    try:
        import cv2
    except (ImportError, OSError):
        return None
    try:
        thumb = boundary.plane(images[:7])
        if not np.isfinite(thumb).all():
            return None
        diff = np.abs(np.diff(thumb, axis=0)).mean((1, 2, 3))
        if diff[0] < .26 or not .09 < max(diff[1:]) < min(.18, .6 * diff[0]):
            return None
        h, w = images.shape[1:3]
        scale = 216 / min(h, w)
        if scale > 1.2 or scale * max(h, w) > 480:
            return None
        frames = images[:7].detach().float().cpu().numpy()
        if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 1:
            return None
        gray = [cv2.cvtColor(cv2.resize(np.rint(f * 255).astype(np.uint8),
                (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA),
                cv2.COLOR_RGB2GRAY) for f in frames]
        from pathlib import Path
        hits = []
        for variant in ("default", "alt2"):
            path = Path(cv2.data.haarcascades) / ("haarcascade_frontalface_" + variant + ".xml")
            fs = cv2.FileStorage(path.read_text("utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            detector = cv2.CascadeClassifier()
            if not detector.read(fs.getFirstTopLevelNode()):
                return None
            for i, f in enumerate(gray):
                boxes = detector.detectMultiScale(f, 1.08, 5, minSize=(28, 28))
                if i == 0:
                    if len(boxes) != 1 or boxes[0][2] < 54:
                        return None
                    hits.append(boxes[0])
                elif len(boxes):
                    return None
        if np.max(np.abs(np.subtract(*hits))) > .15 * hits[0][2]:
            return None
        from .late_motion import try_late_motion
        from .prefix_motion import smooth_prefix
        return try_late_motion(images, 1, None, smooth_prefix, segment)
    except (cv2.error, AttributeError, ValueError, OSError, TypeError):
        return None
