"""Optional short portrait rejection for an explicitly faceless voiced close-up."""
from pathlib import Path
import math
import re

import numpy as np


_PROTECTED = re.compile(
    r"(?i)\b(?:first.frame|opening.frame|opening.still|freeze.frame|title.card|"
    r"portrait|flashback|split.screen|picture.in.picture|montage|flash.cut|strobe|"
    r"jump.cut|certificate|illustration|poster|photograph|selfie|collage|"
    r"cutaway|dissolve|cross.fade|insert|mirror|reflection|"
    r"visible.face|show(?:s|ing)? (?:a |the |her |his )?face|talking.head)\b"
    r"|首帧|插画|证书|闪回|蒙太奇|画中画|快切|定格|分屏|人像|人物出镜"
)


def eligible(segment, fps, count):
    if not isinstance(segment, dict) or type(fps) not in (float, int) or not 12 <= fps <= 60:
        return False
    if any(segment.get(k) is not False for k in (
        "visual_only", "first_frame_enabled", "carry_image", "continuation", "guide_enabled"
    )):
        return False
    if any(segment.get(k) for k in (
        "boundary_image_inherit", "last_frame_enabled", "authored_insert_windows",
        "authored_shot_windows", "raw_passthrough", "same_take_group", "internal_split_origin"
    )):
        return False
    if (segment.get("c1_authored_cut_v1") is not True or not segment.get("text")
            or type(segment.get("source_blocks")) is not list or len(segment["source_blocks"]) != 1
            or segment.get("keep_count") != count or segment.get("keep_start") != 0
            or type(segment.get("output_start")) is not int or segment["output_start"] <= 0
            or count < 1.5 * fps):
        return False
    text = segment.get("prompt")
    if not isinstance(text, str) or len(text) > 131072 or re.findall(r"\[Shot \d+\]", text) != ["[Shot 1]"]:
        return False
    body = text.split("[Shot 1]")[1].split("overall_soundscape:")[0]
    body = re.sub(r"(?is)<d>.*?</d>", "", body)
    if re.search(r"(?i)</?d>", body):
        return False
    return bool(not _PROTECTED.search(body)
                and re.search(r"(?i)\bclose[- ]up\b", body)
                and re.search(r"(?i)\boff[- ]screen voice[- ]?over\b", body)
                and re.search(r"(?i)\bface (?:stays|remains) out of (?:the )?frame\b", body))


def _face_sizes(frames):
    import cv2

    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
    store = cv2.FileStorage(path.read_text("utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    classifier = cv2.CascadeClassifier()
    if not classifier.read(store.getFirstTopLevelNode()):
        return []
    h, w = frames.shape[1:3]
    scale = min(216 / min(h, w), 432 / max(h, w))
    size = round(w * scale), round(h * scale)
    values = []
    for frame in frames:
        rgb = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        boxes = classifier.detectMultiScale(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                                            1.08, 6, minSize=(40, 40))
        values.append(max((int(b[2]) for b in boxes), default=0) / min(size))
    return values


def detect_prefix(frames, fps):
    import cv2

    window = max(4, round(fps / 4))
    limit = max(2, math.floor(fps * .18))
    if len(frames) < limit + window or min(frames.shape[1:3]) < 96:
        return 0
    thumb = np.stack([cv2.resize(x, (48, 48), interpolation=cv2.INTER_AREA)
                      for x in frames[:limit + window]]).astype(np.float32) / 255
    diffs = np.abs(np.diff(thumb, axis=0)).mean((1, 2, 3))
    k = int(diffs[:limit].argmax()) + 1
    if (k < 2 or diffs[k-1] < .17 or diffs[:k-1].max() > .045
            or diffs[k:k+window-1].max() > .045):
        return 0
    a, b = (v - v.mean((0, 1)) for v in thumb[k-1:k+1])
    if min(a.std(), b.std()) < .048 or abs((a*b).mean() / (a.std()*b.std())) > .73:
        return 0
    try:
        sizes = _face_sizes(frames[:k+window])
    except cv2.error:
        return 0
    if len(sizes) != k + window or min(sizes[:k]) < .42 or any(sizes[k:]):
        return 0
    return k


def repair(images, segment, fps):
    import torch

    if (not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] != 3
            or not eligible(segment, fps, len(images))):
        return images, 0
    limit = max(2, math.floor(fps * .18)) + max(4, round(fps / 4))
    try:
        prefix = images[:limit].detach()
        h, w = prefix.shape[1:3]
        if min(h, w) < 96 or max(h, w) > 3 * min(h, w):
            return images, 0
        scale = min(216 / min(h, w), 432 / max(h, w), 1)
        if scale < 1:
            prefix = torch.nn.functional.interpolate(
                prefix.movedim(-1, 1).float(), size=(round(h * scale), round(w * scale)),
                mode="area").movedim(1, -1)
        frames = prefix.cpu().float().numpy()
        if not np.isfinite(frames).all():
            return images, 0
        k = detect_prefix(np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8), fps)
    except (ImportError, OSError, AttributeError, ValueError):
        return images, 0
    if not k:
        return images, 0
    indices = torch.linspace(k, len(images)-1, len(images), device="cpu").round().long()
    return images.index_select(0, indices.to(images.device)), k
