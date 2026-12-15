"""Optional short side intrusion repair on an otherwise fixed, low-detail surface.

Never infer a hand exclusion from narration alone."""

import re

import cv2
import numpy as np


def authorized(s):
    if not isinstance(s, str) or not 1 <= len(s) <= 12000:
        return False
    if len(re.findall(r"\[Shot \d+\]", s, re.IGNORECASE)) != 1:
        return False
    if s.lower().count("<d>") != s.lower().count("</d>"):
        return False
    s = re.sub(r"<d>.*?</d>", " ", s, flags=re.DOTALL | re.IGNORECASE).lower()
    # A hidden constraint is ambiguous. Keep the original in such cases.
    if "<d>" in s or "</d>" in s:
        return False
    required = [
        r"\bfixed (?:macro )?camera\b",
        r"\bonly [^.;\n]{1,180} (?:are|is) in frame\b",
        r"\boriginal hands? [^.;\n]{0,70}cropped out\b",
        r"\bno hand action\b",
        r"\boff[- ]screen voiceover\b",
    ]
    if not all(re.search(w, s) for w in required):
        return False
    # Strip only the permitted exclusions. Other mentions of people or interaction veto repair.
    s = re.sub(
        r"\bthe original hands? in <picture [1-9]> (?:is|are) cropped out\b", "", s
    )
    s = s.replace("no other people or second hands appear.", "").replace(
        "no hand action is staged in this insert", ""
    )
    s = s.replace("while nobody on screen is speaking.", "")
    # Explicit negatives for an inset are compatible with an empty view.
    s = re.sub(
        r"(?:^|(?<=\. )|(?<=\] ))no (?:pip|picture[ -]in[ -]picture|split[ -]screen)\. ",
        "",
        s,
    )
    if re.search(r"[\u3400-\u9fff]", s):
        return False
    return not re.search(
        r"\b(?:hand\w*|arms?|wrists?|palms?|fingers?|fingertips?|people|person|presenter|host|woman|man|model|faces?|human|actor|she|he|her|his|their|they|someone|enters?|leaves?|moves?|moving|returns?|comes?|slides?|slide|swings?|sways?|shake[s]? (?:left|right)|appears? at|grip\w*|touch\w*|grab\w*|hold\w*|raise\w*|pick\w*|reach\w*|pour\w*|carry\w*|passing|lift\w*|rotat\w*|spin\w*|zoom\w*|pan(?:s|ning)?|tilt\w*|track\w*|dolly|push.in|pull.out|inset|pip|picture.in.picture|montage|overlay|mirror|reflection|certificate|illustration|(?:first|last|final|opening|ending) frame|fade|flash|wipe|transition|split.screen|poster|subtitle card|logo|label|packaging|demonstration|preserve|keep (?:the |a |an )?(?:first|last|scene|image|frame|source|original|subject|object|product|background|shot)|red|rust|scarlet|crimson|maroon|orange|copper|coral|ribbon|spoon|edge|border|uncropped|do not crop|must match)\b",
        s,
    )


def _plan(frames, script, fps):
    if not authorized(script) or not 18 <= fps <= 60 or len(frames) < round(fps * 1.2):
        return {}, "protected"
    if len(frames) > min(480, round(fps * 12)):
        return {}, "long"
    h, w = frames[0].shape[:2]
    if (
        frames[0].dtype != np.uint8
        or frames[0].shape != (h, w, 3)
        or not 0.45 <= w / h <= 0.8
    ):
        return {}, "aspect"
    x = np.stack(
        [cv2.resize(v, (144, 256), interpolation=cv2.INTER_AREA) for v in frames]
    )
    if not 0.45 <= w / h <= 0.8:
        return {}, "aspect"
    med = np.median(x[::3], axis=0).astype("uint8")
    err = np.stack([cv2.absdiff(frame, med).mean(axis=2, dtype="f") for frame in x])
    if (
        np.percentile(err.mean((1, 2)), 95) > 9
        or np.max(err[:, 25:230, 36:108].mean((1, 2))) > 13
    ):
        return {}, "moving"
    # Require a compact transient attached to a side, stable context before and after.
    masks = {}
    for i, d in enumerate(err):
        binary = cv2.morphologyEx(
            (d > 23).astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), "uint8")
        )
        _cnt, lab, boxes, _centers = cv2.connectedComponentsWithStats(binary)
        for j, (l, t, bh, bv, area) in enumerate(boxes[1:], 1):
            if t < 64 or t + bv > 192 or area < 30 or (l > 1 and l + bh < 143):
                continue
            if area > 144 * 256 * 0.08 or bh > 42 or bv > 119 or t < 10 or t + bv > 246:
                return {}, "large"
            diff = x[i, :, :, 2].astype("f") - x[i, :, :, 1].astype("f")
            if (diff[lab == j] > 30).mean() < 0.12:
                continue
            masks[i] = np.maximum(masks.get(i, 0), (lab == j).astype("uint8"))
    if not masks:
        return {}, "clean"
    a, b = min(masks), max(masks)
    if b - a + 1 > round(fps * 0.32) or a < 4 or b + 4 >= len(x):
        return {}, "review"
    region = cv2.dilate(
        np.maximum.reduce(list(masks.values())), np.ones((13, 13), "uint8")
    )
    before, after = a - 3, b + 3
    if max(err[before][region > 0].mean(), err[after][region > 0].mean()) > 7:
        return {}, "unstable"
    # Textured substrate and consistent sharp edges are unsafe to inpaint.
    gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
    if (cv2.Canny(gray, 35, 75)[region > 0] > 0).mean() > 0.025:
        return {}, "detail"
    if np.std(gray[region > 0]) > 16:
        return {}, "background"
    # Solid graphics and rigid coloured borders have no credible soft motion.
    peak = max(masks, key=lambda j: int(masks[j].sum()))
    component = masks[peak]
    patch_pixels = x[peak][component > 0].astype("f")
    core = patch_pixels[patch_pixels[:, 2] - patch_pixels[:, 1] > 30]
    if len(core) < 25 or np.std(core, axis=0).max() < 4:
        return {}, "flat"
    # Strong, nearly pure red chroma is ambiguous with design elements.
    excess = core[:, 2] - np.maximum(core[:, 1], core[:, 0])
    if float(np.median(excess)) > 72:
        return {}, "chroma"
    if len(masks) < 2 or np.std([m.sum() for m in masks.values()]) < 4:
        return {}, "rigid"
    for j, mask in masks.items():
        hsv = cv2.cvtColor(x[j], cv2.COLOR_BGR2HSV)
        if np.mean(hsv[:, :, 1][mask > 0] > 170) > 0.15:
            return {}, "saturated"
    patch = cv2.GaussianBlur(region.astype("f"), (11, 11), 1.6)

    weights = {}
    for i in range(a - 1, b + 2):
        if i not in masks and np.percentile(err[i][region > 0], 95) < 14:
            continue
        weights[i] = (i - before) / (after - before)
    return (weights, before, after, patch), "candidate"


def scoped(body, row, total):
    if (
        row.get("visual_only") is not False
        or not row.get("text")
        or not isinstance(body, str)
        or len(body) > 100000
    ):
        return ""
    if any(
        row.get(k)
        for k in [
            "first_frame_enabled",
            "last_frame_enabled",
            "carry_image",
            "continuation",
            "guide_enabled",
            "raw_passthrough",
            "check_cut_only",
            "authored_shot_windows",
            "boundary_image_inherit",
            "internal_split_origin",
        ]
    ):
        return ""
    if body.lower().count("<d>") != body.lower().count("</d>"):
        return ""
    raw = re.sub(r"(?is)<d>.*?</d>", "", body)
    parts = re.split(r"(?im)^\s*\[Shot\s+(\d+)\]\s*", raw)
    k = row.get("shot")
    if (
        type(k) != int
        or not 0 <= k < total
        or row.get("source_blocks") != [k]
        or row.get("segment_index") != k
    ):
        return ""
    if [int(v) for v in parts[1::2]] != list(range(1, total + 1)):
        return ""
    if re.search(
        r"(?i)\b(?:first frame reference|last frame reference|specified (?:first|last) frame|picture.in.picture|split.screen|collage|uncropped|montage)\b|指定首帧|指定尾帧|分屏|画中画",
        parts[0],
    ):
        return ""
    local = (
        "[Shot "
        + str(k + 1)
        + "] "
        + parts[2 * k + 2].split("overall_soundscape:")[0].strip()
    )
    return local if authorized(local) else ""


def apply_batch(images, source, row, total):
    import torch

    text = scoped(source, row, total)
    if not text:
        return images, "protected", []
    if (
        images.ndim != 4
        or not 0.45 <= images.shape[2] / max(1, images.shape[1]) <= 0.8
        or images.shape[3] != 3
        or not images.is_floating_point()
        or len(images) != row["keep_count"]
    ):
        return images, "shape", []
    if len(images) > 288 or images.numel() > 320000000 or len(images) < 29:
        return images, "size", []
    lo, hi = torch.aminmax(images)
    if not (lo >= 0 and hi <= 1):
        return images, "range", []

    # Score a bounded preview. Blend only in the detected region in the original dtype.
    with torch.no_grad():
        parts = []
        for chunk in images.detach().split(12):
            small = torch.nn.functional.interpolate(
                chunk.permute(0, 3, 1, 2).float(), size=(256, 144), mode="area"
            )
            parts.append(small.permute(0, 2, 3, 1).mul(255).round().byte().cpu())
        buf = torch.cat(parts).numpy()[:, :, :, ::-1].copy()
        try:
            plan, reason = _plan(buf, text, 24)
        except cv2.error:
            return images, "opencv", []
        if not plan:
            return images, reason, []
        weights, before, after, patch = plan
        alpha = torch.from_numpy(patch).to(device=images.device)
        alpha = torch.nn.functional.interpolate(
            alpha[None, None],
            size=images.shape[1:3],
            mode="bilinear",
            align_corners=False,
        )[0, 0, :, :, None].to(dtype=images.dtype)
        out = images.clone()
        for i, t in weights.items():
            mix = torch.lerp(images[before], images[after], t)
            out[i] = torch.lerp(images[i], mix, alpha)
        return out, reason, sorted(weights)
