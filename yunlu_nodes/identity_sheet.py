"""Select a detail box for an explicitly declared 3 by 2 portrait sheet."""

import re
import json
import math
import numpy as np
from .shot_group_metadata import has_grouped_shots


def gutters(mask):
    idx = np.flatnonzero(mask)
    return [
        (int(x[0]), int(x[-1]) + 1)
        for x in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        if len(x) >= 3
    ]


def pick(image, boxes, metadata, policy):
    if (
        not isinstance(boxes, list)
        or len(boxes) != 1
        or not isinstance(boxes[0], list)
        or not 2 <= len(boxes[0]) <= 6
    ):
        return
    m, p = json.loads(metadata), json.loads(policy)
    if has_grouped_shots(m):
        return
    a = p["source"]
    if (
        p["request"] is not True
        or type(a) != int
        or a not in range(1, 10)
        or m["crop_source"] != a
    ):
        return
    if any(
        m.get(k)
        for k in (
            "visual_only",
            "continuation",
            "guide_enabled",
            "carry_image",
            "first_frame_enabled",
            "last_frame_enabled",
            "raw_passthrough",
            "internal_split_origin",
            "authored_insert_windows",
            "boundary_image_inherit",
        )
    ):
        return
    (who,) = m["identity_subjects"]
    (speaker,) = m["speaker_units"]
    (block,) = m["source_blocks"]
    if (
        not re.fullmatch("[1-9]", who)
        or speaker["subject"] != who
        or speaker["source_block"] != block
        or m["declared_subjects"] != [who]
        or m["subject_roles"][who] != "person"
    ):
        return
    if p.get("dominant_allowed") is not False or any(
        m.get(k) for k in ("grouped_shots", "shot_group", "authored_insert_enabled")
    ):
        return
    (bind,) = [r for r in m["bindings"] if r["original_slot"] == a]
    if bind["role"] != "speaker_identity" or bind["subject_ids"] != [who]:
        return
    head = m["source_metadata"]["header"].partition("summary:")[0]
    tag = f"<Picture {a}>"
    defs = [s.strip() for s in head.splitlines() if tag in s]
    if len(defs) != 2:
        return
    (identity,) = [s for s in defs if s.startswith(f"<Subject {who}>")]
    (sheet,) = [s for s in defs if s.startswith(tag)]
    descriptor = sheet[len(tag) :].strip()
    if not re.fullmatch(
        r"(?:(?:is|:)\s*)?(?:one|a single|the same) (?:woman|man|person|speaker|actor)'s "
        r"multi[- ](?:angle|view) (?:reference |portrait )?sheet[,;:]? "
        r"(?:used )?for (?:(?:her|his|their) )?identity only"
        r"(?: and (?:never|do not) (?:split|separate) into (?:several|multiple) (?:people|characters))?[.。]?",
        descriptor,
        re.I,
    ):
        return
    if (
        not re.search(
            r"\b(?:sole|only) on-screen (woman|man|person|speaker|actor)\b",
            identity,
            re.I,
        )
        or identity.count("<Picture ") != 1
        or re.search(
            r"\b(?:not|never|except|different|another|other|additional|multiple|two)\b",
            identity,
            re.I,
        )
    ):
        return
    shots = re.split(r"(?im)^\[Shot \d+\]\s*", m["prompt"])
    if len(shots) != 2:
        return
    body = re.sub(
        r"<d>.*?</d>",
        "",
        shots[1].partition("overall_soundscape:")[0],
        flags=re.S | re.I,
    )
    if not body.strip() or re.search(
        r"(?i)\b(?:multiple|second|another|other|two) (?:characters?|actors?|women|men|person|people)\b",
        body,
    ):
        return
    if re.search(
        r"(?i)\b(?:avoid|not|never|no|without)\b.{0,25}\bfrontal\b|不要正面", body
    ):
        return
    if not re.search(r"(?i)\bfrontal\b|正面拍摄", body[:160]):
        return
    if re.search(
        r"\b(?:left|right|row|rear|second|panel|grid|cell|instead|ignore|exclude|do not use)\b",
        identity,
        re.I,
    ):
        return
    if re.search(
        r"\b(?:row|panel|grid|cell|column|leftmost|rightmost|top left|top right|bottom left|bottom right|do not use)\b|第.格|左上|右上|左下|右下|第.列|第.行",
        m["prompt"],
        re.I,
    ):
        return
    if re.search(
        r"\b(?:rear|back[ -]view|profile|side[ -](?:view|angle)|back to (?:the )?camera|facing away|from behind)\b|侧脸|背面|背影",
        body,
        re.I,
    ):
        return
    if (
        not isinstance(image.shape, tuple)
        or len(image.shape) != 4
        or image.shape[0] != 1
        or image.shape[-1] != 3
    ):
        return
    _, h, w, _ = image.shape
    if min(h, w) < 480 or h * w > 16777216:
        return
    rgb = image[0].detach().cpu().numpy()
    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        return
    bright = (rgb > 0.92).all(axis=2)
    u, v = gutters(bright.mean(axis=0) > 0.97)
    (cut,) = gutters(bright.mean(axis=1) > 0.97)
    if (
        abs(u[0] / w - 1 / 3) > 0.025
        or abs(v[0] / w - 2 / 3) > 0.025
        or not 0.32 < cut[0] / h < 0.48
    ):
        return
    if any((b - a) / s > 0.03 for (a, b), s in [(u, w), (v, w), (cut, h)]):
        return
    cells = {}
    for box in boxes[0]:
        if not isinstance(box, list):
            return
        x, y, r, b = box
        if not all(type(t) in (int, float) and math.isfinite(t) for t in box) or not (
            0 <= x < r <= w and 0 <= y < b <= h
        ):
            return
        (col,) = [
            i
            for i, (l, d) in enumerate([(0, u[0]), (u[1], v[0]), (v[1], w)])
            if l <= x < r <= d
        ]
        (row,) = [
            i for i, (l, d) in enumerate([(0, cut[0]), (cut[1], h)]) if l <= y < b <= d
        ]
        if (row, col) in cells:
            return
        cells[row, col] = box
    for i in (0, 2):
        x, y, r, b = cells[0, i]
        if not (
            0.34 < ((x + r) * 1.5 / w - i) < 0.66
            and 0.22 < (y + b) / 2 / cut[0] < 0.56
            and 0.36 < (r - x) * 3 / w < 0.9
            and 0.6 < (b - y) / (r - x) < 1.7
        ):
            return
    return [[cells[0, 0]]]


def select(image, boxes, metadata, policy, enabled=False):
    if enabled is True:
        try:
            hit = pick(image, boxes, metadata, policy)
            if hit:
                return hit
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
        ):
            pass
    return boxes


class PPCIdentitySheetBox:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "boxes": ("BBOXES",),
                "metadata": ("STRING", {"forceInput": True}),
                "policy": ("STRING", {"forceInput": True}),
                "enabled": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("BBOXES",)
    FUNCTION = "choose"
    CATEGORY = "PPC/reference"

    def choose(self, image, boxes, metadata, policy, enabled=False):
        return (select(image, boxes, metadata, policy, enabled),)


NODE_CLASS_MAPPINGS = {"PPCIdentitySheetBox": PPCIdentitySheetBox}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PPCIdentitySheetBox": "PPC Single-Subject Reference Sheet Detail"
}
