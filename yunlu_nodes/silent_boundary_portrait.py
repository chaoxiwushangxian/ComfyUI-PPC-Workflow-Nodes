"""Opt-in cross-shot check for a brief stationary face followed by a visual-only shot."""

import re
import json
import torch
import numpy as np

protect = r"(?i)\b(?:flashback|flash frame|portrait|montage|jump cut|hard cut|split.screen|picture.in.picture|title card|illustration|certificate|freeze.frame|poster|logo|intertitle|billboard|opening (?:frame|image)|first.frame|photograph|selfie|collage|memory|cutaway|strobe)\b|[\u4e00-\u9fff]"
actor = r"(?i)\b(?:he|she|man|men|woman|women|child|children|boy|girl|farmer|actor|model|person|people|crowd|figure|human|host|speaker|presenter|hands?|faces?|fingers?|him|her|his|they|them|their|someone|smil\w*|family|visitor|bystander|silhouette|eyes?|reflection|tourist|dancers?|passersby)\b|<(?:subject|picture|video)\b"


def eligible(s):
    if s.get("visual_only") is not True or any(
        s.get(x)
        for x in [
            "authored_shot_windows",
            "source_blocks",
            "guide_enabled",
            "text",
            "speaker_units",
            "first_frame_enabled",
            "continuation",
            "raw_passthrough",
            "carry_image",
            "action_provenance",
        ]
    ):
        return False
    p = s["prompt"]
    if (
        "[Shot 1]" not in p
        or len(re.findall(r"\[Shot \d+\]", p)) != 1
        or re.search(protect, p)
    ):
        return False
    body = (
        p.split("[Shot 1]")[-1]
        .split("overall_soundscape:")[0]
        .split("Follow the chosen")[0]
    )
    first = re.split(
        r"(?i)\b(?:through (?:the )?black transition|after (?:the )?(?:fade to black|blackout|black transition))\b",
        body,
    )[0]
    if first != body and not re.search("(?i)to black|fades? out", first):
        return False
    if re.search(actor, first) or re.search(
        r"(?i)\b(?:woman|male|female|boy|girl|lady|gentleman|kid|baby|adult|elder|hero|villager|operator|designer|chef|driver|customer|character|performer|athlete|artist|guard|staff|mascot|mannequin|statue|bust|doll|puppet|sculpture|mirror|photo|painting|print|screen|graphic|label|display|insert|cut to|dissolve|transition|flash|sticker|head|body|mouth|nose|lips|hair|skin|arm|finger|torso|palm|couple|parent|mother|father|daughter|son|student|singer|teacher|doctor|nurse|worker|merchant|wearer|photographer)s?\b",
        first,
    ):
        return False
    if not re.search(
        r"(?i)\b(?:macro|close.up|tracking|fills the frame|lands|spins|rotates|flies|floats|rolls|glides|moves|unfolds|settles)\b",
        first,
    ):
        return False
    return True


def delta(a, b):
    return float(np.abs(a - b).mean())


def plane(images):
    import cv2

    return np.stack(
        [
            cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA)
            for f in images.detach().cpu().float().numpy()
        ]
    )


def find_prefix(images, previous, segment):
    if not isinstance(segment, dict) or not isinstance(segment.get("prompt"), str):
        return 0
    if not all(
        k in segment
        for k in (
            "speaker_units",
            "text",
            "source_blocks",
            "guide_enabled",
            "continuation",
        )
    ):
        return 0
    if (
        not isinstance(segment.get("original_slots"), list)
        or not segment["original_slots"]
    ):
        return 0
    if any(
        segment.get(key)
        for key in (
            "last_frame_enabled",
            "reference_video",
            "authored_insert",
            "locked_first_frame",
            "protected_ranges",
            "protected_frames",
            "guide_image",
            "guide_video",
            "transition",
            "source_video",
        )
    ):
        return 0
    if not eligible(segment) or re.search(
        r"(?i)<d\b|locked first|every shot|throughout|fade.in|split.screen|cut to|overlay|title card|badge|credit|\bBeat\s+\d+",
        segment["prompt"],
    ):
        return 0
    count = len(images)
    if (
        count < 24
        or type(segment.get("output_start")) is not int
        or type(segment.get("keep_count")) is not int
        or count != segment.get("keep_count")
        or segment.get("output_start", 0) < 3
    ):
        return 0
    if not isinstance(previous, torch.Tensor) or previous.shape != (3, 48, 48, 3):
        return 0
    import cv2

    prev = previous.detach().float().cpu().numpy()
    limit = min(10, count // 4)
    x = plane(images[: limit + 6])
    if not np.isfinite(prev).all() or not np.isfinite(x).all():
        return 0
    jump = delta(x[0], prev[-1])
    if (
        jump < 0.21
        or max(delta(prev[0], prev[1]), delta(prev[1], prev[2])) > 0.5 * jump
    ):
        return 0
    d = np.abs(np.diff(x, axis=0)).mean((1, 2, 3))
    for k in range(2, limit + 1):
        if (
            d[k - 1] < 0.21
            or max(d[: k - 1]) > 0.055
            or max(d[k : k + 5]) > min(0.185, 0.6 * d[k - 1])
        ):
            continue
        if min(x[k - 1].std(), x[k].std()) < 14 / 255:
            continue
        try:
            from pathlib import Path

            data = (
                Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            ).read_text("utf8")
            fs = cv2.FileStorage(data, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            face = cv2.CascadeClassifier()
            try:
                if not face.read(fs.getFirstTopLevelNode()):
                    return 0
            finally:
                fs.release()
        except (AttributeError, OSError, cv2.error):
            return 0
        if face.empty():
            return 0

        def boxes(i, scale):
            f = images[i].detach().cpu().float().numpy()
            h, w = f.shape[:2]
            size = (
                max(1, round(w * scale / max(w, h))),
                max(1, round(h * scale / max(w, h))),
            )
            a = cv2.resize(
                np.rint(f.clip(0, 1) * 255).astype(np.uint8),
                size,
                interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
            return [
                (u, v, b, c)
                for u, v, b, c in face.detectMultiScale(gray, 1.08, 5, minSize=(28, 28))
                if b >= 0.19 * size[0] and v + c * 0.5 < 0.65 * size[1]
            ]

        # A single size can duplicate a face or find a false one in background texture.
        votes = 0
        for scale in (384, 432, 480):
            left, right = boxes(0, scale), boxes(k - 1, scale)
            if not left or not right:
                continue
            if any(
                abs(a[0] - b[0]) > 0.6 * a[2] or abs(a[1] - b[1]) > 0.6 * a[3]
                for a in left
                for b in right
            ):
                continue
            if not any(
                max(abs(i - j) for i, j in zip(a, b)) <= 0.15 * a[2]
                for a in left
                for b in right
            ):
                continue
            if any(boxes(i, scale) for i in (k, k + 2, k + 4)):
                continue
            votes += 1
        if votes >= 2:
            return k
    return 0


class PPCSilentBoundaryPortrait:
    """Use only inside a sequential segment loop with a fresh initial placeholder.
    Feed tail_thumbnail into the next iteration, never into a video guide.
    Missing OpenCV or Haar assets disable detection. No cross-request cache.
    """

    CATEGORY = "PPC/Shot isolation"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "IMAGE", "INT")
    RETURN_NAMES = ("images", "tail_thumbnail", "removed_prefix_frames")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "previous": ("IMAGE",),
                "segment_json": ("STRING", {"forceInput": True}),
                "fps": ("FLOAT", {"default": 24.0, "min": 8.0, "max": 120.0}),
                "enabled": ("BOOLEAN", {"default": False}),
            },
            "optional": {"smooth_confirmed_prefix": ("BOOLEAN", {"default": False})},
        }

    def apply(self, images, previous, segment_json, fps, enabled=False, smooth_confirmed_prefix=False):
        empty = torch.zeros((1, 48, 48, 3))
        if (
            enabled is not True
            or fps != 24
            or not isinstance(images, torch.Tensor)
            or images.ndim != 4
            or len(images) < 3
            or images.shape[-1] != 3
            or min(images.shape[1:3]) < 96
        ):
            return images, empty, 0
        try:
            import cv2
        except ImportError:
            return images, empty, 0
        try:
            tail = torch.from_numpy(plane(images[-3:]))
            k = find_prefix(images, previous, json.loads(segment_json))
        except (TypeError, ValueError, cv2.error):
            return images, empty, 0
        if not k:
            return images, tail, 0
        # Retime only within the current silent shot, keeping both its count and final frame.
        ids = (
            torch.linspace(k, len(images) - 1, len(images), device=images.device)
            .round()
            .long()
        )
        fixed = images.index_select(0, ids)
        if smooth_confirmed_prefix is True:
            from .prefix_motion import smooth_prefix
            fixed = smooth_prefix(images, k, fixed)
        return fixed, torch.from_numpy(plane(fixed[-3:])), k


NODE_CLASS_MAPPINGS = {"PPCSilentBoundaryPortrait": PPCSilentBoundaryPortrait}
