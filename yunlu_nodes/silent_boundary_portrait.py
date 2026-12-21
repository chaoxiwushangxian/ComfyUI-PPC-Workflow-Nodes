"""Opt-in cross-shot check for a brief stationary face followed by a visual-only shot."""

import re
import json
import torch
import numpy as np
from .opening_edit_scope import protected_opening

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
    if protected_opening(segment):
        return 0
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
    return _portrait_frames(images, previous)


def _portrait_frames(images, previous):
    count = len(images)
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
            "optional": {
                "smooth_confirmed_prefix": ("BOOLEAN", {"default": False}),
                "allow_late_motion": ("BOOLEAN", {"default": False}),
                "retry_small_motion": ("BOOLEAN", {"default": False}),
            },
        }

    def apply(self, images, previous, segment_json, fps, enabled=False, smooth_confirmed_prefix=False, allow_late_motion=False, retry_small_motion=False):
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
            original = fixed
            fixed = smooth_prefix(images, k, fixed)
            if retry_small_motion is True and fixed is original and 4 <= k <= 8:
                from .prefix_motion import retry_small_motion as recover
                fixed = recover(images, k, fixed)
            if allow_late_motion is True and fixed is original and 1 <= k <= 3:
                from .late_motion import try_late_motion
                fixed = try_late_motion(images, k, fixed, smooth_prefix, json.loads(segment_json))
        return fixed, torch.from_numpy(plane(fixed[-3:])), k


NODE_CLASS_MAPPINGS = {"PPCSilentBoundaryPortrait": PPCSilentBoundaryPortrait}


def _silent_pair(story, plan, first, second):
    """A parallel pair has no populated per-shot prompt. Verify actual source fields."""
    if not isinstance(story, str) or len(story) > 16384 or not isinstance(plan, dict):
        return False
    if plan.get("count") != 2 or plan.get("output_frames") != first + second:
        return False
    pair = plan.get("segments")
    if not isinstance(pair, list) or len(pair) != 2:
        return False
    for index, length in enumerate((first, second)):
        row = pair[index]
        if not isinstance(row, dict) or row.get("visual_only") is not bool(index):
            return False
        for key, value in (("shot", index), ("segment_index", index), ("keep_count", length),
                           ("keep_start", 0), ("output_start", first if index else 0)):
            if type(row.get(key)) is not int or row[key] != value:
                return False
        if row.get("guide_enabled") is not False or row.get("continuation") is not False:
            return False
        if row.get("source_blocks") != ([] if index else [0]):
            return False
        # Both paired repairs can alter timing. Respect protected cuts on either side.
        if any(row.get(k) is not None for k in ("authored_start", "authored_end")):
            return False
        if any(row.get(k) for k in (
            "first_frame_enabled", "last_frame_enabled", "locked_first_frame",
            "locked_last_frame", "authored_insert_enabled", "same_take_group",
            "internal_split_origin", "local_cut_frames", "check_cut_only",
            "locked_speech_windows",
            "protected_ranges", "protected_frames", "guide_image", "guide_video",
            "source_video", "reference_video", "authored_shot_windows", "authored_insert",
            "carry_image", "raw_passthrough", "transition", "action_provenance",
            "boundary_image_inherit", "authored_insert_windows", "prompt", "bindings",
            "original_slots",
        )):
            return False
    if pair[1].get("text") != "" or pair[1].get("speaker_units"):
        return False
    if re.findall(r"(?i)\[shot\s+(\d+)\]", story) != ["1", "2"]:
        return False
    if story.count("[Shot 1]") != 1 or story.count("[Shot 2]") != 1:
        return False
    head, _, body = story.partition("[Shot 1]")
    first_body, _, last = body.partition("[Shot 2]")
    lines = re.findall(r"<d>\[Chinese\]([^<>]{1,30})</d>", first_body)
    if len(lines) != 1 or lines[0] != pair[0].get("text") or story.count("<d>") != 1:
        return False
    if not re.search(r"(?i)off.screen voiceover", first_body):
        return False
    if not re.search(r"(?i)retention_analysis:[^\[]*?\bno people(?:, no| or) hands\.", head):
        return False
    if not re.match(r"(?is)^\s*(?:Hold for [234] seconds\.\s*)?Close.up\b", last):
        return False
    if not re.search(r"(?i)same angle\.", last) or not re.search(
        r"(?i)No dialogue\.\s*overall_soundscape:", last
    ):
        return False
    if not all("<Picture 1>" in x for x in (head, first_body, last)):
        return False
    visual = story.replace("<d>[Chinese]" + lines[0] + "</d>", "")
    visual = re.sub(r"(?i)no people(?:, no| or) hands\.|<Picture 1>|<Subject 1>|off.screen (?:narrator|voiceover)", "", visual)
    return not (re.search(protect, visual) or re.search(actor, visual) or re.search(
        r"(?i)<d\b|\b(?:photo|painting|graphic|screen|sticker|model|mannequin|statue|"
        r"mascot|illustration|doll|cut to|locked first|overlay|transition|mirror|reflection|poster|photograph|portrait|person|face|image of a person)s?\b",
        visual,
    ))


class PPCSilentPairPortrait:
    """Only for an already selected off-screen studio pair. No audio or guide edits."""
    CATEGORY = "PPC/Shot isolation"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "removed_prefix_frames")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "prior_images": ("IMAGE",),
            "story": ("STRING", {"forceInput": True}),
            "plan_json": ("STRING", {"forceInput": True}),
            "fps": ("FLOAT", {"default": 24.0}),
            "enabled": ("BOOLEAN", {"default": False}),
        }, "optional": {"align_pair_prefix": ("BOOLEAN", {"default": False})}}

    def apply(self, images, prior_images, story, plan_json, fps, enabled=False, align_pair_prefix=False):
        if enabled is not True or fps != 24 or not isinstance(plan_json, str) or len(plan_json) > 262144:
            return images, 0
        for clip in (images, prior_images):
            if (not isinstance(clip, torch.Tensor) or clip.ndim != 4 or clip.shape[-1] != 3
                    or not clip.is_floating_point() or min(clip.shape[1:3]) < 96
                    or not 24 <= len(clip) <= 144):
                return images, 0
        if prior_images.shape[1:] != images.shape[1:]:
            return images, 0
        try:
            if not _silent_pair(story, json.loads(plan_json), len(prior_images), len(images)):
                return images, 0
        except (ValueError, RecursionError):
            return images, 0
        try:
            import cv2
        except ImportError:
            return images, 0
        try:
            previous = torch.from_numpy(plane(prior_images[-3:]))
            k = _portrait_frames(images, previous)
            if not 1 <= k <= 8:
                return images, 0
            from .prefix_motion import smooth_prefix
            fixed = _aligned_start(images, k) if align_pair_prefix is True else images
            if fixed is images:
                fixed = smooth_prefix(images, k, images)
            if fixed is images:
                return images, 0
            return fixed, k
        except (ValueError, TypeError, cv2.error):
            return images, 0


NODE_CLASS_MAPPINGS["PPCSilentPairPortrait"] = PPCSilentPairPortrait


def _close_portrait_vote(frames, start, end, anchor):
    """One close face was seen once. Require two additional matching boxes and clean margins."""
    from .hand_opening import boxes

    if anchor is None or not .52 <= anchor[2] < .60 or end != start + 1:
        return False
    for size in (512, 640):
        view = torch.nn.functional.interpolate(
            frames.movedim(-1, 1).float(), scale_factor=size / max(frames.shape[1:3]), mode="area"
        ).movedim(1, -1).detach().cpu().numpy()
        hits = boxes(view)
        if (len(hits) != len(frames) or len(hits[start]) != 1
                or any(hits[:start]) or any(hits[end:])):
            return False
        box = np.asarray(hits[start][0]) / min(view.shape[1:3])
        if np.abs(box-anchor).max() > .06:
            return False
    return True


def _isolated_face(frames, start, end, close=False):
    """Require a stationary large face at two scales and absent on both sides."""
    from .hand_opening import boxes

    votes = 0
    anchor = None
    for size in (304, 384, 432):
        window = frames[start - 2:end + 2].movedim(-1, 1).float()
        view = torch.nn.functional.interpolate(
            window, scale_factor=size / max(frames.shape[1:3]), mode="area"
        ).movedim(1, -1).detach().cpu().numpy()
        hits = boxes(view)
        if len(hits) != len(window) or any(hits[:2] + hits[-2:]):
            return False
        if not all(len(v) == 1 for v in hits[2:-2]):
            continue
        centers = np.array([v[0] for v in hits[2:-2]])
        if np.ptp(centers, axis=0).max() > centers[0, 2] * 0.16:
            return False
        anchor = centers[0] / min(view.shape[1:3])
        votes += 1
        if votes >= 2:
            return True
    return close is True and votes == 1 and _close_portrait_vote(window.movedim(1, -1), 2, len(window)-2, anchor)


def _pair_gap(frames, row, story, close=False):
    from . import middle

    # Reject quiet pairs before the more expensive area reduction. Never edit from this screen.
    h, w = frames.shape[1:3]
    preview = frames[:, ::max(1, h // 72), ::max(1, w // 72)].detach().float()
    changes = preview.diff(dim=0).abs().mean((1, 2, 3))
    if (changes > 0.075).count_nonzero().item() < 2:
        return None
    view = middle.small(frames)
    if view is None:
        return None
    # Use only the cut locations. The ordinary shot classifier retains its own gates.
    issues = middle.inspect(view, row, story)
    if len(issues) != 1:
        return None
    item = issues[0]
    a, b = item["start"], item["end"]
    if (item["where"] != "middle" or item["reason"] != "jump"
            or not 1 <= b-a <= 3 or a < 5 or b + 5 > len(view)):
        return None
    delta = view.diff(dim=0).abs().mean((1, 2, 3))
    if torch.where(delta > 0.145)[0].tolist() != [a-1, b-1]:
        return None
    if min(delta[a-1], delta[b-1]) < 0.21 or (b > a+1 and delta[a:b-1].max() > 0.035):
        return None
    if max(delta[a-5:a-1].max(), delta[b:b+4].max()) > 0.035:
        return None
    gap = (view[a-1] - view[b]).abs()
    if (gap.mean() > 0.027 or (gap.amax(-1) > 0.14).float().mean() > 0.01
            or middle.unsafe_motion(view, a, b)):
        return None
    if not _isolated_face(frames, a, b, close):
        return None
    return a, b


def _opening_count(frames):
    """A single early, spatially broad jump followed by stable product frames."""
    h, w = frames.shape[1:3]
    view = frames[:, ::max(1, h // 72), ::max(1, w // 72)].detach().float()
    changes = view.diff(dim=0).abs().mean((1, 2, 3))
    if changes[:3].max().item() < .19 or view[0].std() < .025:
        return 0
    from .middle import small
    view = small(frames)
    if view is None or not torch.isfinite(view).all():
        return 0
    delta = view.diff(dim=0).abs().mean((1, 2, 3))
    cuts = torch.where(delta > .08)[0].tolist()
    if len(cuts) != 1 or cuts[0] >= 3:
        return 0
    n = cuts[0] + 1
    if delta[n-1] < .21 or delta[n:n+6].max() > .035:
        return 0
    if n > 1 and delta[:n-1].max() > .035:
        return 0
    diff = (view[n] - view[n-1]).abs().mean(-1)
    if (diff > .12).float().mean() < .53:
        return 0
    return n


def _reference_texture(regions, reference):
    """Require the same small, stationary detail in both neighbours and in the source."""
    import cv2
    if len(regions) != 2:
        return False
    (x, y, patch), (u, v, other) = regions
    if max(abs(x-u), abs(y-v)) > 2 or max(abs(a-b) for a, b in zip(patch.shape, other.shape)) > 1:
        return False
    h, w = np.minimum(patch.shape, other.shape)[:2]
    patch, other = patch[:h, :w], other[:h, :w]
    if np.abs(patch.astype(float)-other).mean() > 4:
        return False
    if patch.std(axis=(0, 1)).min() < 14:
        return False
    for size in (512, 576, 640, 704):
        source = cv2.resize(reference, None, fx=size/max(reference.shape[:2]),
                            fy=size/max(reference.shape[:2]), interpolation=cv2.INTER_AREA)
        h, w = patch.shape[:2]
        if source.shape[0] < h or source.shape[1] < w:
            continue
        score = cv2.matchTemplate(source, patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (i, j) = cv2.minMaxLoc(score)
        if peak < .81:
            continue
        match = source[j:j+h, i:i+w]
        if all(np.abs(t.astype(float)-match).mean() < 26 and
               cv2.matchTemplate(match, t, cv2.TM_CCOEFF_NORMED)[0, 0] >= .81
               for t in (patch, other)):
            return True
    return False


def _opening_portrait(frames, reference, count, close=False, texture=False, *, check_margins_only=False):
    regions = []
    import cv2
    from .hand_opening import boxes

    def resize(arr, size):
        return torch.nn.functional.interpolate(
            arr.movedim(-1, 1).float(), scale_factor=size / max(arr.shape[1:3]),
            mode="area"
        ).movedim(1, -1).detach().cpu().numpy()

    # Keep large faces protected; use the alternate classifier at two scales
    # for smaller faces where printed patterns can mislead the first detector.
    from pathlib import Path
    for variant, sizes in (("default", (512,)), ("alt2", (384, 512))):
        xml = Path(cv2.data.haarcascades, "haarcascade_frontalface_" + variant + ".xml")
        store = cv2.FileStorage(xml.read_text("utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        detector = cv2.CascadeClassifier()
        if not detector.read(store.getFirstTopLevelNode()):
            return False
        for size in sizes:
            batches = (reference, frames[count:count+2], frames[-1:]) if variant == "default" else ((reference, frames[count:count+2]) if regions else (reference,))
            for batch in batches:
                for rgb in resize(batch, size):
                    if not np.isfinite(rgb).all() or min(rgb.shape[:2]) < 64:
                        return False
                    gray = cv2.cvtColor(np.uint8(np.clip(rgb*255+.5, 0, 255)), cv2.COLOR_RGB2GRAY)
                    minimum = (max(24, round(min(gray.shape) * .18))
                               if batch is reference and variant == "default" else 24)
                    hits = detector.detectMultiScale(gray, 1.07, 4, minSize=(minimum, minimum))
                    if not len(hits):
                        continue
                    if (texture is not True or len(hits) != 1 or variant != "default"
                            or batch is reference or len(batch) != 2):
                        return False
                    x, y, w, h = map(int, hits[0])
                    if max(w, h) > min(gray.shape)*.20:
                        return False
                    regions.append((x, y, np.uint8(rgb[y:y+h, x:x+w]*255+.5)))
    if regions and not _reference_texture(regions, np.uint8(resize(reference, 1024)[0]*255+.5)):
        return False
    if check_margins_only is True:
        return True
    votes = 0
    anchor = None
    for size in (304, 384, 432):
        view = resize(frames[:count], size)
        hits = boxes(view)
        if len(hits) == count and all(len(row) == 1 for row in hits):
            centers = np.array([row[0] for row in hits])
            if np.ptp(centers, axis=0).max() <= centers[0, 2] * .16:
                anchor = centers[0] / min(view.shape[1:3])
                votes += 1
        if votes >= 2:
            return True
    return close is True and votes == 1 and _close_portrait_vote(frames[:count+2], 0, count, anchor)


def _aligned_start(frames, n):
    """Rebuild only a confirmed one- or two-frame prefix. Keep surviving frames in place."""
    from .prefix_motion import smooth_prefix
    if not isinstance(frames, torch.Tensor) or frames.ndim != 4 or frames.shape[-1] != 3:
        return frames
    if type(n) is not int or n not in (1, 2) or len(frames) < n + 4 or not frames.is_floating_point():
        return frames
    h, w = frames.shape[1:3]
    if min(h, w) < 96 or h * w > 2200000:
        return frames
    recent = frames[n:n+4]
    if not torch.isfinite(recent).all() or recent.min() < 0 or recent.max() > 1:
        return frames
    drift = recent.diff(dim=0).abs()
    if drift.mean((1, 2, 3)).max() > .005 or (drift.amax(-1) > .05).float().mean((1, 2)).max() > .01:
        # The motion estimator's speech mode keeps every surviving timestamp intact.
        return smooth_prefix(frames, n, frames, speaking=True)
    stable = drift.amax((0, 3)) < .035
    target = torch.where(stable[..., None], recent[:3].median(0).values, recent[0])
    prefix = torch.stack([torch.lerp(recent[0], target, i / (n + 1))
                          for i in range(n, 0, -1)] + [recent[0]])
    if (prefix.float().mul(255).round().diff(dim=0).abs().sum((1, 2, 3)) == 0).any():
        return frames
    return torch.cat((prefix[:-1], frames[n:]))


def _repair_pair_start(frames, reference, story, rows, close=False, align=False):
    if (not isinstance(reference, torch.Tensor) or reference.ndim != 4
            or reference.shape[0] != 1 or reference.shape[-1] != 3
            or not reference.is_floating_point() or min(reference.shape[1:3]) < 96
            or max(reference.shape[1:3]) > 8192):
        return None
    if any(row.get(key) for row in rows for key in (
        "locked_last_frame", "authored_insert_enabled", "same_take_group",
        "internal_split_origin", "local_cut_frames", "check_cut_only",
    )):
        return None
    if re.search(r"(?i)\b(?:prints?|printed|portraits?|characters?|drawings?|"
                 r"artwork|cartoons?|sketch\w*|painted|appears?|exits?|zoom\w*|"
                 r"opening|begins?|starts?|reveal\w*|flash\w*|fade\w*)\b", story):
        return None
    n = _opening_count(frames)
    if not n or not _opening_portrait(frames, reference, n, close):
        return None
    from .prefix_motion import smooth_prefix
    fixed = _aligned_start(frames, n) if align is True else frames
    if fixed is frames:
        fixed = smooth_prefix(frames, n, frames)
    if fixed is frames:
        return None
    return fixed, n



def _repeated_static_gaps(frames, row, story, close=False):
    """Propose up to two events separated by a stable interval. Never edit a head here."""
    h, w = frames.shape[1:3]
    preview = frames[:, ::max(1, h // 72), ::max(1, w // 72)].detach().float()
    changes = preview.diff(dim=0).abs().mean((1, 2, 3))
    if (changes > .075).count_nonzero().item() not in (3, 4):
        return None
    from .middle import small
    view = small(frames)
    if view is None or not torch.isfinite(view).all():
        return None
    delta = view.diff(dim=0).abs().mean((1, 2, 3))
    cuts = (torch.where(delta > .08)[0] + 1).tolist()
    if len(cuts) == 3 and cuts[0] == 1:
        _, c, d = cuts
        if c < 13 or d + 5 > len(frames) or d - c > 3 or delta[1:c-1].max() > .035:
            return None
        if _pair_gap(frames[1:], row, story, close) != (c-1, d-1):
            return None
        fixed = frames.clone()
        for j in range(c, d):
            fixed[j] = torch.lerp(frames[c-1], frames[d], (j-c+1)/(d-c+1))
        return fixed, d-c, True
    if len(cuts) != 4:
        return None
    a, b, c, d = cuts
    if b - a > 3 or d - c > 3 or c - b < 12 or a < 5 or d + 5 > len(frames):
        return None
    mid = (b + c) // 2
    if min(mid, len(frames) - mid) < 12 or delta[b:c-1].max() > .035:
        return None
    if _pair_gap(frames[:mid], row, story, close) != (a, b):
        return None
    if _pair_gap(frames[mid:], row, story, close) != (c-mid, d-mid):
        return None
    fixed = frames.clone()
    for left, right in ((a, b), (c, d)):
        for j in range(left, right):
            fixed[j] = torch.lerp(frames[left-1], frames[right], (j-left+1)/(right-left+1))
    return fixed, b-a+d-c, False


def _static_edge_portrait(frames, reference, story, neighbor, first, close=False, texture=False):
    """One isolated portrait at a static edge. Never borrow pixels across a cut."""
    if (not isinstance(reference, torch.Tensor) or reference.ndim != 4
            or reference.shape[0] != 1 or reference.shape[-1] != 3
            or not reference.is_floating_point() or min(reference.shape[1:3]) < 96
            or max(reference.shape[1:3]) > 8192):
        return None
    if re.search(r"(?i)\b(?:prints?|printed|portraits?|characters?|drawings?|artwork|cartoons?|"
                 r"sketch\w*|painted|appears?|exits?|zoom\w*|opening|begins?|starts?|reveal\w*|"
                 r"flash\w*|fade\w*|closing|ending|end|final|last|outro|inserts?|transition\w*)\b"
                 r"|首帧|尾帧|定格|闪回|转场|插入|淡出|肖像", story):
        return None
    h, w = frames.shape[1:3]
    preview = frames[:, ::max(1, h // 72), ::max(1, w // 72)]
    edge = torch.cat((preview[:3], preview[-3:]), dim=0).detach().float()
    if max((edge[1]-edge[2]).abs().mean(), (edge[-1]-edge[-2]).abs().mean(),
           (edge[-2]-edge[-3]).abs().mean()) < .19:
        return None
    from .middle import small
    view = small(frames)
    if view is None or not torch.isfinite(view).all():
        return None
    delta = view.diff(dim=0).abs().mean((1, 2, 3))
    cuts = (torch.where(delta > .08)[0] + 1).tolist()
    n = len(view)
    if cuts == [n-1]:
        i = n-1
    elif cuts == [1, 2]:
        i = 1
    elif cuts == [n-2, n-1]:
        i = n-2
    else:
        return None
    if any(delta[j-1] < .21 or ((view[j]-view[j-1]).abs().mean(-1) > .12).float().mean() < .53
           for j in cuts):
        return None
    clean = torch.cat((view[:i], view[i+1:]))
    if clean.diff(dim=0).abs().mean((1, 2, 3)).max() > .035:
        return None
    if i != n-1:
        diff = (view[i-1]-view[i+1]).abs()
        if diff.mean() > .027 or (diff.amax(-1) > .14).float().mean() > .01:
            return None
    if (first and i >= n-2) or (not first and i == 1):
        adjacent = small(neighbor[:3] if first else neighbor[-3:])
        if adjacent is None or not torch.isfinite(adjacent).all() or (adjacent-view[i]).abs().mean((1,2,3)).min() < .21:
            return None
    check = [i, i-1, i+1 if i+1 < n else i-2, 0 if i>1 else n-1]
    if not _opening_portrait(frames[check], reference, 1, close, texture is True and i == n-1):
        return None
    if i == n-1:
        from .prefix_motion import smooth_prefix
        tail = frames[-8:].flip(0)
        estimate = smooth_prefix(tail, 1, tail, speaking=True)
        if estimate is tail:
            # Test only the three source frames used by the temporal median.
            # Denoise stable pixels only. Preserve moving details from the last good frame.
            recent = tail[1:4]
            drift = recent.diff(dim=0).abs()
            if (not torch.isfinite(recent).all() or recent.min() < 0 or recent.max() > 1
                    or drift.mean((1, 2, 3)).max() > .003
                    or (drift.amax(-1) > .05).float().mean((1, 2)).max() > .01):
                return None
            median = recent.median(0).values
            stable = drift.amax((0, 3)) < .02
            frame = torch.where(stable[..., None], torch.lerp(recent[0], median, .5), recent[0])
        elif torch.equal(estimate[1:], tail[1:]):
            frame = estimate[0]
        else:
            return None
    else:
        frame = torch.lerp(frames[i-1], frames[i+1], .5)
    if not torch.isfinite(frame).all() or (frame - frames[i-1]).abs().mean() > .035:
        return None
    result = frames.clone()
    result[i] = frame
    return result


def _disjoint_print_hits(pair):
    """Require only isolated, non-repeating detections on different neighbours."""
    import cv2
    from pathlib import Path

    seen = {}
    for variant, sizes in (("default", (512,)), ("alt2", (384, 512))):
        xml = Path(cv2.data.haarcascades, "haarcascade_frontalface_" + variant + ".xml")
        store = cv2.FileStorage(xml.read_text("utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        detector = cv2.CascadeClassifier()
        try:
            if not detector.read(store.getFirstTopLevelNode()):
                return False
        finally:
            store.release()
        for size in sizes:
            reduced = torch.nn.functional.interpolate(
                pair.movedim(-1, 1), scale_factor=size/max(pair.shape[1:3]), mode="area"
            ).movedim(1, -1).cpu().numpy()
            for frame, rgb in enumerate(reduced):
                gray = cv2.cvtColor(np.uint8(rgb*255+.5), cv2.COLOR_RGB2GRAY)
                hits = detector.detectMultiScale(gray, 1.07, 4, minSize=(24, 24))
                if not len(hits):
                    continue
                if len(hits) != 1 or frame in seen:
                    return False
                x, y, w, h = map(int, hits[0])
                if max(w, h) > min(gray.shape) * (.20 if variant == "default" else .45):
                    return False
                seen[frame] = (np.array((x+w/2, y+h/2))/size, max(w,h)/size, variant)
    if len(seen) != 2:
        return False
    (u, w, first), (v, h, second) = seen.values()
    return first != second and np.abs(u-v).max() > (w+h)/2


def _stable_tail_witness(run, clean, reference, opposite):
    """A detector may flicker on print. Require three earlier, near-identical clear views."""
    if len(clean) < 5:
        return False
    recent = clean[-5:].detach().float()
    if not torch.isfinite(recent).all() or recent.min() < 0 or recent.max() > 1:
        return False
    for edge in recent[-2:]:
        error = (recent[:3] - edge).abs()
        if (error.mean((1, 2, 3)).max() > .006
                or (error.amax(-1) > .05).float().mean((1, 2)).max() > .015):
            return False
        local = torch.nn.functional.adaptive_avg_pool2d(error.movedim(-1, 1), (16, 16))
        if local.max() > .05:
            return False
    if not _disjoint_print_hits(recent[-2:]):
        return False
    for index in (0, 1):
        probe = torch.stack([run[0], recent[index], recent[index+1], opposite])
        if not _opening_portrait(probe, reference, 1, True, False):
            return False
    return True


def _distant_votes(sample, count, observed_votes):
    """Require matching face geometry at multiple scales with two classifiers."""
    import cv2
    from pathlib import Path

    if not 2 <= count <= 5 or len(sample) < count + 2:
        return False
    votes = list(observed_votes)
    classifiers = ("alt2",) if len(votes) == 3*count else ("default", "alt2")
    for variant in classifiers:
        xml = Path(cv2.data.haarcascades, "haarcascade_frontalface_" + variant + ".xml")
        store = cv2.FileStorage(xml.read_text("utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        detector = cv2.CascadeClassifier()
        try:
            if not detector.read(store.getFirstTopLevelNode()):
                return False
        finally:
            store.release()
        complete = 0
        for size in (384, 512, 640):
            reduced = torch.nn.functional.interpolate(
                sample, scale_factor=size/max(sample.shape[-2:]), mode="area"
            ).movedim(1, -1).detach().cpu().numpy()
            observed = []
            for index, rgb in enumerate(reduced):
                gray = cv2.cvtColor(np.uint8(rgb*255+.5), cv2.COLOR_RGB2GRAY)
                h, w = gray.shape
                m = min(h, w)
                hits = detector.detectMultiScale(gray, 1.07, 5, minSize=(max(24, int(.14*m)),)*2)
                central = [(x/m, y/m, a/m) for x, y, a, b in hits
                           if .22*w < x+a/2 < .78*w and .12*h < y+b/2 < .55*h and a >= .15*m]
                if index >= count and central:
                    return False
                if len(central) == 2:
                    # Overlapping proposals count as a missing vote, never positive evidence.
                    left, right = central
                    if max(abs(u-v) for u,v in zip(left,right)) < .45*min(left[2],right[2]):
                        continue
                if len(central) > 1:
                    return False
                if central:
                    observed.extend(central)
            if len(observed) == count:
                complete += 1
            votes.extend(observed)
        if complete < 2:
            return False
    return np.ptp(votes, axis=0).max() <= .06 and max(v[2] for v in votes) < .46



def _short_portrait_run(clips, reference, story, texture, distant=False, align=False):
    """Only one short, uniformly confirmed portrait in an otherwise static pair."""
    if (not isinstance(reference, torch.Tensor) or reference.ndim != 4
            or reference.shape[0] != 1 or reference.shape[-1] != 3
            or not reference.is_floating_point() or min(reference.shape[1:3]) < 96
            or max(reference.shape[1:3]) > 8192
            or clips[0].device != clips[1].device or clips[0].dtype != clips[1].dtype):
        return
    if re.search(r"(?i)\b(?:prints?|printed|portraits?|characters?|drawings?|artwork|cartoons?|"
                 r"sketch\w*|painted|appears?|exits?|zoom\w*|opening|begins?|starts?|reveal\w*|"
                 r"flash\w*|fade\w*|closing|ending|end|final|last|outro|inserts?|transition\w*|"
                 r"labels? (?:with|featuring|depicting|showing)|logos?|illustrations?|posters?|packaging art|pictures? of)\b", story):
        return
    from .middle import small
    from .hand_opening import boxes
    from .prefix_motion import smooth_prefix

    cut = len(clips[0])
    h, w = clips[0].shape[1:3]
    if not any((x[:, ::max(1,h//72), ::max(1,w//72)].diff(dim=0).abs().mean((1,2,3)) > .19).any()
               for x in clips):
        return
    views = [small(x) for x in clips]
    if any(x is None or not torch.isfinite(x).all() for x in views):
        return
    view = torch.cat(views)
    length = len(view)
    jumps = view.diff(dim=0).abs().mean((1,2,3))
    points = [0] + (torch.where(jumps > .08)[0]+1).tolist() + [length]
    events = [(a,b) for a,b in zip(points,points[1:]) if 2 <= b-a <= 5]
    if len(events) != 1:
        return
    a,b = events[0]
    if any(i not in (a,b,cut) for i in points[1:-1]):
        return
    require_extra = False
    for i in (a,b):
        if i in (0,length):
            continue
        coverage = ((view[i]-view[i-1]).abs().mean(-1) > .12).float().mean()
        if jumps[i-1] < .21 or coverage < .53:
            if distant is not True or jumps[i-1] < .29 or coverage < .48:
                return
            require_extra = True
    movement = jumps[a:b-1].max()
    if movement > (.045 if distant is True else .035):
        return
    spans = []
    for base, x in zip((0,cut), views):
        lo, hi = max(0,a-base), min(len(x),b-base)
        clean = torch.cat((x[:lo],x[hi:])) if lo < hi else x
        if clean.diff(dim=0).abs().mean((1,2,3)).max() > .035:
            return
        if lo < hi and lo and hi < len(x):
            diff = (x[lo-1]-x[hi]).abs()
            if diff.mean() > .027 or (diff.amax(-1) > .14).float().mean() > .01:
                return
        spans.append((lo,hi))

    def at(i):
        return clips[int(i >= cut)][i-cut if i >= cut else i]

    run = torch.stack([at(i) for i in range(a,b)])
    margins = [at(i) for i in (a-1,b,a-2,b+1,0,length-1) if 0 <= i < length and not a <= i < b]
    probe = torch.stack([run[0], margins[0], margins[1], margins[-1]])
    sample = torch.stack([*run,*margins]).movedim(-1,1).float()
    if not torch.isfinite(sample).all() or sample.min() < 0 or sample.max() > 1:
        return
    votes = []
    for size in (384,512,640):
        reduced = torch.nn.functional.interpolate(sample,scale_factor=size/max(h,w),mode="area")
        hits = boxes(reduced.movedim(1,-1).detach().cpu().numpy())
        if len(hits) != len(sample) or any(hits[len(run):]) or any(len(v)>1 for v in hits[:len(run)]):
            return
        if any(not v for v in hits[:len(run)]):
            break
        votes.extend(np.asarray([v[0] for v in hits[:len(run)]])/min(reduced.shape[-2:]))
    regular = (not require_extra and len(votes) == 3*len(run) and np.ptp(votes,axis=0).max() <= .06
               and min(v[2] for v in votes) >= .35 and movement <= .035)
    if regular:
        if not _opening_portrait(probe, reference, 1, True, texture):
            if (texture is not True or b != length or a < cut + 5
                    or not _stable_tail_witness(run, clips[1][:a-cut], reference, clips[0][0])):
                return
    elif (distant is not True
          or not _opening_portrait(probe, reference, 1, True, texture, check_margins_only=True)
          or not _distant_votes(sample, len(run), votes)):
        return
    outputs = list(clips)
    for index,(lo,hi) in enumerate(spans):
        if lo >= hi:
            continue
        x = clips[index]
        fixed = x.clone()
        if lo and hi < len(x):
            for i in range(lo,hi):
                fixed[i] = torch.lerp(x[lo-1],x[hi],(i-lo+1)/(hi-lo+1))
        else:
            window = x[:20] if not lo else x[-20:].flip(0)
            restored = _aligned_start(window, hi-lo) if align is True and not lo else window
            if restored is window:
                restored = smooth_prefix(window,hi-lo,window)
            if restored is window or not torch.isfinite(restored).all():
                return
            if not lo:
                fixed[:20] = restored
            else:
                fixed[-20:] = restored.flip(0)
        outputs[index] = fixed
    return outputs[0], outputs[1], b-a



class PPCStaticPairInterruption:
    """Conservative interior repair for a selected two-shot product voiceover."""
    CATEGORY = "PPC/Shot isolation"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "IMAGE", "INT")
    RETURN_NAMES = ("prior_images", "images", "repaired_frames")

    @classmethod
    def INPUT_TYPES(cls):
        schema = PPCSilentPairPortrait.INPUT_TYPES()
        schema["optional"] = {
            "repair_pair_start": ("BOOLEAN", {"default": False}),
            "product_reference": ("IMAGE",),
            "repair_second_flash": ("BOOLEAN", {"default": False}),
            "repair_both_interiors": ("BOOLEAN", {"default": False}),
            "repair_repeated_portraits": ("BOOLEAN", {"default": False}),
            "repair_edge_portraits": ("BOOLEAN", {"default": False}),
            "verify_close_portraits": ("BOOLEAN", {"default": False}),
            "verify_tail_texture": ("BOOLEAN", {"default": False}),
            "verify_short_runs": ("BOOLEAN", {"default": False}),
            "verify_distant_runs": ("BOOLEAN", {"default": False}),
            "align_pair_prefix": ("BOOLEAN", {"default": False}),
        }
        return schema

    def apply(self, images, prior_images, story, plan_json, fps, enabled=False,
              repair_pair_start=False, product_reference=None, repair_second_flash=False,
              repair_both_interiors=False, repair_repeated_portraits=False, repair_edge_portraits=False,
              verify_close_portraits=False, verify_tail_texture=False, verify_short_runs=False, verify_distant_runs=False,
              align_pair_prefix=False):
        close = verify_close_portraits is True
        unchanged = prior_images, images, 0
        if enabled is not True or fps != 24 or not isinstance(plan_json, str) or len(plan_json) > 262144:
            return unchanged
        clips = (prior_images, images)
        if any(not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[-1] != 3
               or not x.is_floating_point() or not 24 <= len(x) <= 144
               or min(x.shape[1:3]) < 96 for x in clips):
            return unchanged
        if prior_images.shape[1:] != images.shape[1:]:
            return unchanged
        try:
            plan = json.loads(plan_json)
            if not _silent_pair(story, plan, len(prior_images), len(images)):
                return unchanged
            from . import middle
            import cv2
        except (ImportError, ValueError, RecursionError):
            return unchanged
        rows = plan["segments"]
        if not middle.eligible(rows[1], story, exact_static=True):
            return unchanged
        if not re.search(r"(?i)\[Shot 1\]\s*(?:medium|wide)\b", story):
            return unchanged
        if re.search(r"(?i)\b(?:track\w*|pan|tilt|push|slide|speed|rotate\w*|moving|motion|"
                     r"dynamic|whip|timelapse|handheld|roll\w*|swing\w*|rapid|fast|action)\b", story):
            return unchanged
        try:
            if verify_distant_runs is True and verify_short_runs is True:
                # Every pair subcheck needs at least one jump on this exact preview grid.
                h, w = images.shape[1:3]
                if all(x[:, ::max(1,h//72), ::max(1,w//72)].detach().float().diff(dim=0)
                       .abs().mean((1,2,3)).max() < .075 for x in clips):
                    return unchanged
            if (verify_short_runs is True and close and repair_edge_portraits is True
                    and repair_pair_start is True and repair_both_interiors is True):
                result = _short_portrait_run(clips, product_reference, story, verify_tail_texture, verify_distant_runs, align_pair_prefix)
                if result:
                    return result
            if repair_edge_portraits is True:
                left = _static_edge_portrait(prior_images, product_reference, story, images, True, close, verify_tail_texture)
                right = _static_edge_portrait(images, product_reference, story, prior_images, False, close, verify_tail_texture)
                if left is not None or right is not None:
                    # Allow existing checks on the other shot, without recursive edge handling.
                    first, second, count = self.apply(
                        right if right is not None else images, left if left is not None else prior_images,
                        story, plan_json, fps, enabled=True, repair_pair_start=repair_pair_start,
                        product_reference=product_reference, repair_second_flash=repair_second_flash,
                        repair_both_interiors=repair_both_interiors,
                        repair_repeated_portraits=repair_repeated_portraits, verify_close_portraits=close, align_pair_prefix=align_pair_prefix)
                    return first, second, count + int(left is not None) + int(right is not None)
            if repair_repeated_portraits is True and repair_both_interiors is True:
                # Keep the original gates for each event. At most two passes across the pair.
                options = dict(enabled=True, repair_pair_start=repair_pair_start,
                               product_reference=product_reference, repair_second_flash=repair_second_flash,
                               repair_both_interiors=True, verify_close_portraits=close, align_pair_prefix=align_pair_prefix)
                first, second, count = self.apply(images, prior_images, story, plan_json, fps, **options)
                if count:
                    left, right, more = self.apply(second, first, story, plan_json, fps, **options)
                    return left, right, count + more
                if (isinstance(product_reference, torch.Tensor) and product_reference.ndim == 4
                        and product_reference.shape[0] == 1 and product_reference.shape[-1] == 3
                        and product_reference.is_floating_point() and min(product_reference.shape[1:3]) >= 96
                        and max(product_reference.shape[1:3]) <= 8192) and not re.search(
                    r"(?i)\b(?:prints?|printed|portraits?|characters?|drawings?|artwork|cartoons?|"
                    r"sketch\w*|painted|appears?|exits?|zoom\w*|opening|begins?|starts?|reveal\w*|flash\w*|fade\w*)\b", story
                ):
                    results = [_repeated_static_gaps(x, row, story, close) for x, row in zip(clips, rows)]
                    left, right = [item[0] if item else x for item, x in zip(results, clips)]
                    total = sum(item[1] for item in results if item)
                    heads = [i for i, item in enumerate(results) if item and item[2]]
                    if not heads:
                        return left, right, total
                    if len(heads) == 1:
                        # Commit only when the original product, portrait and boundary checks
                        # independently approve the opening on the very same shot.
                        a, b, n = self.apply(right, left, story, plan_json, fps, **options)
                        if n == 1 and ((a is not left and b is right and heads == [0])
                                       or (b is not right and a is left and heads == [1])):
                            return a, b, total + n
                return unchanged
            gaps = [_pair_gap(x, row, story, close) for x, row in zip(clips, rows)]
            if repair_pair_start is True and not any(gaps):
                result = _repair_pair_start(prior_images, product_reference, story, rows, close, align_pair_prefix)
                if result:
                    return result[0], images, result[1]
            # A one-frame flash cannot supply two independent portrait frames.
            # Require a static pair, a distinct prior tail and product-reference checks.
            if repair_second_flash is True and not any(gaps) and product_reference is not None:
                if _opening_count(images) != 1 or _opening_count(prior_images):
                    return unchanged
                left, right = plane(prior_images[-3:]), plane(images[:1])[0]
                if not np.isfinite(left).all() or not np.isfinite(right).all():
                    return unchanged
                if max(delta(left[0], left[1]), delta(left[1], left[2])) > .035:
                    return unchanged
                if min(delta(x, right) for x in left) < .21:
                    return unchanged
                result = _repair_pair_start(images, product_reference, story, rows, close, align_pair_prefix)
                if result and result[1] == 1:
                    return prior_images, result[0], 1
        except (cv2.error, OSError, ValueError, AttributeError, ImportError):
            return unchanged
        # Each confirmed interval must pass the original per-shot gates independently.
        if not any(gaps) or (all(gaps) and repair_both_interiors is not True):
            return unchanged
        outputs = list(clips)
        total = 0
        for index, gap in enumerate(gaps):
            if not gap:
                continue
            a, b = gap
            original = clips[index]
            fixed = original.clone()
            for frame in range(a, b):
                fixed[frame] = torch.lerp(original[a-1], original[b], (frame-a+1)/(b-a+1))
            outputs[index] = fixed
            total += b-a
        return outputs[0], outputs[1], total


NODE_CLASS_MAPPINGS["PPCStaticPairInterruption"] = PPCStaticPairInterruption
