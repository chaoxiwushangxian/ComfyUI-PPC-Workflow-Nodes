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

_AUTHORED_INTRO = re.compile(
    r"(?i)闪切|(?:开场|开头|片头|第一[个幅张]?画面|最初|起始|一开始|先(?!生)|开始时)"
    r"[^。！？\n<>]{0,26}(?:人物照|模特照|肖像|相片|照片|海报|人物卡|原图|露脸|面部|脸部|的脸|正脸|大头照|头像)"
    r"|(?:人物照|模特照|肖像|大头照|头像|人物卡)[^。！？\n<>]{0,14}(?:开头|开场|片头|起始|切到|切至)"
    r"|\b(?:(?:start|open|lead)(?:s|ing)?|begin(?:s|ning)?)\s+(?:with|on|from)\s+"
    r"(?:(?:an?|the|our|this|brief|short|static|still|original|full[- ]screen)\s+){0,4}"
    r"(?:photo|head[- ]?shot|host|presenter|speaker|model|narrator|face|still)\b"
    r"|\b(?:cut(?:s|ting)? from|show(?:s|ing)?|reveal(?:s|ing)?)\s+"
    r"(?:(?:the|a|his|her|their|presenter|host|speaker|model|narrator)(?:['’]s)?\s+){0,4}"
    r"(?:face|head[- ]?shot)\b"
)


def _authored_intro(text):
    """Keep requested intro inserts, excluding dialogue stripped by eligible()."""
    for hit in _AUTHORED_INTRO.finditer(text):
        before = text[max(0, hit.start() - 48):hit.start()]
        context = re.split(r'[，。！？；,.!?;\n]', before)[-1].rstrip()
        if re.search(r'(?i)(?:\b(?:no|not|never|avoid|without|don[’\x27]t|cannot|mustn[’\x27]t)(?:\s+ever)?|(?:禁止|不得|不可|不许|不要|避免|不准))$', context):
            continue
        if re.search(r'(?:禁止|不得|不可|不许|不要|避免|不准|不出现|不露|不展示|不保留|去掉|去除|删除)', hit.group()):
            continue
        return True
    return False


def eligible(segment, fps, count):
    if not isinstance(segment, dict) or type(fps) not in (float, int) or not 12 <= fps <= 60:
        return False
    if any(segment.get(k) is not False for k in (
        "visual_only", "first_frame_enabled", "carry_image", "continuation", "guide_enabled"
    )):
        return False
    if any(segment.get(k) for k in (
        "boundary_image_inherit", "last_frame_enabled", "authored_insert_windows",
        "reference_video", "source_video", "guide_video", "guide_image", "transition",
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
                and not _authored_intro(body)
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


def detect_prefix(frames, fps, *, single=False, hands=False):
    import cv2

    window = max(4, round(fps / 4))
    limit = max(2, math.floor(fps * .18))
    if len(frames) < limit + window or min(frames.shape[1:3]) < 96:
        return 0
    thumb = np.stack([cv2.resize(x, (48, 48), interpolation=cv2.INTER_AREA)
                      for x in frames[:limit + window]]).astype(np.float32) / 255
    diffs = np.abs(np.diff(thumb, axis=0)).mean((1, 2, 3))
    k = int(diffs[:limit].argmax()) + 1
    if ((k == 1 and (single is not True or diffs[0] < .24)) or diffs[k-1] < .17 or (k > 1 and diffs[:k-1].max() > .045)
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
    if k == 1:
        # One frame has no second observation. Require an independent classifier.
        try:
            path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            fs = cv2.FileStorage(path.read_text("utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            detector = cv2.CascadeClassifier()
            if not detector.read(fs.getFirstTopLevelNode()):
                return 0
            short = min(frames.shape[1:3])
            later = []
            for i, rgb in enumerate(frames[:1+window]):
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                boxes = detector.detectMultiScale(gray, 1.08, 5, minSize=(28, 28))
                if i == 0:
                    strong = [b for b in boxes if abs(b[2]/short - sizes[0]) < .10 and b[2] >= .42 * short]
                    if len(strong) != 1:
                        return 0
                else:
                    if len(boxes) and hands is not True:
                        return 0
                    later.append(boxes)
            if not _clear_following(frames[:1+window], strong[0], later, hands):
                return 0
        except (cv2.error, OSError, ValueError, AttributeError):
            return 0
    return k


def repair(images, segment, fps, *, single=False):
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
        allow = single is True and fps == 24 and not any(segment.get(key) for key in (
            "locked_first_frame", "locked_last_frame", "authored_insert", "protected_frames",
            "protected_ranges", "source_video", "reference_video", "guide_image", "guide_video",
            "transition", "authored_insert_enabled", "local_cut_frames",
        ))
        provenance = segment.get("action_provenance")
        if allow and provenance:
            allow = (isinstance(provenance, list) and len(provenance) == 1
                     and isinstance(provenance[0], dict)
                     and [provenance[0].get("source_block")] == segment["source_blocks"]
                     and all(_offscreen_action(provenance[0].get(key))
                             for key in ("original_action", "reference_mapped_action")))
        k = detect_prefix(np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8), fps, single=allow,
                          hands=allow and _two_hand_closeup(segment))
    except (ImportError, OSError, AttributeError, ValueError):
        return images, 0
    if not k:
        return images, 0
    indices = torch.linspace(k, len(images)-1, len(images), device="cpu").round().long()
    return images.index_select(0, indices.to(images.device)), k


def _offscreen_action(text):
    return (isinstance(text, str) and len(text) <= 32768 and not _PROTECTED.search(text)
            and re.search(r"(?i)\boff[- ]screen voice[- ]?over\b", text)
            and re.search(r"(?i)\bclose[- ]up\b", text)
            and not re.search(r"(?i)\b(?:walks? into|appears? on|on[- ]camera|talks? to|"
                              r"mouth|lip[s]?|smil\w*|glanc\w*|passerby|crowd|headshot|"
                              r"facial|selfie|portrait|face on|printed face|actor|host|model)\b", text))


def _two_hand_closeup(segment):
    # Require the same instruction before and after reference mapping.
    source = segment.get("action_provenance")
    if not isinstance(source, list) or len(source) != 1 or not isinstance(source[0], dict):
        return False
    texts = [source[0].get(key) for key in ("original_action", "reference_mapped_action")]
    texts.append(segment["prompt"].split("[Shot 1]")[-1].split("overall_soundscape:")[0])
    for text in texts:
        if not isinstance(text, str):
            return False
        body = re.sub(r"(?is)<d>.*?</d>", "", text)
        if not re.search(r"(?i)\b(?:two|both) hands\b", body) or re.search(
            r"(?i)\b(?:portraits?|eyes?|selfie|print(?:ed|s)?|package|packaging|poster|"
            r"illustration|drawing|sculpture|doll|photo|mannequin|mirror|reflection|"
            r"character|people|facial|head|screen recording|mask|no hands|without hands)\b", body
        ):
            return False
    return True


def _confirm_texture(frames, face, detections):
    # The alternate face cascade already confirmed a single large opening portrait
    # and returned no hits in the next six frames. Require independent eye evidence.
    import cv2
    x, y, w, h = map(int, face)
    if w < .55 * min(frames.shape[1:3]) or len(detections) != 6:
        return False
    if any(len(boxes) > 2 or any(b[2] > .60 * w for b in boxes) for boxes in detections):
        return False
    # Do not relax the check for a moving or approaching face.
    track = [max(boxes, key=lambda b: b[2]) for boxes in detections if len(boxes)]
    if len(track) < 4 or np.ptp(track, axis=0).max() > .08 * w:
        return False
    if not _secondary_clear(frames, detections):
        return False
    # Require persistent high-contrast overlay strokes across the cut overlapping
    # the eye region of the questionable texture, not the opening eyes.
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames])
    dark = cv2.dilate((gray.max(0) < 90).astype(np.uint8), np.ones((7, 7), np.uint8))
    strokes = (gray.min(0) > 165) & (dark > 0)
    if strokes.sum() < 35:
        return False
    u, v, dx, dy = cv2.boundingRect(strokes.astype(np.uint8))
    if dx < 2.5 * dy or dx < .18 * gray.shape[2] or v+dy > y+.22*h:
        return False
    for a, b, c, d in track:
        if not (a <= u + dx/2 <= a+c and b+.18*d <= v+dy/2 <= b+.55*d):
            return False
    path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
    fs = cv2.FileStorage(path.read_text("utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    detector = cv2.CascadeClassifier()
    if not detector.read(fs.getFirstTopLevelNode()):
        return False
    for i, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        hits = detector.detectMultiScale(gray, 1.08, 5, minSize=(14, 14))
        if i:
            if len(hits):
                return False
            continue
        if len(hits) != 2:
            return False
        left, right = sorted([(a + c/2, b + d/2) for a, b, c, d in hits])
        if not (.23*w <= right[0]-left[0] <= .60*w and abs(left[1]-right[1]) < .1*h
                and x < left[0] < x+w/2 < right[0] < x+w
                and all(y+.18*h <= row <= y+.55*h for _, row in (left, right))):
            return False
    return True


def _clear_following(frames, face, detections, hands):
    import cv2
    if any(map(len, detections)):
        return hands is True and _confirm_texture(frames, face, detections)
    # Catch small faces missed by the first pass in dimly lit medium shots.
    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
    fs = cv2.FileStorage(path.read_text("utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    detector = cv2.CascadeClassifier()
    if not detector.read(fs.getFirstTopLevelNode()):
        return False
    for rgb in frames[1:]:
        gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if len(detector.detectMultiScale(gray, 1.04, 4, minSize=(24, 24))):
            return False
    return True


def _secondary_clear(frames, detections):
    """Every secondary hit must stay localized and fail a close-up face check."""
    import cv2
    extra = []
    for i, boxes in enumerate(detections):
        if len(boxes) != 2:
            continue
        primary, candidate = sorted(boxes, key=lambda item: item[2], reverse=True)
        u, v, w, h = map(int, primary)
        a, b, c, d = map(int, candidate)
        if not (0 < c <= .5*w and 0 < d <= .5*h and u <= a and a+c <= u+w
                and v+h <= b <= v+1.5*h):
            return False
        extra.append((i, a, b, c, d))
    if not extra:
        return True
    if len(extra) < 4 or extra[-1][0] - extra[0][0] != len(extra)-1:
        return False
    pos = np.asarray(extra, dtype=float)[:, 1:]
    centers = pos[:, :2] + .5 * pos[:, 2:]
    limit = min(3.0, .10 * pos[:, 2:].min())
    if np.ptp(pos, axis=0).max() > limit or np.ptp(centers, axis=0).max() > limit:
        return False
    eyes = []
    for variant in ("eye", "eye_tree_eyeglasses"):
        path = Path(cv2.data.haarcascades) / ("haarcascade_" + variant + ".xml")
        fs = cv2.FileStorage(path.read_text("utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        detector = cv2.CascadeClassifier()
        if not detector.read(fs.getFirstTopLevelNode()):
            return False
        eyes.append(detector)
    for i, a, b, c, d in extra:
        pad = max(c, d) // 2
        if a < pad or b < pad or a+c+pad > frames.shape[2] or b+d+pad > frames.shape[1]:
            return False
        roi = frames[i+1, b-pad:b+d+pad, a-pad:a+c+pad]
        gray = cv2.cvtColor(cv2.resize(roi, (160, 160), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2GRAY)
        for image in (gray, cv2.equalizeHist(gray)):
            if any(len(det.detectMultiScale(image, 1.06, 4, minSize=(12, 12))) for det in eyes):
                return False
    return True
