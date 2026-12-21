"""Local evaluation of packaging flashes on a return to a speaking subject. Input: uint8 gray frames."""

import re
from pathlib import Path as P
import numpy as np

try:
    import cv2
except (ImportError, OSError):
    cv2 = None


def bands(y):
    gradient = cv2.Sobel(y, cv2.CV_16S, 1, 0, ksize=3)
    strokes = (np.abs(gradient) > 120).astype(np.uint8)
    dense = cv2.boxFilter(strokes, cv2.CV_32F, (21, 5)) > 0.37
    blobs = cv2.morphologyEx(
        dense.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 11), np.uint8)
    )
    boxes = cv2.connectedComponentsWithStats(blobs)[2][1:]
    return [
        (int(x), int(v), int(w), int(h))
        for x, v, w, h, area in boxes
        if w >= 38 and w >= h * 2 and h >= 3 and area >= 100
    ]


def detector3():
    fs = cv2.FileStorage(
        P(cv2.data.haarcascades + "haarcascade_frontalface_alt.xml").read_text("utf8"),
        cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
    )
    det = cv2.CascadeClassifier()
    if not det.read(fs.getFirstTopLevelNode()):
        raise ValueError("Unavailable cascade")
    return det


def detector():
    fs = cv2.FileStorage(
        P(cv2.data.haarcascades + "haarcascade_frontalface_default.xml").read_text(
            "utf8"
        ),
        cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
    )
    det = cv2.CascadeClassifier()
    if not det.read(fs.getFirstTopLevelNode()):
        raise ValueError("Unavailable cascade")
    return det


def intent(s):
    if (
        s.get("c1_authored_cut_v1") is not True
        or s.get("native_audio") is not True
        or s.get("keep_start") != 0
        or not s.get("output_start")
        or len(s.get("source_blocks", [])) != 1
        or any(
            s.get(k) is not False
            for k in (
                "visual_only",
                "continuation",
                "guide_enabled",
                "first_frame_enabled",
                "carry_image",
                "boundary_image_inherit",
            )
        )
        or any(
            s.get(k)
            for k in (
                "last_frame_enabled",
                "reference_video", "source_video", "guide_video", "guide_image", "transition",
                "authored_insert_windows",
                "authored_shot_windows",
                "same_take_group",
                "internal_split_origin",
                "raw_passthrough",
            )
        )
        or (s.get("boundary_image_policy_v1") or {}).get("reason")
        != "explicit_camera_or_scene_change"
    ):
        return False
    ids = s.get("identity_subjects", [])
    if len(ids) != 1 or s.get("subject_roles", {}).get(ids[0]) != "person":
        return False
    units = s.get("speaker_units", [])
    if len(units) != 1 or units[0].get("subject") != ids[0]:
        return False
    prompt = s.get("prompt", "")
    if re.findall(r"(?i)\[shot \d+\]", prompt) != ["[Shot 1]"]:
        return False
    body = prompt.split("[Shot 1]")[1].split("overall_soundscape:")[0]
    body = re.sub(r"(?is)<d>.*?</d>", "", body)
    if re.search(
        r"(?i)</?d>|first.frame|opening.frame|insert|cutaway|montage|picture.in.picture|title.card|photograph|poster|certificate|illustration|flashback|flash.cut|package|packaging|label|logo|bar.?code|product|quick.cut|whip.pan|off.screen|voice.over|reflection|mirror|split.screen|transition|先展示|包装|插入|定格开场|闪回|证书",
        body,
    ):
        return False
    return (
        bool(re.search(r"(?i)\bhard cut to (?:a |the )?medium shot\b", body[:170]))
        and body.count("<Subject " + ids[0] + ">") >= 1
        and len(re.findall(r"(?i)\bcut\b", body)) == 1
    )


def probe(x, s, fps):
    if not scope(s) or not 20 <= fps <= 60 or len(x) < round(fps * 1.5):
        return 0
    n = round(fps * 0.1)
    length = round(0.5 * fps)
    thumbs = (
        np.stack(
            [
                cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA)
                for f in x[: n + length]
            ]
        ).astype(float)
        / 255
    )
    changes = np.abs(np.diff(thumbs, axis=0)).mean((1, 2))
    k = 1 + int(np.argmax(changes[:n]))
    if (
        k < 2
        or changes[k - 1] < 0.2
        or changes[: k - 1].max() > 0.04
        or changes[k : k + 5].max() > 0.04
    ):
        return 0
    if (
        min(len(bands(f)) for f in x[:k]) < 5
        or max(len(bands(f)) for f in x[k : k + 5]) > 2
    ):
        return 0
    det = detector3()

    def faces(f):
        return det.detectMultiScale(f, 1.06, 5, minSize=(50, 50))

    if any(len(faces(f)) for f in x[:k]):
        return 0
    hits = []
    for f in x[k : k + length]:
        z = faces(f)
        if len(z) > 1:
            return 0
        if len(z):
            u, v, w, h = z[0]
            hits.append([u + w / 2, v + h / 2, w])
    if len(hits) < 3 or np.ptp(hits, axis=0).max() > 0.65 * np.median(hits, axis=0)[2]:
        return 0
    return k if centered(hits, x[0].shape[1]) else 0


def scope(s):
    if not isinstance(s, dict):
        return False
    try:
        if (
            not isinstance(s.get("source_blocks"), list)
            or not isinstance(s.get("speaker_units"), list)
            or not isinstance(s.get("bindings"), list)
        ):
            return False
        if not intent(s) or type(s["output_start"]) != int or s["output_start"] <= 0:
            return False
        actor = s["identity_subjects"][0]
        if s.get("declared_subjects") != [actor] or s.get("subject_roles") != {
            actor: "person"
        }:
            return False
        refs = s.get("bindings")
        if not all(
            isinstance(r, dict)
            and isinstance(r.get("subject_ids"), list)
            and isinstance(r.get("subject_roles"), list)
            for r in refs
        ):
            return False
        if not any(actor in r.get("subject_ids", []) for r in refs):
            return False
        if any(any(i != actor for i in r.get("subject_ids", [])) for r in refs):
            return False
        if any(
            "person" in r.get("subject_roles", []) and r.get("subject_ids") != [actor]
            for r in refs
        ):
            return False
        if re.search(
            r"(?i)录屏|播放器|截图原样|原图原样|screen recording|screen capture|locked first frame|show the interface",
            s["prompt"],
        ):
            return False
        body = s["prompt"].split("[Shot 1]")[1].split("overall_soundscape:")[0]
        body = re.sub(r"(?is)<d>.*?</d>", "", body)
        body = re.sub(r"[-_ ]+", " ", body.lower())
        if re.search(
            r"\b(?:begins? with|opens? (?:on|with)|starts? (?:on|with)|first (?:shot|image|frames?)|opening (?:view|image|shot)|briefly (?:show|display)|splash screen|still image|freeze frame|on screen (?:graphic|card)|two people|second person|another person|both speakers|cut to black)\b|开场|开头|首帧|片头|先看|先给|先拍|先放|先出现|先呈现|展示图|过场|画中画|双人|两人|另一人",
            body,
        ):
            return False
        return True
    except (KeyError, IndexError, TypeError, AttributeError):
        return False


def normalize(z):
    h, w = z.shape[1:]
    # preserve geometry, including wider shots
    scale = min(782 / h, 1080 / w)
    return np.stack(
        [
            cv2.resize(
                f,
                (round(w * scale), round(h * scale)),
                interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR,
            )
            for f in z
        ]
    )


def overlay(x, k):
    # Only allow persistent black and white glyphs crossing the boundary
    arr = x[[0, k - 1, k, k + 1]]
    bright = np.min(arr, axis=0) > 185
    dark = np.max(arr, axis=0) < 68
    thick = cv2.dilate(dark.astype("uint8"), np.ones((7, 7), "uint8"))
    same = bright & (thick > 0)
    density = cv2.boxFilter(same.astype("float32"), -1, (33, 9))
    lines = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(
            (density > 0.05).astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 31), "uint8")
        )
    )[2][1:]
    return [
        (int(l), int(t), int(w), int(h))
        for l, t, w, h, size in lines
        if w > 0.19 * x.shape[2] and 6 <= h < 0.15 * x.shape[1] and w > h * 3
    ]


def safe(z, s, fps=24):
    if not scope(s) or len(z) < round(1.5 * fps) or not 20 <= fps <= 60:
        return 0

    n = round(fps * 0.1) + round(0.5 * fps)
    short = [cv2.resize(f, (432, 782), interpolation=cv2.INTER_AREA) for f in z[:n]]
    return probe(short + [short[-1]] * (len(z) - n), s, fps)


def early(z, s, fps=24):
    if not scope(s) or not 20 <= fps <= 60 or len(z) < round(1.5 * fps):
        return 0
    if z.shape[2] > z.shape[1]:
        return safe(z, s, fps)
    n = round(0.1 * fps)
    length = round(0.5 * fps)
    first = normalize(z[: n + 1])
    thumbs = (
        np.stack(
            [cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA) for f in first]
        ).astype(float)
        / 255
    )
    delta = np.abs(np.diff(thumbs, axis=0)).mean((1, 2))
    k = 1 + int(np.argmax(delta))
    if k < 2 or delta[k - 1] < 0.2 or delta[: k - 1].max() > 0.04:
        return 0
    x = np.concatenate((first, normalize(z[n + 1 : n + length])))
    finder = LocalFaces()
    return detect(x, s, fps, finder) or retry(x, s, fps, finder)


class LocalFaces:
    def __init__(self):
        self.frame = None
        self.det = None

    def detectMultiScale(self, f, *args, **kwargs):
        if self.frame is None or not np.array_equal(f, self.frame):
            if self.det is None:
                self.det = detector3()
            self.boxes = self.det.detectMultiScale(f, *args, **kwargs)
            self.frame = f
        return self.boxes


def detect(x, s, fps, det, *, single=False):
    n = round(fps * 0.1)
    length = round(0.5 * fps)

    def edges(f):
        return [r for r in bands(f) if r[1] < 0.80 * f.shape[0]]

    thumbs = (
        np.stack(
            [
                cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA)
                for f in x[: n + length]
            ]
        ).astype(float)
        / 255
    )
    changes = np.abs(np.diff(thumbs, axis=0)).mean((1, 2))
    k = 1 + int(np.argmax(changes[:n]))
    if (
        (k < 2 and single is not True)
        or changes[k - 1] < 0.2
        or (k > 1 and changes[: k - 1].max() > 0.04)
        or changes[k : k + 5].max() > 0.04
    ):
        return 0
    if any(
        len(b) < 5 or np.ptp([r[1] for r in b]) < 0.22 * x.shape[1]
        for b in map(edges, x[:k])
    ):
        return 0
    if max(len(edges(f)) for f in x[k : k + 5]) > 2:
        return 0

    def faces(f):
        return det.detectMultiScale(f, 1.06, 5, minSize=(50, 50))

    if any(len(faces(f)) for f in x[:k]):
        return 0
    hits = []
    for f in x[k : k + length]:
        z = faces(f)
        if len(z) > 1:
            return 0
        if len(z):
            u, v, w, h = z[0]
            hits.append([u + w / 2, v + h / 2, w])
    if len(hits) < 3 or np.ptp(hits, axis=0).max() > 0.65 * np.median(hits, axis=0)[2]:
        return 0
    return k if centered(hits, x.shape[2]) else 0


def retry(x, s, fps, det):
    n = round(fps * 0.1)
    round(0.5 * fps)
    thumbs = (
        np.stack(
            [cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA) for f in x]
        ).astype(float)
        / 255
    )
    changes = np.abs(np.diff(thumbs, axis=0)).mean((1, 2))
    k = 1 + int(np.argmax(changes[:n]))
    if (
        k < 2
        or changes[k - 1] < 0.2
        or changes[: k - 1].max() > 0.04
        or changes[k : k + 5].max() > 0.04
    ):
        return 0
    lines = overlay(x, k)
    if not 1 <= len(lines) <= 2:
        return 0

    def printed(f):
        return [
            r
            for r in bands(f)
            if not any(
                u - 8 <= r[0] + r[2] / 2 <= u + w + 8
                and v - 8 <= r[1] + r[3] / 2 <= v + h + 8
                for u, v, w, h in lines
            )
        ]

    for f in x[:k]:
        boxes = printed(f)
        if len(boxes) < 3:
            return 0
        # Require three separate rows and two columns after removing the fixed label.
        if len(boxes) == 3:
            ys = sorted(b[1] + b[3] / 2 for b in boxes)
            if (
                min(np.diff(ys)) < 0.1 * f.shape[0]
                or max(ys) - min(ys) < 0.32 * f.shape[0]
            ):
                return 0
            if (
                min(r[2] for r in boxes) < 0.1 * f.shape[1]
                or max(r[2] for r in boxes) < 0.16 * f.shape[1]
            ):
                return 0
            if not any(
                0.18 * f.shape[0] < v < 0.65 * f.shape[0] for _, v, _, _ in lines
            ):
                return 0
        if (
            np.ptp([b[1] for b in boxes]) < 0.28 * f.shape[0]
            or np.ptp([b[0] for b in boxes]) < 0.20 * f.shape[1]
        ):
            return 0
    if distributed_print(x[k : k + 5], printed):
        return 0

    hits = []
    for i, f in enumerate(x):
        faces = det.detectMultiScale(f, 1.06, 5, minSize=(50, 50))
        if len(faces) > 1:
            return 0
        if not len(faces):
            continue
        l, t, w, h = faces[0]
        if any(
            v >= 0.77 * f.shape[0]
            and t >= 0.78 * f.shape[0]
            and u <= l + w / 2 <= u + width
            and t <= v + height / 2 <= t + h
            for u, v, width, height in lines
        ):
            continue
        if i < k:
            return 0
        hits.append([l + w / 2, t + h / 2, w])
    if len(hits) < 3 or np.ptp(hits, axis=0).max() > 0.65 * np.median(hits, axis=0)[2]:
        return 0
    return k if centered(hits, x.shape[2]) else 0


def late(z, s, fps=24):
    if (
        not scope(s)
        or not 20 <= fps <= 60
        or len(z) < round(1.5 * fps)
        or z.shape[2] > z.shape[1]
    ):
        return 0
    n = round(0.1 * fps)
    x = normalize(z[: n + 5])

    def thumbs(seq):
        return (
            np.stack(
                [cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA) for f in seq]
            ).astype(float)
            / 255
        )

    diff = np.abs(np.diff(thumbs(x), axis=0)).mean((1, 2))
    k = 1 + int(np.argmax(diff[:n]))
    if k < 2 or k > fps * 0.101 or diff[k - 1] < 0.2 or diff[: k - 1].max() > 0.04:
        return 0
    lines = overlay(x, k)
    if len(lines) != 1:
        return 0
    u, v, w, h = lines[0]
    if not 0.19 * x.shape[1] < v < 0.64 * x.shape[1]:
        return 0

    def printed(f):
        return [
            r
            for r in bands(f)
            if not (
                u - 8 <= r[0] + r[2] / 2 <= u + w + 8
                and v - 8 <= r[1] + r[3] / 2 <= v + h + 8
            )
        ]

    for f in x[:k]:
        b = printed(f)
        if (
            len(b) < 5
            or np.ptp([r[1] for r in b]) < 0.22 * f.shape[0]
            or np.ptp([r[0] for r in b]) < 0.18 * f.shape[1]
        ):
            return 0
    if distributed_print(x[k : k + 5], printed):
        return 0
    samples = [round(t * fps) for t in (0.7, 0.825, 0.95, 1.075)]
    tail = thumbs(z[k : samples[-1] + 1])
    if np.abs(np.diff(tail, axis=0)).mean((1, 2)).max() > 0.045:
        return 0
    ds = detector3(), detector()

    def face(f):
        small = cv2.resize(f, None, fx=0.65, fy=0.65, interpolation=cv2.INTER_AREA)
        return [d.detectMultiScale(small, 1.06, 5, minSize=(32, 32)) for d in ds]

    for f in x[:k]:
        if any(len(a) for a in face(f)):
            return 0
        for l, t, b, c in ds[0].detectMultiScale(f, 1.06, 5, minSize=(50, 50)):
            if not (
                u <= l + b / 2 <= u + w and v <= t + c / 2 <= v + h and h >= 0.45 * c
            ):
                return 0
    hits = []
    for f in normalize(z[samples]):
        pair = face(f)
        if any(len(a) > 1 for a in pair):
            return 0
        if not all(len(a) for a in pair):
            continue
        centers = np.array([[l + w / 2, t + h / 2, w] for ((l, t, w, h),) in pair])
        if np.ptp(centers, axis=0).max() > 0.25 * centers[:, 2].mean():
            return 0
        hits.append(centers.mean(axis=0))
    if len(hits) < 3 or np.ptp(hits, axis=0).max() > 0.55 * np.median(hits, axis=0)[2]:
        return 0
    return k if centered(hits, round(x.shape[2] * 0.65)) else 0


def guarded(z, s, fps=24):
    if (
        cv2 is None
        or not isinstance(z, np.ndarray)
        or z.ndim != 3
        or z.dtype != np.uint8
        or min(z.shape[1:]) < 180
    ):
        return 0
    if not isinstance(fps, (int, float)) or not 20 <= fps <= 60 or not scope(s):
        return 0
    if not continuous(z, fps):
        return 0
    return early(z, s, fps) or late(z, s, fps)


def continuous(z, fps):
    # Never repair an ambiguous sequence with a second abrupt transition.
    limit = round(0.1 * fps)

    def small(f):
        return cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)

    prev = small(z[0])
    found = False
    for i in range(1, min(len(z), round(fps * 1.1) + 1)):
        cur = small(z[i])
        delta = float(np.mean(np.abs(cur - prev))) / 255
        if delta > 0.07:
            if found or i == 1 or i > limit:
                return False
            found = True
        if i == limit and not found:
            return False
        prev = cur
    return found


def distributed_print(frames, printed):
    # A local detail low in the frame must not count as multiple printed regions.
    # Preserve rejection of a broad panel or several isolated text clusters.
    for f in frames:
        boxes = printed(f)
        if len(boxes) <= 2:
            continue
        bottom = [r for r in boxes if r[1] >= 0.84 * f.shape[0]]
        if len(boxes) - len(bottom) > 2 or not bottom:
            return True
        if (
            max(x + w for x, y, w, h in bottom) - min(x for x, y, w, h in bottom)
            > 0.21 * f.shape[1]
        ):
            return True
        if (
            max(y + h for x, y, w, h in bottom) - min(y for x, y, w, h in bottom)
            > 0.12 * f.shape[0]
        ):
            return True
    return False


def centered(hits, width):
    # Conservative eligibility for a centered, single-speaker medium return.
    return 1 / 3 <= np.median(hits, axis=0)[0] / width <= 2 / 3


def choose(frames, k):
    n = len(frames)
    ids = np.rint(np.linspace(k, n - 1, n)).astype(int)
    if k == 0:
        return ids, ids, [], []
    cuts = np.flatnonzero(np.diff(ids) == 0) + 1
    small = np.stack(
        [cv2.resize(f, (96, 160), interpolation=cv2.INTER_AREA) for f in frames[k:]]
    ).astype(np.float32)
    delta = np.abs(np.diff(small, axis=0))
    cost = delta.mean((1, 2)) + 0.5 * delta.reshape(len(delta), 8, 20, 6, 16).mean(
        (2, 4)
    ).max((1, 2))
    cost = np.r_[cost[0], np.maximum(cost[1:], cost[:-1]), cost[-1]]
    before = []
    after = []
    selected = []
    for j, b in enumerate(cuts):
        # Shift within the current quarter interval, keeping timestamps within one frame.
        radius = min(5, (n // k) // 4)
        valid = [
            t
            for t in range(b - radius, b + radius + 1)
            if 2 <= t < n - 1 and 0 <= t - j - 1 < len(cost)
        ]
        if b not in valid:
            return ids, ids, [], []
        t = min(valid, key=lambda i: cost[i - j - 1] + 0.1 * abs(i - b))
        before.append(float(cost[b - j - 1]))
        after.append(float(cost[t - j - 1]))
        selected.append(t)
    if min(np.diff([0] + selected + [n])) < 2:
        return ids, ids, [], []
    result = np.arange(k, k + n)
    for i in selected:
        result[i:] -= 1
    if result[0] != k or result[-1] != n - 1 or np.abs(result - ids).max() > 1:
        return ids, ids, [], []
    if set(result) != set(range(k, n)) or not np.isin(np.diff(result), [0, 1]).all():
        return ids, ids, [], []
    return ids, result, before, after


def repair_return(images, segment, fps, *, single=False):
    import torch

    if (
        cv2 is None
        or not scope(segment)
        or not isinstance(images, torch.Tensor)
        or images.ndim != 4
        or images.shape[-1] != 3
        or not images.is_floating_point()
    ):
        return images, 0
    if (
        type(fps) not in (int, float)
        or not 20 <= fps <= 60
        or min(images.shape[1:3]) < 180
    ):
        return images, 0
    if len(images) != segment.get("keep_count") or len(images) < round(1.5 * fps):
        return images, 0

    def gray(f):
        rgb = (
            f.detach()
            .to(device="cpu", dtype=torch.float32)
            .mul(255)
            .round_()
            .clamp_(0, 255)
            .byte()
            .numpy()
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    try:
        head = np.stack([gray(f) for f in images[: round(1.5 * fps)]])
        k = guarded(head, segment, fps)
        if not k and single is True:
            from .single_flash import printed_return
            if printed_return(head, segment, fps):
                from .prefix_motion import smooth_prefix
                fixed = smooth_prefix(images, 1, None, speaking=True)
                if fixed is not None:
                    return fixed, 1
        if not k:
            return images, 0
        small = np.stack(
            [
                cv2.resize(
                    head[i] if i < len(head) else gray(f),
                    (96, 160),
                    interpolation=cv2.INTER_AREA,
                )
                for i, f in enumerate(images)
            ]
        )
        _, ids, _, _ = choose(small, k)
    except (
        cv2.error,
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        AssertionError,
    ):
        return images, 0
    return images.index_select(
        0, torch.as_tensor(ids, device=images.device, dtype=torch.long)
    ), k
