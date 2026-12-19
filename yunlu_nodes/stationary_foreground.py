"""Optional local hold for a locked portrait shot with an explicitly stationary foreground."""
import json


def _segment_ok(data, count):
    if not isinstance(data, str) or len(data) > 131072:
        return False
    try:
        m = json.loads(data)
        if not isinstance(m, dict):
            return False
        k = m["shot"]
        if type(k) is not int or k < 1 or m["segment_index"] != k:
            return False
        if any(type(m[n]) is not int or m[n] != count for n in ("keep_count", "model_frames")):
            return False
        if m["keep_start"] != 0 or m["output_start"] <= 0 or m["source_blocks"] != [k]:
            return False
        if not all(m[n] is True for n in ("boundary_image_inherit", "first_frame_enabled", "native_audio")):
            return False
        if not all(m[n] is False for n in ("guide_enabled", "continuation", "visual_only")):
            return False
        if any(m.get(n) for n in ("authored_insert_windows", "last_frame_enabled", "crop_source",
                                 "same_take_group", "internal_split_origin", "carry_image",
                                 "raw_passthrough", "authored_shot_windows")):
            return False
        unit, = m["speaker_units"]
        return (unit["source_block"] == k and m["identity_subjects"] == [unit["subject"]]
                and m["declared_subjects"] == m["identity_subjects"]
                and m["boundary_image_policy_v1"]["reason"] == "explicit_previous_boundary_geometry")
    except (ValueError, KeyError, TypeError, RecursionError):
        return False


def _path(d, lo, hi, radius=1):
    import cv2
    import numpy as np
    # Find a continuous path with minimum temporal change, penalizing high-contrast crossings.
    a = d[lo:hi].astype("float32")
    cost = cv2.blur(a, (3 if radius == 1 else 9, 3)) ** 1.5 + np.abs(np.arange(len(a))[:, None] + lo - 204) * .24
    cost += (a > 85) * 1e6 + (a > 40) * 3000
    v, path = cost[:, 0], []
    for i in range(1, a.shape[1]):
        z = np.pad(v, radius, constant_values=np.inf)
        penalty = 2 if radius == 1 else 8
        opts = np.stack([z[radius+j:radius+j+len(v)] + penalty * j * j
                         for j in range(-radius, radius + 1)])
        path.append(opts.argmin(0) - radius)
        v = cost[:, i] + opts.min(0)
    k = v.argmin()
    line = [k]
    for row in path[::-1]:
        k += row[k]
        line.append(k)
    return np.array(line[::-1]) + lo


def _find(frames, original, separate_motion=False):
    import cv2
    import numpy as np
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in frames]
    y = np.stack([cv2.GaussianBlur(x, (5, 5), 1) for x in gray])
    diff = np.abs(y.astype(np.int16) - np.median(y[:3], axis=0).astype(np.int16))
    if np.max(np.mean(diff > 24, axis=(1, 2))) > .45:
        return None
    d = np.abs(frames.astype(np.int16) - frames[0]).max(axis=(0, 3))
    if max(np.mean(d[:80, :45] > 16), np.mean(d[:80, -45:] > 16)) > .03:
        return None
    if np.max(np.mean(d[:95].reshape(95, 12, 15) > 25, axis=(0, 2))[[0, 1, 10, 11]]) > .025:
        return None
    areas = []
    for frame in diff:
        mask = cv2.morphologyEx((frame[208:] > 19).astype('uint8'), cv2.MORPH_CLOSE,
                                np.ones((5, 5), 'uint8'))
        areas.append(cv2.connectedComponentsWithStats(mask)[2][1:, 4].max(initial=0))
    hit = next((i for i in range(len(areas) - 3) if min(areas[i:i+4]) >= 200), None)
    if hit is None or hit < 5:
        return None
    from pathlib import Path
    data = Path(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml').read_text('utf8')
    storage = cv2.FileStorage(data, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    detector = cv2.CascadeClassifier()
    detector.read(storage.getFirstTopLevelNode())
    storage.release()
    if detector.empty():
        return None
    centers = []
    bottom = 0
    for index, frame in enumerate(gray):
        faces = detector.detectMultiScale(frame, 1.1, 5, minSize=(28, 28))
        scale = 1
        if len(faces) != 1:
            # Ambiguous thumbnail detections need a higher resolution check.
            image = original[index].detach().float().cpu().numpy()
            larger = cv2.resize(image, (270, 480), interpolation=cv2.INTER_AREA)
            mono = cv2.cvtColor(np.rint(larger * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            faces = detector.detectMultiScale(mono, 1.12, 6, minSize=(42, 42))
            if len(faces) != 1:
                return None
            scale = 1.5
        x, y0, w, h = faces[0]
        centers.append((int((y0 + h / 2) / scale), int((x + w / 2) / scale)))
        bottom = max(bottom, int(np.ceil((y0 + h) / scale)))
    if bottom > 153:
        return None
    lo = bottom + 12
    # Avoid paths below the moving object, even if the table edge itself is quiet.
    mass = cv2.blur((d > 64).astype('float32'), (9, 9))
    energy = (mass > .18).sum(axis=1)
    peak = 192 + int(np.argmax(energy[192:]))
    candidates = []
    region = (mass > .18) & (np.arange(320)[:, None] >= peak - 18)
    for top in sorted(set(min(223, peak - i) for i in (-40, 5, 12, 20, 90))):
        if top <= lo + 12:
            continue
        s = _path(d, lo, top)
        v = d[s, np.arange(180)]
        cover = np.sum(region & (np.arange(320)[:, None] >= s + 3)) / max(1, region.sum())
        if cover > .96 and np.quantile(v, .95) <= 40 and v.max() <= 85:
            # Require a quiet join above the changed foreground.
            residual = np.sum((np.arange(320)[:, None] < s + 3) & (np.arange(320)[:, None] >= 208) & (d > 32))
            candidates.append((residual, np.mean(v), s))
    if candidates:
        return min(candidates, key=lambda c: c[:2])[2]
    width = original.shape[2]
    line = _fine_path(d, lo, region, width)
    if line is not None or separate_motion is not True:
        return line
    return _separate_path(d, lo, region, width, centers)


def _separate_path(d, lo, region, width, centers):
    """Keep head-connected motion above the blend on a locked shot."""
    import cv2
    import numpy as np
    if not 540 <= width <= 1440 or lo + 12 >= 205 or not centers:
        return None
    motion = cv2.blur((d > 64).astype("float32"), (9, 9)) > .18
    _, labels = cv2.connectedComponents(motion.astype("uint8"))
    face = int(labels[centers[0]])
    if not face or any(labels[center] != face for center in centers):
        return None
    upper = labels == face
    if upper[192:].any() or not (upper & region).any():
        return None
    lower = region & ~upper
    if lower[208:].sum() < 200 or lower.sum() < .8 * region.sum():
        return None
    high = cv2.resize(d.astype("float32"), (width, 320), interpolation=cv2.INTER_LINEAR)
    blocked = cv2.dilate(upper.astype("uint8"), np.ones((5, 3), np.uint8))
    cost = high.copy()
    cost[cv2.resize(blocked, (width, 320), interpolation=cv2.INTER_NEAREST) > 0] = 255
    s = _path(cost, lo, 205, radius=3)
    v = high[s, np.arange(width)]
    if np.quantile(v, .95) > 40 or v.max() > 85:
        return None
    line = cv2.resize(s.astype("float32")[None, :], (180, 1), interpolation=cv2.INTER_AREA)
    y = np.arange(320)[:, None]
    if np.any(upper & (y > line - 5)) or np.any(lower[208:] & (y[208:] < line + 3)):
        return None
    if np.sum(lower & (y >= line + 3)) <= .96 * lower.sum():
        return None
    return s


def _fine_path(d, lo, region, width):
    """Try a finer horizontal grid around moving sleeves on a locked shot."""
    import cv2
    import numpy as np
    if not 540 <= width <= 1440 or not region.any() or lo + 12 >= 205:
        return None
    # Evaluate at every output column, including the steep parts of the path.
    high = cv2.resize(d.astype('float32'), (width, 320), interpolation=cv2.INTER_LINEAR)
    s = _path(high, lo, 205, radius=3)
    v = high[s, np.arange(width)]
    if np.quantile(v, .95) > 40 or v.max() > 85:
        return None
    line = cv2.resize(s.astype('float32')[None, :], (180, 1), interpolation=cv2.INTER_AREA)
    y = np.arange(320)[:, None]
    if np.sum(region & (y >= line + 3)) <= .96 * region.sum():
        return None

    return s


class PPCStationaryForeground:
    CATEGORY = "PPC/video"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "BOOLEAN")
    RETURN_NAMES = ("images", "changed")
    DESCRIPTION = ("Hold the lower region of a single locked upright shot. Only authorize when "
                   "hands and objects must remain still and no effects, text or actions cross the area.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "segment_json": ("STRING", {"forceInput": True}),
                             "stationary_authorized": ("BOOLEAN", {"default": False}),
                             "enabled": ("BOOLEAN", {"default": False})},
                "optional": {"separate_motion": ("BOOLEAN", {"default": False})}}

    def apply(self, images, segment_json, stationary_authorized=False, enabled=False, separate_motion=False):
        if enabled is not True or stationary_authorized is not True:
            return images, False
        try:
            import cv2
            import numpy as np
            import torch
        except ImportError:
            return images, False
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or not images.is_floating_point():
            return images, False
        n, h, w, channels = images.shape
        if not (channels == 3 and 12 <= n <= 120 and h >= 320 and .48 < w/h < .66):
            return images, False
        if images.numel() * images.element_size() > 768 * 1024**2 or not _segment_ok(segment_json, n):
            return images, False
        try:
            frames = []
            for frame in images:
                a = frame.detach().to(device="cpu", dtype=torch.float32).numpy()
                small = cv2.resize(a, (180, 320), interpolation=cv2.INTER_AREA)
                if not np.isfinite(small).all() or small.min() < -.001 or small.max() > 1.001:
                    return images, False
                frames.append(np.rint(small * 255).clip(0, 255).astype(np.uint8))
            s = _find(np.stack(frames), images, separate_motion)
            if s is None:
                return images, False
            line = cv2.resize(s.astype(np.float32)[None, :], (w, 1)) * h / 320
        except (OSError, cv2.error, AttributeError, ValueError):
            return images, False
        lo, hi = int(line.min() - h * .011), int(line.max() + h * .011)
        a = np.clip((np.arange(lo, hi, dtype=np.float32)[:, None] - line) / (.018 * h) + .5, 0, 1)
        alpha = torch.as_tensor(a * a * (3 - 2*a), device=images.device, dtype=images.dtype).unsqueeze(-1)
        out = images.clone()
        out[1:, hi:] = images[0, hi:]
        out[1:, lo:hi].lerp_(images[0, lo:hi], alpha)
        return out, True


NODE_CLASS_MAPPINGS = {"PPCStationaryForeground": PPCStationaryForeground}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCStationaryForeground": "PPC Stationary Foreground"}
