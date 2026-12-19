import re


def _select(frames, prompt, demand=True):
    import cv2
    import numpy as np

    last = len(frames) - 1

    def stop(reason):
        return last, reason

    if (
        demand is not True
        or last < 11
        or not isinstance(prompt, str)
        or not prompt.strip()
    ):
        return stop("scope")
    if re.search(
        r"subtitles?|captions?|text (?:on|overlay)|on.screen text|titl[eé]|lower.third|lettering|typography|watermark|placard|signage|labels?|logo|packaging|printed|written|first.frame|last.frame|keyframe|\btext\b|\btitle\b|\bbanner\b|signboard|numbers? on|print|brand|slogan|product|商品|产品|显示屏|字幕|文字|贴纸|标题|招牌|标签|包装|商标|首帧|尾帧|海报|插画|证书",
        prompt,
        re.I,
    ):
        return stop("author")
    h, w = frames[0].shape[:2]
    if w < 200 or h < 200:
        return stop("size")
    W = 360
    H = round(h * W / w)
    if H < 192 or H > 900:
        return stop("shape")

    def gray(i):
        return cv2.cvtColor(
            cv2.resize(frames[i], (W, H), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )

    def ink(x):
        return ((x > 183) & (cv2.erode(x, np.ones((5, 5), np.uint8)) < 80)).astype(
            "uint8"
        )

    y = gray(last)
    fg = ink(y)
    count = min(6, last // 3)
    early = [gray(i) for i in range(1, count + 1)]
    clean = np.median(early, axis=0).astype("uint8")
    hit = (
        fg
        * (cv2.absdiff(y, clean) > 85)
        * (1 - cv2.dilate(ink(clean), np.ones((3, 3), np.uint8)))
    )
    groups = cv2.connectedComponentsWithStats(
        cv2.dilate(hit, np.ones((4, 13), np.uint8))
    )[2][1:]
    rois = []
    for x, t, wid, ht, sz in groups:
        if not (
            0.55 * H < t < 0.90 * H
            and 65 <= wid <= 303
            and 10 <= ht <= 40
            and wid >= 3.6 * ht
            and abs(x + wid / 2 - W / 2) < W * 0.11
        ):
            continue
        rect = np.s_[t : t + ht, x : x + wid]
        patch = hit[rect]
        density = patch.mean()
        if not 0.085 < density < 0.55:
            continue
        if sum(np.max(b) > 0 for b in np.array_split(patch, 12, axis=1)) < 10:
            continue
        if not all(
            (ink(gray(i))[rect] * patch).sum() > 0.65 * patch.sum()
            for i in [last - 1, last - 2]
        ):
            continue
        total = patch.sum()
        columns = patch.sum(axis=0)
        if np.count_nonzero(columns <= 1) < 4:
            continue
        if patch.sum(axis=1).max() > 0.83 * wid:
            continue
        if total < 200:
            continue
        rois.append((rect, patch))
    if len(rois) != 1:
        return stop("no clear band")
    rect, patch = rois[0]
    best = None
    for i in range(2, count):
        candidate = early[i - 1]
        if any(
            (ink(im)[rect] * patch).sum() > 0.08 * patch.sum()
            for im in early[i - 2 : i + 1]
        ):
            continue
        delta = cv2.absdiff(candidate, y)
        delta[rect] = 0
        if np.mean(delta[H // 2 :] > 36) > 0.025:
            continue
        if (
            delta.mean() > 7
            or np.mean(delta > 45) > 0.04
            or np.percentile(
                cv2.resize(delta[H // 2 :], (12, 8), interpolation=cv2.INTER_AREA), 99
            )
            > 26
            or np.mean(delta[: H // 2]) > 11
        ):
            continue
        if cv2.absdiff(early[i - 2], early[i]).mean() > 6:
            continue
        rank = (float(delta.mean()), i)
        if best is None or rank < best:
            best = rank
    return (best[1], "clean") if best else stop("motion")


class PPCReturnGuideIndex:
    """Pick a source index only for an already authorized fixed-camera return."""

    RETURN_TYPES = ("INT",)
    FUNCTION = "choose"
    CATEGORY = "PPC/Video"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "last_index": ("INT", {"forceInput": True}),
                "source": ("STRING", {"forceInput": True}),
                "fixed_return": ("BOOLEAN", {"forceInput": True}),
            }
        }

    def choose(self, images, last_index, source, fixed_return):
        if fixed_return is not True or type(last_index) is not int or last_index < 11:
            return (last_index,)
        if not isinstance(source, str) or len(source) > 22000:
            return (last_index,)
        if (
            not hasattr(images, "shape")
            or len(images.shape) != 4
            or images.shape[3] != 3
        ):
            return (last_index,)
        if last_index >= images.shape[0] or min(images.shape[1:3]) < 200:
            return (last_index,)
        try:
            import cv2  # noqa: F401
            import numpy as np
        except ImportError:
            return (last_index,)
        frames = [None] * (last_index + 1)
        for i in [
            *range(1, min(6, last_index // 3) + 1),
            last_index - 2,
            last_index - 1,
            last_index,
        ]:
            frame = images[i]
            if hasattr(frame, "detach"):
                frame = frame.detach().cpu().float().numpy()
            if not np.isfinite(frame).all():
                return (last_index,)
            frames[i] = np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8)[:, :, ::-1]
        frames[0] = frames[1]
        return (_select(frames, source)[0],)


NODE_CLASS_MAPPINGS = {"PPCReturnGuideIndex": PPCReturnGuideIndex}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCReturnGuideIndex": "PPC Fixed Return Guide Index"}
