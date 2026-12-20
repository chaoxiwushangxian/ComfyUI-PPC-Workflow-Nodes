"""Fixed ComfyUI node for an unintended short still at the head of a visual-only segment."""
import json
import re
import torch
import torch.nn.functional as F
from .spoken_reference_guard import permitted_slots
from .opening_edit_scope import protected_opening

DIRECTED_CHANGE = re.compile(r"\b(?:jump cut|hard cut|cut to|smash cut|flashback|flash frame|strobe|montage|fade[- ]?in|crossfade|freeze[- ]?frame|timelapse)\b|闪白|闪黑|闪回|快切|硬切到|蒙太奇|淡入|渐亮|定格|首帧锁定", re.I)
AUTHORED_SCREEN = re.compile(r"录屏|播放器|带界面|截图原样|界面入画|原图原样|screen recording|player interface|screen capture|show the interface|unmodified (?:still|image)|locked first frame", re.I)

def silent_shot_body(segment):
    if not isinstance(segment,dict) or segment.get("visual_only") is not True:
        return ""
    if not all(k in segment for k in ("speaker_units","text","source_blocks","guide_enabled","continuation")):
        return ""
    if any(segment.get(k) for k in ("speaker_units","text","source_blocks","guide_enabled","continuation","raw_passthrough","first_frame_enabled")):
        return ""
    if not segment.get("original_slots"):
        return ""
    prompt=segment.get("prompt","")
    if not isinstance(prompt,str) or not prompt or re.search(r"<d\b",prompt,re.I):
        return ""
    # The global brief may describe cuts in other shots. Only inspect the active shot.
    shots=re.split(r"\[Shot\s+\d+\]",prompt,flags=re.I)
    if len(shots)!=2:
        return ""
    body = re.split(r"overall_soundscape:|Follow the chosen total duration",shots[-1],maxsplit=1,flags=re.I)[0]
    if AUTHORED_SCREEN.search(prompt):
        return ""
    global_rules = [line for line in shots[0].splitlines()
                    if re.search(r"全片|每一镜|每个镜头|every shot|throughout", line, re.I)]
    try:
        permissions = permitted_slots("\n".join([body, *global_rules]), segment)
    except ValueError:
        return ""
    return "" if any(permissions.values()) else body

def silent_single_take(segment):
    body=silent_shot_body(segment)
    return bool(body.strip()) and not DIRECTED_CHANGE.search(body) and len(re.findall(r"\bBeat\s+\d+",body,re.I))<=1

def player_chrome_prefix(images, segment, fps):
    body = silent_shot_body(segment)
    if not body.strip() or not 8 <= fps <= 120 or len(images) < 18:
        return 0
    if AUTHORED_SCREEN.search(segment["prompt"]):
        return 0
    return chrome_length(images, fps)

def chrome_length(images, fps):
    limit = min(round(fps * .5), len(images) - 5)
    probe = F.interpolate(images[:limit+5].permute(0,3,1,2), size=(288,160), mode="area")
    rgb = probe.detach().cpu().float()
    gray = rgb.mean(dim=1)
    top, bottom = gray[:,:9], gray[:,-9:]
    bright_top = (top > .5).float().mean(dim=(1,2))
    bright_bottom = (bottom > .5).float().mean(dim=(1,2))
    chrome = (top.mean(dim=(1,2)) < .13) & (bottom.mean(dim=(1,2)) < .18)
    chrome &= (bright_top >= .003) & (bright_top <= .08)
    chrome &= (bright_bottom >= .003) & (bright_bottom <= .08)
    chrome &= gray[:,25:-25].mean(dim=(1,2)) > .32
    if not chrome[0]:
        return 0
    changes = (~chrome).nonzero()
    if not len(changes):
        return 0
    end = int(changes[0].item())
    if not round(fps * .25) < end <= limit or chrome[end:end+4].any():
        return 0
    delta = (rgb[1:] - rgb[:-1]).abs().mean(dim=(1,2,3))
    if delta[:end-1].max() > .015 or delta[end-1] < .17 or delta[end:end+4].max() > .08:
        return 0
    return end


AUTHORED_OPENING_GRAPHIC = re.compile(
    r"\b(?:title card|intertitle|graphic card|end card|opening slate|hard cut|"
    r"jump cut|flash frame|strobe|montage|letterbox)\b"
    r"|标题卡|字卡|片头卡|片尾卡|黑边|硬切|快切|闪白|闪黑|蒙太奇",
    re.I,
)


def short_overlay_prefix(images, segment, fps, bright_surface=False):
    """Recognize a brief player overlay lifting off a continuing, textured scene."""
    body = silent_shot_body(segment)
    if (not body.strip() or AUTHORED_OPENING_GRAPHIC.search(body)
            or not 8 <= fps <= 120 or min(images.shape[1:3]) < 96
            or re.search(r"\b(?:phone screen|status bar|navigation bar|playback controls|"
                         r"video player|screen shot|screenshot|screen capture|app interface|"
                         r"certificate|split screen)\b|手机屏幕|状态栏|导航栏|播放控件|截图|证书|分屏", body, re.I)):
        return 0
    confirm = max(3, round(fps / 6))
    limit = min(round(fps / 4), len(images) - confirm)
    if limit < 2:
        return 0
    probe = images[:limit + confirm, :, :, :3].detach()
    h, w = probe.shape[1:3]
    top = probe[:, :round(h * .035)].float().mean(-1)
    bottom = probe[:, -round(h * .02):].float().mean(-1)
    # Corner status icons and distributed navigation buttons must coexist.
    edges = ((top < .08).float().mean((1, 2)) > .72) & ((bottom < .08).float().mean((1, 2)) > .72)
    left, _, right = top.tensor_split(3, dim=2)
    for band, threshold in [(left, .5), (right, .5), *((b, .34) for b in bottom.tensor_split(3, dim=2))]:
        lit = (band > threshold).float().mean((1, 2))
        edges &= (lit > .003) & (lit < .13)
    if not edges[:2].all().item():
        return 0
    exits = (~edges).nonzero()
    if not len(exits):
        return 0
    k = int(exits[0].item())
    if k > limit or edges[k:].any().item() or ((bottom[k:k+confirm] < .08).float().mean((1, 2)) > .35).any().item():
        return 0
    # A wide bright control strip must disappear at the same instant.
    strip = probe[:k+confirm, round(.86*h):round(.95*h)].float().mean(-1)
    fill = (strip > .75).float().mean((1, 2))
    if bright_surface:
        # A pale table can be brighter than the controls. Require a textured
        # strip that disappears into a consistently bright, smooth surface.
        before = strip[:k].std(dim=(1, 2))
        after = strip[k:].std(dim=(1, 2))
        if (fill[:k].min() < .22 or fill[:k].max() > .8 or before.min() < .09
                or not ((fill[k:].min() > .85 and after.max() < .07)
                        or fill[k:].max() <= .14)):
            return 0
    elif fill[:k].min().item() < .22 or fill[k:].max().item() > .14:
        return 0
    # Never bridge a scene change. Compare both ends of the prefix with the
    # immediate successor, rather than matching to a future frame.
    patch = probe[[0, k-1, k], h//4:2*h//3, w//8:7*w//8].float()
    if not torch.isfinite(patch).all().item() or (patch[:2] - patch[2]).abs().mean((1, 2, 3)).max().item() > .04:
        return 0
    centered = patch - patch.mean((1, 2), keepdim=True)
    min_energy = .0008 if bright_surface else .004
    if centered.square().mean((1, 2, 3)).min().item() < min_energy:
        return 0
    corr = F.cosine_similarity(centered[:2].flatten(1), centered[2:].flatten(1), dim=1)
    return k if corr.min().item() > (.975 if bright_surface else .94) else 0


def fading_device_prefix(images, segment, fps):
    body = silent_shot_body(segment)
    if not body.strip() or AUTHORED_OPENING_GRAPHIC.search(body) or not 8 <= fps <= 120:
        return 0

    confirmation = max(3, round(fps / 6))
    limit = min(round(fps * .75), len(images) - confirmation)
    minimum = max(2, round(fps / 4))
    if limit < minimum or min(images.shape[1:3]) < 48:
        return 0

    # Read only the opening window. Retain source resolution for small status icons.
    probe = images[:limit + confirmation]
    top_rows = round(images.shape[1] * .035)
    bottom_rows = round(images.shape[1] * .02)
    top = probe[:, :top_rows].detach().float().mean(dim=-1)
    bottom = probe[:, -bottom_rows:].detach().float().mean(dim=-1)
    dark_top = (top < .08).float().mean(dim=(1, 2))
    dark_bottom = (bottom < .08).float().mean(dim=(1, 2))
    # Device status bars have sparse bright markings distributed across the row.
    icon_bands = torch.stack(
        [(part > .5).float().mean(dim=(1, 2)) for part in top.tensor_split(3, dim=2)],
        dim=1,
    )
    status_bar = (dark_top > .60) & ((icon_bands >= .003) & (icon_bands <= .10)).all(dim=1)
    if not (status_bar[:2] & (dark_bottom[:2] > .60)).all().item():
        return 0

    exits = (dark_bottom[:limit + 1] <= .35).nonzero()
    if not len(exits):
        return 0
    end = int(exits[0].item())
    if not minimum <= end <= limit:
        return 0
    # A fading status bar must disappear while the bezel is still visible.
    # A conventional hard cut from a dark title or insert therefore cannot qualify.
    if status_bar[end - 1].item():
        return 0
    if (dark_bottom[end:end + confirmation] > .35).any().item():
        return 0
    return end

AUTHORED_LAYOUT = re.compile(r"分屏|拼图|拼贴|上下对照|split[- ]screen|side[- ]by[- ]side|collage|contact sheet|multi[- ]panel", re.I)


def copied_photo_band(frame, references):
    """Find the center of a real input photo embedded at display width in a vertical frame."""
    height = round(64 * frame.shape[0] / frame.shape[1])
    if not 64 <= height <= 160:
        return set()
    pixels = F.interpolate(frame.permute(2,0,1)[None,:3].float(), size=(height,64), mode="area")[0,:, :,10:54].cpu()
    hits = set()
    for index, photo in enumerate(references):
        for width in (60,62,64,66,68):
            h = round(width * photo.shape[1] / photo.shape[2])
            if not 24 <= h <= height:
                continue
            scaled = F.interpolate(photo[:1,:,:,:3].permute(0,3,1,2).float(),size=(h,width),mode="area")[0].cpu()
            left = (width-44)//2
            template = scaled[:,h//4:3*h//4,left:left+44]
            ref = template-template.mean(dim=(1,2),keepdim=True)
            if ref.square().mean().item()<.004:
                continue
            strips = pixels.unfold(1,template.shape[1],1).permute(1,0,3,2)
            centered = strips-strips.mean(dim=(2,3),keepdim=True)
            corr = (centered*ref).sum(dim=(1,2,3))/(centered.square().sum(dim=(1,2,3))*ref.square().sum()).clamp_min(1e-12).sqrt()
            if ((corr>.82)&((strips-template).abs().mean(dim=(1,2,3))<.08)).any():
                hits.add(index)
                break
    return hits


def matching_pages(frame, references):
    """Confirm two distinct source photos in separate vertical panels of one frame."""
    height = round(64 * frame.shape[0] / frame.shape[1])
    if len(references) < 2 or not 64 <= height <= 160:
        return set()
    pixels = F.interpolate(frame.permute(2, 0, 1)[None, :3].float(),
                           size=(height, 64), mode="area")[0, :, :, 10:54].cpu()
    photos = []
    for source in references:
        h = round(64 * source.shape[1] / source.shape[2])
        if 24 <= h <= height:
            scaled = F.interpolate(source[:1, :, :, :3].permute(0, 3, 1, 2).float(),
                                   size=(h, 64), mode="area")[0].cpu()
            if not any(scaled.shape == other.shape and (scaled-other).abs().mean() < .012
                       for other in photos):
                photos.append(scaled)
    def positions(template, threshold):
        centered = template - template.mean((1, 2), keepdim=True)
        if centered.square().mean() < .004:
            return []
        strips = pixels.unfold(1, template.shape[1], 1).permute(1, 0, 3, 2)
        variation = strips - strips.mean((2, 3), keepdim=True)
        numerator = (variation * centered).sum((1, 2, 3))
        denom = (variation.square().sum((1, 2, 3)) * centered.square().sum()).clamp_min(1e-12).sqrt()
        match = (numerator / denom > threshold) & ((strips-template).abs().mean((1, 2, 3)) < .08)
        return torch.where(match)[0].tolist()
    pairs = set()
    for i, main in enumerate(photos):
        h = main.shape[1]
        for middle in positions(main[:, h//4:3*h//4, 10:54], .82):
            top = middle - h//4
            for j, other in enumerate(photos):
                if i == j or (i, j) in pairs:
                    continue
                oh = other.shape[1]
                n = max(10, round(.23 * oh))
                for fraction in (0, .1, .2, .3, .4, .5, .6, .7):
                    a = round(fraction * oh)
                    locations = positions(other[:, a:a+n, 10:54], .86)
                    if any(y+n <= top+1 or y >= top+h-1 for y in locations):
                        pairs.add((i, j))
                        break
    return pairs


def authored_cut_repairs(images, segment, fps, references=(), confirm_reference_page=False):
    """Find a confident player frame beginning close to each compiled cut."""
    if not 8 <= fps <= 120 or not isinstance(segment, dict):
        return []
    windows = segment.get("authored_shot_windows")
    if not isinstance(windows, list) or len(windows) < 2:
        return []
    if AUTHORED_SCREEN.search(str(segment.get("prompt", ""))):
        return []
    head = 0
    for window in windows:
        if not isinstance(window, dict):
            return []
        start, end = window.get("start"), window.get("end")
        if type(start) is not int or type(end) is not int or start != head or not start < end <= len(images):
            return []
        head = end
    match_photos = matching_pages if confirm_reference_page else copied_photo_band
    repairs = []
    radius = round(fps / 4)
    for i, window in enumerate(windows):
        meta = window.get("metadata")
        if protected_opening(meta) or not silent_shot_body(meta).strip() or AUTHORED_SCREEN.search(meta["prompt"]):
            continue
        if confirm_reference_page and not silent_single_take(meta):
            continue
        if references and AUTHORED_LAYOUT.search(meta["prompt"]):
            continue
        if i:
            prior = windows[i-1].get("metadata")
            if (protected_opening(prior) or not silent_shot_body(prior).strip() or prior.get("last_frame_enabled")
                    or AUTHORED_SCREEN.search(prior["prompt"])):
                continue
        start, end = window["start"], window["end"]
        a = max(windows[i-1]["start"] + 1, start-radius) if i else 0
        b = min(start+radius+1, end-17) if i else 1
        if a >= b or end < 18:
            continue
        probe_start = max(0, a-1)
        probe_end = min(end, b+round(fps*.5)+5)
        probe = images[probe_start:probe_end]
        small = F.interpolate(probe.permute(0,3,1,2), size=(32,32), mode="area").detach().cpu().float()
        delta = (small[1:] - small[:-1]).abs().mean(dim=(1,2,3))
        for cut in range(a,b):
            weak_cut = cut and delta[cut-probe_start-1] < .13
            if weak_cut and (not confirm_reference_page or cut != start or len(references) < 2):
                continue
            count = 0 if weak_cut else chrome_length(images[cut:end], fps)
            if not count and references and cut == start:
                # Only consider a static prefix at the authored boundary. Require the
                # same source match at both ends and its disappearance at the next frame.
                k = prefix_length(images[cut:end],meta,fps)
                if k:
                    first = match_photos(images[cut],references)
                    if first:
                        last = first & match_photos(images[cut+k-1],references)
                        if last and last - match_photos(images[cut+k],references):
                            count = k
            if count:
                repairs.append((cut,count))
                break
    return repairs

def prefix_length(images, segment, fps):
    if not silent_single_take(segment) or len(images)<12 or not 8<=fps<=120:
        return 0
    limit=min(round(fps*0.25),len(images)//4)
    following=max(3,round(fps/6))
    # Copy only the tiny probe to CPU. Full-resolution frames stay on their source device.
    small=F.interpolate(images[:limit+following+1].permute(0,3,1,2),size=(48,48),mode="area").detach().cpu().float()
    delta=(small[1:]-small[:-1]).abs().mean(dim=(1,2,3))
    for k in range(1,limit+1):
        jump=delta[k-1].item()
        if jump<0.13 or (k>1 and delta[:k-1].max().item()>0.035):
            continue
        if delta[k:k+following].max().item()>min(0.08,jump/3):
            continue
        before,after=small[k-1],small[k]
        # Reject fades, exposure changes and camera flashes preserving spatial structure.
        x=before-before.mean(dim=(1,2),keepdim=True)
        y=after-after.mean(dim=(1,2),keepdim=True)
        if min(x.square().mean().item(),y.square().mean().item())<0.002:
            continue
        similarity=(x*y).sum()/(x.norm()*y.norm()).clamp_min(1e-8)
        if similarity.item()>0.83:
            continue
        return k
    return 0


def _moving_device(images, segment, fps):
    from .visual_opening_continuity import retain_authored_layout, restore_edges
    if retain_authored_layout(segment):
        return images, 0
    if not silent_single_take(segment) or not 8 <= fps <= 120:
        return images, 0
    if images.ndim != 4 or len(images) < 6 or min(images.shape[1:3]) < 144:
        return None
    h, w = images.shape[1:3]
    if h <= w * 1.5:
        return None
    k = short_overlay_prefix(images, segment, fps, bright_surface=True)
    if not k:
        k = fading_device_prefix(images, segment, fps)
    if not k:
        # A possible device border with conflicting evidence must not trigger
        # generic reference-page retiming across a scene cut.
        top = images[:2, :round(h*.035), :, :3].float().mean(-1)
        bottom = images[:2, -round(h*.02):, :, :3].float().mean(-1)
        if ((top < .08).float().mean() > .6 and (bottom < .08).float().mean() > .6
                and (top > .5).float().mean() > .003 and (bottom > .2).float().mean() > .003):
            return images, 0
        return None
    # Require the same subject in every frame, including occlusion and return.
    mid = images[:k+1, round(.30*h):round(.70*h), round(.16*w):round(.78*w), :3]
    probe = F.interpolate(mid.permute(0, 3, 1, 2).float(), size=(40, 32), mode='area')
    delta = (probe[:-1]-probe[-1]).abs()
    if (delta.mean((1, 2, 3)).max() > .032 or
            F.avg_pool2d(delta.mean(1, keepdim=True), 4, 2).max() > .16):
        return images, 0
    fixed = restore_edges(images, k)
    return (images, 0) if fixed is None else (fixed, k)

class PPCVisualOnlyOpeningGuard:
    CATEGORY="PPC/Shot isolation"
    FUNCTION="apply"
    RETURN_TYPES=("IMAGE","INT")
    RETURN_NAMES=("images","removed_prefix_frames")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"images":("IMAGE",),"segment_json":("STRING",{"forceInput":True}),"fps":("FLOAT",{"default":24.0,"min":8.0,"max":120.0})},
                "optional":{**{f"ref_{i}":("IMAGE",) for i in range(1,10)}, "confirm_reference_page":("BOOLEAN", {"default":False}),
                            "repair_fading_device_prefix":("BOOLEAN", {"default":False}),
                            "preserve_device_motion":("BOOLEAN", {"default":False}),
                            "repair_offscreen_portrait":("BOOLEAN", {"default":False}),
                            "repair_return_panel":("BOOLEAN", {"default":False}),
                            "smooth_confirmed_prefix":("BOOLEAN", {"default":False}),
                            "repair_single_flash":("BOOLEAN", {"default":False})}}
    def apply(self, images, segment_json, fps, confirm_reference_page=False,
              repair_fading_device_prefix=False, preserve_device_motion=False,
              repair_offscreen_portrait=False, repair_return_panel=False, smooth_confirmed_prefix=False, repair_single_flash=False, **reference_inputs):
        try:
            segment=json.loads(segment_json)
        except (ValueError,TypeError):
            return images,0
        if protected_opening(segment):
            return images,0
        if isinstance(segment,dict) and "authored_shot_windows" in segment:
            references = tuple(img for img in reference_inputs.values()
                               if isinstance(img,torch.Tensor) and img.ndim==4 and img.shape[0]>0
                               and min(img.shape[1:3])>1 and img.shape[3]>=3)
            repairs = authored_cut_repairs(images, segment, fps, references, confirm_reference_page)
            if not repairs:
                return images,0
            fixed = images.clone()
            for start,count in repairs:
                fixed[start:start+count] = images[start+count:start+count+1]
            return fixed,sum(count for _,count in repairs)
        if repair_return_panel is True and isinstance(segment, dict):
            from .return_panel import repair_return
            if not AUTHORED_SCREEN.search(str(segment.get("prompt", ""))):
                if repair_single_flash is True and smooth_confirmed_prefix is True:
                    repaired, removed = repair_return(images, segment, fps, single=True)
                    if removed == 1:
                        return repaired, removed
                else:
                    repaired, removed = repair_return(images, segment, fps)
                if removed:
                    if smooth_confirmed_prefix is True:
                        from .prefix_motion import smooth_prefix
                        repaired = smooth_prefix(images, removed, repaired, speaking=True)
                    return repaired, removed
        if repair_offscreen_portrait is True:
            from .offscreen_portrait import repair
            if repair_single_flash is True and smooth_confirmed_prefix is True:
                fixed, removed = repair(images, segment, fps, single=True)
            else:
                fixed, removed = repair(images, segment, fps)
            if removed:
                if smooth_confirmed_prefix is True:
                    from .prefix_motion import smooth_prefix
                    if removed == 1:
                        fixed = smooth_prefix(images, removed, images)
                        if fixed is images:
                            return images, 0
                    else:
                        fixed = smooth_prefix(images, removed, fixed)
                return fixed, removed
        if preserve_device_motion and repair_fading_device_prefix:
            restored = _moving_device(images, segment, fps)
            if restored is not None:
                return restored
        k=prefix_length(images,segment,fps)
        if not k:
            chrome = player_chrome_prefix(images, segment, fps)
            if not chrome and repair_fading_device_prefix:
                chrome = fading_device_prefix(images, segment, fps)
                if not chrome:
                    chrome = short_overlay_prefix(images, segment, fps)
            if chrome:
                fixed = images.clone()
                fixed[:chrome] = images[chrome:chrome+1]
                return fixed, chrome
        if not k and repair_single_flash is True and smooth_confirmed_prefix is True:
            from .single_flash import fast_to_steady
            fixed = fast_to_steady(images, segment, fps)
            if fixed is not None:
                return fixed, 1
        if not k:return images,0
        if k == 1 and fps == 24 and repair_single_flash is True and smooth_confirmed_prefix is True:
            from .prefix_motion import smooth_prefix
            from .silent_boundary_portrait import eligible
            if eligible(segment) and not any(segment.get(key) for key in (
                "protected_frames", "protected_ranges", "authored_insert", "locked_first_frame",
                "last_frame_enabled", "reference_video", "transition", "guide_video", "source_video",
            )):
                fixed = smooth_prefix(images, 1, None)
                if fixed is not None:
                    return fixed, 1
        # Retime valid visual frames within this one shot. Sound and shot boundary are untouched.
        indices=torch.linspace(k,len(images)-1,len(images),device="cpu").round().long()
        return images.cpu().index_select(0,indices),k

NODE_CLASS_MAPPINGS={"PPCVisualOnlyOpeningGuard":PPCVisualOnlyOpeningGuard}
