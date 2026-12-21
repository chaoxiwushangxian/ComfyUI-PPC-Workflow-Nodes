"""Conservative synchronized cut after a verified single speaker release."""
import json
import math
import re

from .decoded_speech_clock import spoken_characters, transcript_speech_intervals, vad_speech_intervals


def _line(script):
    if len(script) > 16000:
        return None
    if re.findall(r"\[Shot\s+(\d+)\]", script, re.I) != ["1", "2"]:
        return None
    if not re.search(r"\[Shot 1\][\s\S]*?<d>[^<>]+</d>\s*\[Shot 2\]", script, re.I):
        return None
    lines = re.findall(r"<d>\[Chinese\]([^<>]{1,70})</d>", script, re.I)
    if len(lines) != 1 or script.lower().count("<d>") != 1:
        return None
    if not re.search(r"\[Shot 2\][^\[]*?Hard cut[^\[]*?no dialogue", script, re.I):
        return None
    if re.search(r"pause|hold|inhale|exhale|breath|wait|linger|after speaking|停顿|停留|吸气|定格|尾帧|说完|稍候", script, re.I):
        return None
    return lines[0]


def _speaker_end(script, transcript, vad, boundary):
    line = _line(script)
    if not line or len(vad) > 4096 or len(transcript) > 256000:
        return None
    intervals = transcript_speech_intervals(transcript, [{"dialogue": [{"text": line}]}])
    sounds = vad_speech_intervals(vad)
    if not intervals or not sounds:
        return None
    # Never accept homophone substitutions or missing last words as proof.
    if spoken_characters(line) != spoken_characters(json.loads(transcript)["text"]):
        return None
    previous = 0
    for a, b in sounds:
        if not previous <= a < b <= boundary:
            return None
        previous = b
    end = intervals[-1][1]
    if not 0 < end <= boundary or abs(end - previous) > .20:
        return None
    return max(previous, end)


def _lips(landmarks, shape):
    import numpy as np
    n, h, w, _ = shape
    frames = landmarks["frames"]
    if len(frames) != n or tuple(landmarks["image_size"]) != (h, w):
        return []
    gaps = []
    for faces in frames:
        if not faces:
            break
        if len(faces) != 1:
            return []
        points = np.asarray(faces[0]["landmarks_xy"], dtype=float)
        if points.ndim != 2 or len(points) < 292 or points.shape[1] != 2:
            return []
        left, right, top, bottom = points[[61, 291, 13, 14]]
        if not np.isfinite([left, right, top, bottom]).all():
            return []
        axis, opening = right - left, bottom - top
        width2 = float(axis @ axis)
        if not 18**2 <= width2 <= (w*.6)**2:
            return []
        gaps.append(abs(float(axis[0]*opening[1]-axis[1]*opening[0])) / width2)
    if len(gaps) < 12 or n - len(gaps) < 8 or any(frames[len(gaps):]):
        return []
    return gaps


def _settled_nod(landmarks, cut, boundary):
    """Check the entire proposed removal, including a nod returning to its origin."""
    import numpy as np
    points = np.stack([np.asarray(f[0]["landmarks_xy"], dtype=float)[[33, 263, 1]]
                       for f in landmarks["frames"][cut-1:boundary]])
    height, width = landmarks["image_size"]
    if (not np.isfinite(points).all() or np.any(points < 0)
            or np.any(points >= [width, height])):
        return False
    span = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
    if np.min(span) < 18:
        return False
    # Displacement relative to the last retained frame, in eye-span units.
    limit = .04 * span[0]
    pitch = points[:, 2] - points[:, :2].mean(axis=1)
    return (np.max(np.linalg.norm(points - points[0], axis=2)) <= limit
            and np.max(np.abs(pitch[:, 1] - pitch[0, 1])) <= limit)


def _release(images, wave, sr, fps, gaps, end, nod):
    import numpy as np
    import torch
    b = len(gaps)
    start = max(2, math.ceil(end * fps))
    if start >= b or max(gaps[max(0,start-fps):start], default=0) < .10:
        return None
    # Work only on the tail and the cut, without transferring the whole clip.
    first = max(0, start - fps)
    sample = images[first:b+1, ::5, ::5, :3].detach().float()
    if not torch.isfinite(sample).all():
        return None
    changes = (sample[1:] - sample[:-1]).abs().mean((1,2,3)).cpu().numpy() * 255
    if changes[-1] <= 35 or np.max(changes[:-1], initial=0) > 35:
        return None
    edges = np.rint(np.arange(first,b+1) * sr / fps).astype(int)
    part = wave[0,:,edges[0]:edges[-1]].detach().float().cpu().numpy()
    if not np.isfinite(part).all():
        return None
    power = np.max(part**2, axis=0)
    rms = np.add.reduceat(power, edges[:-1]-edges[0]) / np.diff(edges)
    db = 10*np.log10(rms + 1e-12)
    low = min(-30., np.percentile(db,92)-18)
    for k in range(start, min(b, start+round(.42*fps)+1)):
        if max(gaps[k-2:k]) > .085 or gaps[k-1] > .055:
            continue
        if max(db[k-first-1:k-first+1]) > low or np.max(db[k-first:]) > low+6:
            continue
        motion = changes[k-first-1:-1]
        limit = 2.5 if nod else max(4., np.percentile(changes[:k-first-1],85)*1.3)
        if np.max(motion,initial=0) > limit:
            return None
        # Do not skip an unusually long hold or remove an unfinished action.
        if (b-k)/fps > 1.25:
            return None
        return k
    return None


class PPCClosedLipCut:
    CATEGORY = "PPC/Video"
    FUNCTION = "align"
    RETURN_TYPES = ("BOOLEAN", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("changed", "images", "audio", "decision")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "eligible": ("BOOLEAN", {"default": False}),
            "script": ("STRING", {"forceInput": True}),
            "images": ("IMAGE",), "audio": ("AUDIO",),
            "fps": ("FLOAT", {"forceInput": True}),
            "landmarks": ("FACE_LANDMARKS", {"lazy": True}),
            "asr_json": ("STRING", {"forceInput": True, "lazy": True}),
            "speech_ranges": ("STRING", {"forceInput": True, "lazy": True}),
        }}

    def check_lazy_status(self, eligible, script, images, audio, fps,
                          landmarks=None, asr_json=None, speech_ranges=None):
        # A necessary condition only. The original full check always makes the cut.
        import torch
        if eligible is not True or fps != 24:
            return []
        try:
            if not _line(script) or not isinstance(images, torch.Tensor):
                return []
            if (images.ndim != 4 or images.shape[-1] != 3 or not images.is_floating_point()
                    or not 20 <= len(images) <= 288 or min(images.shape[1:3]) < 1):
                return []
            rate, wave = audio["sample_rate"], audio["waveform"]
            if (type(rate) is not int or not 16000 <= rate <= 96000
                    or not isinstance(wave, torch.Tensor) or wave.ndim != 3
                    or wave.shape[0] != 1 or wave.shape[1] not in (1, 2)
                    or abs(wave.shape[-1] / rate - len(images)/fps) > .015):
                return []
            if speech_ranges is None:
                return ["speech_ranges"]
            if len(speech_ranges) > 4096:
                return []
            spans = vad_speech_intervals(speech_ranges)
            if not spans:
                return []
            end = 0
            for a, b in spans:
                if not end <= a < b:
                    return []
                end = b
            if asr_json is not None and landmarks is not None:
                return []
            if asr_json is not None:
                end = _speaker_end(script, asr_json, speech_ranges, len(images)/fps)
                if end is None:
                    return []
            # align requires k > ceil(end*fps), and _release requires b > k.
            # The VAD endpoint is a lower bound even before ASR is available.
            # Inspect at most 32 frames per chunk, with the exact same sample grid.
            lo = max(12, math.ceil(end*fps) + 2)
            hi = len(images) - 8
            for i in range(lo, hi+1, 32):
                block = images[i-1:min(i+32, hi+1), ::5, ::5, :3].detach().float()
                change = (block[1:] - block[:-1]).abs().mean((1, 2, 3)) * 255
                if (change >= 34.99).any():
                    return ["asr_json"] if asr_json is None else ["landmarks"]
        except (ValueError, TypeError, AttributeError, IndexError, KeyError,
                OverflowError, ZeroDivisionError):
            return []
        return []

    def align(self, eligible, script, images, audio, fps, landmarks, asr_json, speech_ranges):
        import torch
        def skip(reason):
            return False, images, audio, reason
        if eligible is not True or fps != 24:
            return skip("disabled")
        if landmarks is None or asr_json is None or speech_ranges is None:
            return skip("ineligible_or_incomplete")
        try:
            if not isinstance(images, torch.Tensor) or not images.is_floating_point():
                return skip("format")
            if images.ndim != 4 or images.shape[3] != 3 or not 20 <= len(images) <= 288:
                return skip("shape")
            sr, wave = audio["sample_rate"], audio["waveform"]
            if (not isinstance(wave, torch.Tensor) or not wave.is_floating_point()
                    or type(sr) is not int or not 16000 <= sr <= 96000 or wave.ndim != 3
                    or wave.shape[0] != 1 or wave.shape[1] not in (1,2)
                    or abs(wave.shape[-1] / sr - len(images)/fps) > .015):
                return skip("clock")
            gaps = _lips(landmarks, images.shape)
            if not gaps:
                return skip("face")
            b = len(gaps)
            end = _speaker_end(script, asr_json, speech_ranges, b/fps)
            if end is None:
                return skip("speech")
            nod = bool(re.search(r"\bnod\w*|点头",script,re.I))
            k = _release(images, wave, sr, int(fps), gaps, end, nod)
            if k is not None and nod and not _settled_nod(landmarks, k, b):
                return skip("unfinished_nod")
            if k is None:
                return skip("no_safe_cut")
            # The first closed pose must leave a full video frame after both
            # speech endpoints. Never search past a possible second opening.
            if k <= math.ceil(end * fps):
                return skip("tail_margin")
            first, stop = round(k * sr / fps), round(b * sr / fps)
            seam = (wave[..., first - 1] - wave[..., stop]).abs()
            if not torch.isfinite(seam).all() or seam.max() > .01:
                return skip("audio_edge")
            trimmed = torch.cat((wave[..., :first], wave[..., stop:]), dim=-1)
            return (True, torch.cat((images[:k], images[b:]), dim=0),
                    dict(audio, waveform=trimmed), json.dumps(dict(cut=k, original=b)))
        except (ValueError, TypeError, AttributeError, IndexError, KeyError, OverflowError, ZeroDivisionError):
            return skip("invalid_evidence")


NODE_CLASS_MAPPINGS = {"PPCClosedLipCut": PPCClosedLipCut}
