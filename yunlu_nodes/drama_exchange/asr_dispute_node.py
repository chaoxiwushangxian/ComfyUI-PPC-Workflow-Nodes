"""Review one timed Mandarin ASR substitution without altering delivery evidence."""

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

from .verified_tail import spoken_text


MODEL_NAME = "faster-whisper-small"
HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")


# One-to-one, unambiguous pairs only. No phrase conversion or pronunciation
# matching: each index still refers to the same primary ASR character time.
SCRIPT_VARIANTS = str.maketrans({
    "這": "这", "陣": "阵", "見": "见", "樓": "楼", "對": "对",
    "濤": "涛", "緊": "紧",
})


def locate_dispute(script, primary_asr_json, duration_ms):
    def review(reason):
        return {"state": "review", "reason": reason}

    try:
        primary = json.loads(primary_asr_json)
    except (TypeError, ValueError):
        return review("invalid primary ASR JSON")
    rows = primary if isinstance(primary, list) else [primary]
    if not rows or any(not isinstance(row, dict) or not isinstance(row.get("text"), str) for row in rows):
        return review("primary ASR text unavailable")
    lines = [normalized for line in script.splitlines() if (normalized := spoken_text(line))]
    expected = "".join(lines)
    heard = "".join(spoken_text(row["text"]) for row in rows)
    if not expected or len(expected) != len(heard):
        return review("missing or extra text")
    comparable = zip(expected.translate(SCRIPT_VARIANTS), heard.translate(SCRIPT_VARIANTS))
    differences = [i for i, (a, b) in enumerate(comparable) if a != b]
    if not differences:
        return {"state": "no_dispute", "reason": "primary text matches; independent ASR skipped"}
    index = differences[0]
    if len(differences) != 1 or not all(HAN.fullmatch(c) for c in (expected[index], heard[index])):
        return review("not a single Mandarin character substitution")

    times = []
    previous_end = 0
    for row in rows:
        stamps = row.get("timestamp")
        if not isinstance(stamps, list) or len(stamps) != len(spoken_text(row["text"])):
            return review("primary ASR lacks one timestamp per character")
        for pair in stamps:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in pair)
                    or not previous_end <= pair[0] < pair[1] <= duration_ms):
                return review("invalid absolute character timing")
            previous_end = pair[1]
            times.append(pair)

    first = 0
    for number, line in enumerate(lines, 1):
        stop = first + len(line)
        if first <= index < stop:
            if len(line) < 3:
                return review("not enough words in the disputed line")
            left = (times[first - 1][1] + times[first][0]) / 2 if first else 0
            right = (times[stop - 1][1] + times[stop][0]) / 2 if stop < len(times) else duration_ms
            start_ms = max(left, times[first][0] - 350)
            end_ms = min(right, times[stop - 1][1] + 350)
            if end_ms - start_ms > 25_000:
                return review("disputed line exceeds the independent review window")
            return {"state": "localized", "line": number, "character": index - first + 1,
                    "start_ms": start_ms, "end_ms": end_ms, "expected_line": line}
        first = stop
    return review("unable to locate the disputed line")


@lru_cache(maxsize=1)
def independent_model():
    # Files are provisioned by the host. Require the tokenizer too so the
    # library never falls back to downloading one.
    import folder_paths
    from faster_whisper import WhisperModel

    models = Path(folder_paths.models_dir) / "whisper" / MODEL_NAME
    if not all((models / name).is_file() for name in ("config.json", "model.bin", "tokenizer.json")):
        raise FileNotFoundError("independent Whisper model has not been provisioned")
    return WhisperModel(str(models), device="cpu", compute_type="int8",
                        cpu_threads=2, local_files_only=True)


def transcribe_window(samples, sample_rate):
    from scipy.signal import resample_poly

    if sample_rate != 16000:
        common = math.gcd(sample_rate, 16000)
        samples = resample_poly(samples, 16000 // common, sample_rate // common)
    segments, _ = independent_model().transcribe(
        samples, language="zh", task="transcribe", condition_on_previous_text=False,
        initial_prompt=None, vad_filter=False)
    return "".join(segment.text for segment in segments)


class PPCSingleCharacterASRReview:
    """Output review evidence only. Keep all existing full-transcript and export checks."""

    CATEGORY = "PPC/Drama"
    FUNCTION = "review"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("review_json",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "script_lines": ("STRING", {"forceInput": True}),
            "primary_av_funasr_json": ("STRING", {"forceInput": True}),
            "source_audio": ("AUDIO",),
        }}

    def review(self, script_lines, primary_av_funasr_json, source_audio):
        waveform = source_audio.get("waveform") if isinstance(source_audio, dict) else None
        rate = source_audio.get("sample_rate") if isinstance(source_audio, dict) else None
        shape = getattr(waveform, "shape", ())
        if (len(shape) != 3 or shape[0] != 1 or shape[1] < 1 or shape[-1] < 1
                or type(rate) is not int or rate <= 0):
            return (json.dumps({"state": "review", "reason": "single decoded source audio unavailable"}),)
        result = locate_dispute(script_lines, primary_av_funasr_json, shape[-1] * 1000 / rate)
        if result["state"] != "localized":
            return (json.dumps(result),)
        expected = result.pop("expected_line")
        first = math.floor(result["start_ms"] * rate / 1000)
        stop = min(shape[-1], math.ceil(result["end_ms"] * rate / 1000))
        result.update(state="review", start_sample=first, stop_sample=stop,
                      sample_rate=rate, engine=MODEL_NAME)
        try:
            samples = waveform[0, :, first:stop].detach().float().mean(dim=0).cpu().numpy()
            import numpy as np

            if not samples.size or not np.isfinite(samples).all() or not np.any(samples):
                result["reason"] = "disputed source window has no usable audio"
            else:
                result["window_pcm_sha256"] = hashlib.sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest()
                independent = spoken_text(transcribe_window(samples, rate)).translate(SCRIPT_VARIANTS)
                if independent == expected.translate(SCRIPT_VARIANTS):
                    result.update(state="supported_by_window", reason="independent window matches complete scripted line")
                else:
                    result["reason"] = "independent window did not confirm the complete line"
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as error:
            result["reason"] = "independent ASR unavailable or failed"
            result["error_type"] = type(error).__name__
        return (json.dumps(result, separators=(",", ":")),)
