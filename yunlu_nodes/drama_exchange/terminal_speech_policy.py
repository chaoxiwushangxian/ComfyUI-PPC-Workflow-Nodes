"""Policy for a terminal native speech segment and its ambient continuation."""

from decimal import Decimal, ROUND_HALF_UP
import json
import math
import re
import unicodedata

from .verified_tail import final_cut, spoken_text

Q = r"(?:[0-9]+(?:\.[0-9]+)?|\.\d+|[零〇一二两三四五六七八九十百点半]+|half(?:\s+an?)?|one(?:\s+and\s+a\s+half)?|two|three|four|five|six|seven|eight|nine|ten)"
S = r"(?:秒(?:钟)?|milliseconds?|msecs?|ms\b|seconds?|secs?|s\b)"
UNIT = re.compile(rf"(?P<value>{Q})\s*(?P<unit>{S})", re.I)
CUT = re.compile(
    r"\b(?:cut|end|stop)\s+(?:the\s+(?:clip|shot)\s+)?(?:immediately|instantly|right away)|\b(?:cut|end)\s+(?:right\s+)?(?:on|with)\s+the\s+(?:final|last)\s+(?:syllable|word)|(?:立即|立刻|马上)(?:切|结束|收片)|(?:说完|末字|话落|落音)(?:即|就|便)切|不留(?:白|停顿|余量)",
    re.I,
)
HOLD = re.compile(
    r"hold|silent|silence|pause|linger|settle|rest|stay|room tone|ambience|let.{0,25}(?:breathe|continue)|收口|闭口|闭嘴|环境声|留白|留出|预留|保留|静默|安静|停留|停顿|保持|定格|留(?=\s*(?:[\d.半一二两三四五六七八九十零〇]))|留.{0,4}余量",
    re.I,
)
PHASE = re.compile(
    r"after.{0,24}(?:word|syllable|dialogue|line|speaking|speech)|(?:last|final)\s+(?:word|syllable)|(?:结尾|最后一句|最后一个字|末字|尾字|末句|说完|话音落|台词结束|片尾)",
    re.I,
)
SHOT = re.compile(
    r"(?im)^\s*(?:\[\s*Shot\s+\d+\s*\]|(?:第\s*[\d一二三四五六七八九十]+\s*(?:镜头|镜)|镜头\s*\d+)[：:\s])"
)
STAMPS = re.compile(r"(?<!\d)(?:(\d{1,2}):)?(\d{1,2}:\d{2}(?:[.,]\d{1,3})?)(?!\d)")
NUM = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
EN = {
    "half": ".5",
    "half a": ".5",
    "half an": ".5",
    "one": "1",
    "one and a half": "1.5",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def number(s):
    s = s.lower().strip()
    if s in EN:
        return Decimal(EN[s])
    if s == "半":
        return Decimal(".5")
    if re.fullmatch(r"[\d.]+", s):
        return Decimal(s)
    a, sep, b = s.partition("点")
    val = 0
    carry = 0
    for ch in a:
        if ch in ("十", "百"):
            val += (carry or 1) * (10 if ch == "十" else 100)
            carry = 0
        else:
            carry = NUM[ch]
    return Decimal(
        str(val + carry) + ("." + "".join(str(NUM[c]) for c in b) if sep else "")
    )


def frames(seconds, fps):
    return int(
        (Decimal(str(seconds)) * Decimal(str(fps))).quantize(
            Decimal(1), rounding=ROUND_HALF_UP
        )
    )


def terminal_scope(script):
    """Use authored terminal actions. Discard other shots, dialogue literals, score and sound-track directions."""
    script = unicodedata.normalize("NFKC", script)
    detail = re.split(r"(?im)^\s*detailed_description\s*:\s*", script, maxsplit=1)[-1]
    global_preamble = script.partition(detail)[0]
    global_end = [
        line
        for line in global_preamble.splitlines()
        if PHASE.search(line) and (HOLD.search(line) or CUT.search(line))
    ]
    shots = list(SHOT.finditer(detail))
    if shots:
        detail = detail[shots[-1].start() :]
    detail = re.split(
        r"(?im)^\s*(?:overall_soundscape|non_diegetic_music)\s*:", detail, maxsplit=1
    )[0]
    lines = list(re.finditer(r"<d>.*?</d>", detail, flags=re.S | re.I))
    if lines:
        # Explicit global end directions may occur before the dialogue in this final shot.
        header = re.sub(
            r"<d>.*?</d>", "", detail[: lines[-1].start()], flags=re.S | re.I
        )
        return (
            global_end
            + [line for line in re.split(r"[;；\n]", header) if PHASE.search(line)]
            + [detail[lines[-1].end() :]]
        )
    return global_end + [
        line
        for line in re.split(r"[;；\n]", detail)
        if PHASE.search(line) or CUT.search(line)
    ]


def explicit_tail(script):
    values = set()
    ambiguous = False
    for area in terminal_scope(script):
        # Keep decimal points within quantities. Every candidate must describe the ending action.
        for sentence in re.split(r"[。！？;；\n]|(?<=[a-zA-Z])\.(?=\s|$)", area):
            if not sentence.strip():
                continue
            # A negated cut, timing range, approximate frame count or instruction in an
            # unsupported unit stays with the authored branch. Never infer an endpoint.
            if re.search(
                r"(?i)(?:do not|don't|never|avoid|不要|不能|禁止).{0,15}(?:cut|切)|(?:\d(?:\.\d+)?)\s*(?:[~～–—-]|to|至|到)\s*\d+\s*(?:秒|s\b|seconds?)",
                sentence,
            ):
                ambiguous = True
                continue
            if CUT.search(sentence):
                values.add(Decimal(0))
                continue
            if not HOLD.search(sentence):
                continue
            stamps = list(STAMPS.finditer(sentence))
            times = list(UNIT.finditer(sentence))
            if stamps:

                def time(m):
                    a, b = m[2].replace(",", ".").split(":")
                    return Decimal(m[1] or 0) * 3600 + Decimal(a) * 60 + Decimal(b)

                if len(stamps) == 2 and time(stamps[1]) >= time(stamps[0]):
                    values.add(time(stamps[1]) - time(stamps[0]))
                else:
                    ambiguous = True
            for m in times:
                try:
                    v = number(m["value"])
                except (KeyError, ValueError, ArithmeticError):
                    ambiguous = True
                    continue
                if m["unit"].lower().startswith(("ms", "millisecond")):
                    v /= 1000
                values.add(v)
            if (
                not stamps
                and not times
                and re.search(
                    r"seconds?|milliseconds?|minutes?|frames?|秒|分钟|帧",
                    sentence,
                    re.I,
                )
            ):
                ambiguous = True
    if ambiguous or len(values) > 1:
        return "defer", None
    if values:
        return "authored", values.pop()
    return "default", Decimal(".5")


def plan_final(
    script,
    *,
    index,
    count,
    spoken,
    auto,
    total_frames,
    final_start,
    fps=24,
    min_speech_frames=0,
):
    if not spoken or index != count - 1:
        return {"action": "original"}
    policy, seconds = explicit_tail(script)
    if policy == "defer":
        return {"action": "authored_timing"}
    tail = frames(seconds, fps)
    if tail == 0:
        return {"action": "immediate", "tail_frames": 0}
    out = {"action": "continue", "policy": policy, "tail_frames": tail}
    if not auto:
        available = total_frames - final_start
        if available < tail + max(min_speech_frames, 1):
            return {
                "action": "timing_conflict",
                "total_frames": total_frames,
                "tail_frames": tail,
                "minimum_speech_frames": min_speech_frames,
            }
        out.update(speech_end_frame=total_frames - tail, output_frames=total_frames)
    return out


class PPCTerminalSpeechPolicy:
    CATEGORY = "PPC/Drama"
    FUNCTION = "compile"
    RETURN_TYPES = ("BOOLEAN", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "apply_policy",
        "tail_frames",
        "fixed_remaining_frames",
        "decision_json",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_script": ("STRING", {"forceInput": True}),
                "segment": ("STRING", {"forceInput": True}),
                "segment_count": ("INT", {"min": 1}),
                "automatic": ("BOOLEAN",),
                "total_frames": ("INT", {"min": 0}),
                "delivered_before": ("INT", {"min": 0}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0}),
            }
        }

    def compile(
        self,
        source_script,
        segment,
        segment_count,
        automatic,
        total_frames,
        delivered_before,
        fps,
    ):
        try:
            info = json.loads(segment)
            if not isinstance(info, dict):
                raise ValueError("invalid segment")
            value = info.get("text")
            line = value.strip() if isinstance(value, str) else ""
            if (
                not math.isfinite(fps)
                or fps <= 0
                or not 0 <= int(info["segment_index"]) < segment_count
            ):
                raise ValueError("invalid segment timing")
            final_spoken = bool(line) and not info.get("visual_only", False)
            plan = plan_final(
                source_script,
                index=int(info["segment_index"]),
                count=segment_count,
                spoken=final_spoken,
                auto=automatic,
                total_frames=total_frames,
                final_start=delivered_before,
                fps=fps,
            )
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            plan = {"action": "original", "reason": str(exc)}
        apply = plan["action"] in ("continue", "immediate")
        remaining = -1 if automatic else max(0, total_frames - delivered_before)
        return (
            apply,
            plan.get("tail_frames", 0),
            remaining,
            json.dumps(plan, ensure_ascii=False),
        )


class PPCNativeTailAllocation:
    CATEGORY = "PPC/Drama"
    FUNCTION = "allocate"
    RETURN_TYPES = ("BOOLEAN", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "verified_line",
        "native_keep_frames",
        "continuation_frames",
        "continuation_model_frames",
        "reason",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "line": ("STRING", {"forceInput": True}),
                "asr_json": ("STRING", {"forceInput": True}),
                "native_video_frames": ("INT", {"min": 1}),
                "native_audio_samples": ("INT", {"min": 1}),
                "sample_rate": ("INT", {"min": 1}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0}),
                "tail_frames": ("INT", {"min": 0}),
                "fixed_remaining_frames": ("INT", {"min": -1, "default": -1}),
            }
        }

    def allocate(
        self,
        line,
        asr_json,
        native_video_frames,
        native_audio_samples,
        sample_rate,
        fps,
        tail_frames,
        fixed_remaining_frames,
    ):
        # Keep all complete native A/V frames when the content or timing evidence is uncertain.
        if not all(
            isinstance(v, (int, float)) and math.isfinite(v)
            for v in (
                fps,
                sample_rate,
                native_audio_samples,
                native_video_frames,
                tail_frames,
                fixed_remaining_frames,
            )
        ):
            return (
                False,
                max(0, native_video_frames) if type(native_video_frames) is int else 0,
                0,
                0,
                "invalid native metadata",
            )
        if (
            min(fps, sample_rate, native_audio_samples, native_video_frames) <= 0
            or tail_frames < 0
            or fixed_remaining_frames < -1
        ):
            return False, max(0, native_video_frames), 0, 0, "invalid native metadata"
        duration = native_audio_samples / sample_rate
        available = max(0, min(native_video_frames, math.floor(duration * fps + 1e-8)))

        def unchanged(reason):
            return False, available, 0, 0, reason

        try:
            result = json.loads(asr_json)
            # AV-FunASR may wrap a single time-aligned utterance in the usual list envelope.
            utterances = result if isinstance(result, list) else [result]
            if not utterances or not all(isinstance(row, dict) for row in utterances):
                return unchanged("missing ASR record")
            transcript = "".join(str(row.get("text") or "") for row in utterances)
            if not spoken_text(line) or spoken_text(line) != spoken_text(transcript):
                return unchanged("whole utterance unconfirmed; preserve native words")
            end_ms = 0
            for row in utterances:
                stamps = row.get("timestamp") or []
                if not stamps:
                    return unchanged("missing word times")
                for pair in stamps:
                    if not isinstance(pair, list) or len(pair) != 2:
                        return unchanged("invalid word interval")
                    start, end = pair
                    if not all(
                        type(t) in (int, float) and math.isfinite(t) for t in pair
                    ):
                        return unchanged("invalid word interval")
                    if start < end_ms or end <= start:
                        return unchanged("nonmonotone word intervals")
                    end_ms = end
        except (ValueError, TypeError):
            return unchanged("invalid recognition record")
        end = end_ms / 1000
        if end <= 0 or end > duration + 0.5 / fps:
            return unchanged("word timing exceeds available audio")
        last = math.ceil(min(end, duration) * fps - 1e-8)
        required = last + tail_frames
        fixed = fixed_remaining_frames if fixed_remaining_frames >= 0 else None
        if fixed is not None and fixed < required:
            return unchanged("fixed end leaves insufficient speech or hold time")
        target = required if fixed is None else fixed
        verified = final_cut(
            line,
            transcript,
            end,
            duration,
            native_video_frames,
            fps,
            tail_frames / fps,
            fixed,
        )
        if verified.deliver:
            return True, verified.cut_frame, 0, 0, "use existing native A/V"
        if available < last or target <= available:
            return unchanged("native word not fully available")
        missing = target - available
        # Select paired native samples and new images after the continuation's guide frame.
        render = 5 + 17 * max(1, math.ceil((missing + 1 - 5) / 17))
        return (
            True,
            available,
            missing,
            render,
            "continue only the missing native frames",
        )
