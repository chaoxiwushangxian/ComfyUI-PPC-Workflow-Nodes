"""Node 500024. Read authored silent holds. Speech deadlines are not extra silence."""

from __future__ import annotations

import math
import re

from .serialize import pack_error, pack_success
from .visual_shot_window import infer_visual_end

_HOLD = re.compile(r"\b(?:silent|silence|pause|hold)\b|静默|停顿|无对白|无台词", re.I)
_DEADLINE = re.compile(
    r"(?:finish|speak|say)\s+(?:by|within)\s+[\d.]+\s+seconds?|[\d:]+前[说讲]完",
    re.I,
)
_SPAN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:-|–|到|至|to|and)\s*(\d+(?:\.\d+)?)\s*(?:seconds?|s\b|秒)",
    re.I,
)
_VALUE = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(?:seconds?\b|s\b|秒)", re.I)


_VISUAL_STAY = re.compile(r"(?:^|[，,：:！？!?]|[.]\s+)\s*(?:镜头|画面|本镜)?停留\s*(\d+(?:\.\d+)?)\s*秒(?=\s*$|[，,。；;！？!?])")
_ENGLISH_VISUAL_HOLD = re.compile(
    r"(?:^|(?<=[.!?。])[ \t]+)[ \t]*(?:this|the) (?:shot|scene) "
    r"(?:(?:has|contains) no (?:spoken )?dialogue|is dialogue[- ]free)"
    r"(?:,[ \t]*(?:and[ \t]+)?|[ \t]+and[ \t]+)"
    r"(?:hold|holds|holding) for[ \t]+([-−]?\d+(?:\.\d+)?)[ \t]+seconds?\b"
    r"(?=[ \t]*(?:[.!?。;；]|$))",
    re.I | re.M,
)


_NEGATIVE_HOLD = re.compile(
    r"(?:停留|停顿|静默|保持|\bhold(?: for)?|\bpause(?: for)?)\s*[-−]\s*"
    r"\d+(?:\.\d+)?\s*(?:seconds?\b|s\b|秒)", re.I)

_PROHIBITED_TIMED_HOLD = re.compile(
    r"(?:(?:不要|不必|无需|不得|禁止)\s*(?:停留|停顿|静默|保持)\s*"
    r"|\b(?:do not|don['’]t|never|no need to)\s+(?:hold|pause)\s+(?:for\s+|from\s+)?)"
    r"\d+(?:\.\d+)?(?:\s*(?:to|and|[-–—到至])\s*\d+(?:\.\d+)?)?\s*(?:seconds?\b|s\b|秒)",
    re.I,
)


def omit_prohibited_holds(text: str) -> str:
    """Remove negated timing directives from the timing parser's view."""
    return _PROHIBITED_TIMED_HOLD.sub("", text)


def _holds(text: str, *, visual_only: bool = False) -> float:
    clean = re.sub(r"<d>.*?</d>", "", text, flags=re.S)
    clean = omit_prohibited_holds(clean)
    authored = set()
    if visual_only:
        authored = {float(value.replace("−", "-")) for value in _ENGLISH_VISUAL_HOLD.findall(clean)}
        clean = _ENGLISH_VISUAL_HOLD.sub("", clean)
    total = 0.0
    for line in re.split(r"[\n。;；]", clean):
        assert not _NEGATIVE_HOLD.search(line), "invalid_silent_hold"
        if not _HOLD.search(line):
            if visual_only:
                total += sum(float(value) for value in _VISUAL_STAY.findall(line))
            continue
        if " by " in line.lower() or " within " in line.lower() or "前说完" in line or "前讲完" in line:
            line = _DEADLINE.sub("", line)
        spans = _SPAN.findall(line)
        for start, end in spans:
            assert float(end) > float(start), "invalid_silent_hold"
            total += float(end) - float(start)
        if spans:
            line = _SPAN.sub("", line)
        values = _VALUE.findall(line)
        total += sum(float(value) for value in values)
    if authored:
        assert len(authored) == 1, "invalid_silent_hold"
        duration = authored.pop()
        assert 0 < duration <= 120 and (not total or math.isclose(total, duration)), "invalid_silent_hold"
        return duration
    assert math.isfinite(total) and 0 <= total <= 120, "invalid_silent_hold"
    return total


def build_pause_policy(raw: str):
    plan = json_loads(raw)
    untimed_shots = []

    def apply_policy(parsed):
        if parsed["mode"] != "with_voice":
            return parsed
        starts = [shot.get("authored_start") for shot in parsed["shots"]]
        for index, shot in enumerate(parsed["shots"]):
            if shot["visual_only"]:
                start = shot.get("authored_start")
                end = shot.get("authored_end")
                seconds = end - start if start is not None and end is not None else _holds(shot["body"], visual_only=True)
                if not seconds and index + 1 < len(starts) and starts[index] is not None and starts[index + 1] is not None:
                    seconds = starts[index + 1] - starts[index]
                if not seconds and index == len(starts) - 1 and start is not None and end is None:
                    inferred_end = infer_visual_end(parsed, shot, starts)
                    if inferred_end is not None:
                        shot["authored_end"] = inferred_end
                        seconds = inferred_end - start
                if not math.isfinite(seconds) or not 0 < seconds <= 120:
                    untimed_shots.append(str(index + 1))
                    continue
                shot["hold_seconds"] = seconds
            else:
                for row in shot["parts"]:
                    row["pause_before"] = _holds(row["action"])
                    row["pause_after"] = 0.0
                    parsed["rows"][row["source_block"]].update(
                        pause_before=row["pause_before"], pause_after=0.0
                    )
                tail = _holds(shot["tail"])
                shot["parts"][-1]["pause_after"] = tail
                parsed["rows"][shot["source_blocks"][-1]]["pause_after"] = tail
        return parsed

    try:
        apply_policy(plan)
    except AssertionError:
        if not untimed_shots:
            raise
        # Report the first input error even when a later pause is malformed.
    if untimed_shots:
        raise AssertionError("silent_hold_without_duration: shot=" + ",".join(untimed_shots))
    return plan


def json_loads(raw: str):
    import json

    return json.loads(raw)


def run_pause_policy(input_text, input_json=None):
    del input_json
    text = "" if input_text is None else input_text
    try:
        return pack_success(build_pause_policy(text))
    except Exception as exc:
        return pack_error(exc)


class PPCPausePolicy:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"input_text": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("result_text", "result_json", "has_error")
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"
    DESCRIPTION = "Copy authored silent holds onto shot rows. Does not accept code."

    def run(self, input_text):
        return run_pause_policy(input_text)
