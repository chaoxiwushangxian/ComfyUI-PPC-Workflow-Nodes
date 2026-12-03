"""Infer an omitted end from the author's closing visual-shot clock."""

import math
import re


_STAMP = r"\d+:[0-5]\d(?:\.\d+)?"
_BEAT = re.compile(
    rf"^Beat\s+\d+\s*[—–:-]\s*({_STAMP})\s*[–—-]\s*({_STAMP})\s*[:：]",
    re.I,
)
_SUMMARY = re.compile(r"^summary:[ \t]*(.*?)(?=^\w+:[ \t]*$|\Z)", re.I | re.M | re.S)
_TOTAL = re.compile(
    r"\b(\d+(?:\.\d+)?)[- ]seconds?\b(?:[ \t]+(?:[A-Za-z][\w-]*|\d+:\d+)){0,6}"
    r"\s+(?:story|film|video|clip|take|showcase|narrative)\b",
    re.I,
)


def _seconds(stamp):
    minutes, seconds = stamp.split(":")
    return int(minutes) * 60 + float(seconds)


def infer_visual_end(plan, shot, starts):
    start = starts[-1]
    summary = _SUMMARY.search(plan.get("header", ""))
    totals = {float(value) for value in _TOTAL.findall(summary[1])} if summary else set()
    beats = [line.strip() for line in shot["body"].splitlines() if re.match(r"\s*Beat\s+\d+", line, re.I)]
    if beats:
        matches = [_BEAT.match(line) for line in beats]
        if not all(matches):
            return None
        spans = [tuple(_seconds(stamp) for stamp in match.groups()) for match in matches]
        if (not math.isclose(spans[0][0], start)
                or any(end <= begin for begin, end in spans)
                or any(not math.isclose(end, begin) for (_, end), (begin, _) in zip(spans, spans[1:]))):
            return None
        end = spans[-1][1]
        if totals and (len(totals) != 1 or not math.isclose(end, next(iter(totals)))):
            return None
    elif (len(totals) == 1 and starts[0] == 0 and all(value is not None for value in starts)
          and all(left < right for left, right in zip(starts, starts[1:]))):
        end = next(iter(totals))
    else:
        return None
    return end if 0 < end - start <= 120 else None
