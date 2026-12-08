"""Prompt projection and shot-scope nodes 720002, 720004, 720005, 720006, 720009, 720013.

Dialogue tags are split out and copied back. Assertions reject a result whose
``<d>`` spans differ from the input.
"""

from __future__ import annotations

import json
import re

from .serialize import pack_error, pack_success


def _run(builder):
    def run(input_text, input_json="", **options):
        text = "" if input_text is None else input_text
        extra = "" if input_json is None else input_json
        try:
            return pack_success(builder(text, extra, **options))
        except Exception as exc:
            return pack_error(exc)

    return run


def _clock(value):
    parts = value.split(":")
    return float(parts[-1]) + (60 * float(parts[0]) if len(parts) == 2 else 0)


def _stamp(value):
    return str(int(value // 60)).zfill(2) + ":" + ("%06.3f" % (value % 60))


def _number(value):
    return str(round(value, 3))


def _mapped(value, points):
    if not points:
        return value
    if value <= points[0][0]:
        return points[0][1]
    for (left, left_out), (right, right_out) in zip(points, points[1:]):
        if left <= value < right:
            return left_out + (right_out - left_out) * (value - left) / (right - left)
    return points[-1][1]


def _project(text, points, local_prose=False):
    points = sorted(points)
    pieces = re.split(r"(<d>.*?</d>)", text, flags=re.S)

    for index in range(0, len(pieces), 2):
        def token(match, piece_index=index):
            lead = " " + pieces[piece_index][: match.start()].lower().rstrip()
            return (
                _stamp(_mapped(_clock(match[0]), points))
                if not re.search(r"\b(?:aspect|ratio|format)\b", lead[-60:])
                and lead.endswith(
                    (" from", " to", " between", " and", " at", " through", " until", " by", " duration is", " duration:")
                )
                else match[0]
            )

        def span(match, piece_index=index):
            framed = re.search(r"(?:\[shot \d+\]|\bbeat \d+,?)\s*$", pieces[piece_index][: match.start()], re.I)
            return (
                match[1]
                + _number(_mapped(float(match[2]), points))
                + match[3]
                + _number(_mapped(float(match[4]), points))
                + (match[5] or "")
                if "second" in match[0].lower()
                or framed
                and re.match(r"\s*(?:[,;，；!?]|[.:](?!\d)|$)", pieces[piece_index][match.end() :])
                else match[0]
            )

        def numeric(match, piece_index=index):
            lead = pieces[piece_index][: match.start()].lower().rstrip()
            allowed = lead.endswith(("begins", "starts", "continues", "ends", "stops", "musical phrase")) and any(
                word in lead[-100:] for word in ("music", "track", "score", "ambience", "soundscape")
            )
            return match[1] + " " + _number(_mapped(float(match[2]), points)) if allowed else match[0]

        if local_prose:
            pieces[index] = pieces[index].replace("global clock", "local clock of this generated clip").replace(
                "global positions in this one video", "local positions within this generated clip"
            )
        pieces[index] = re.sub(r"\b\d{2}:\d{2}(?:\.\d+)?\b", token, pieces[index])
        pieces[index] = re.sub(
            r"(\b(?:from|between)\s+)(\d+(?:\.\d+)?)(\s*(?:seconds?\s+)?(?:to|and)\s+)(\d+(?:\.\d+)?)(\s*seconds?\b)?",
            span,
            pieces[index],
            flags=re.I,
        )
        pieces[index] = re.sub(
            r"\b(at|through|until) +(\d+(?:\.\d+)?)(?= *[,;.\n]|$)",
            numeric,
            pieces[index],
            flags=re.I,
        )
    return "".join(pieces)


def _shot_points(entry):
    local = []
    if entry["source_start"] is not None:
        local.append((entry["source_start"], 0))
    if entry["source_end"] is not None:
        local.append((entry["source_end"], entry["planned_seconds"]))
    for row in entry["rows"]:
        if row["source_clock"]:
            local.extend(zip(row["source_clock"], [row["action_start"], row["end"]]))
    if entry["source_tail"]:
        local.extend(zip(entry["source_tail"], [entry["tail_start"], entry["tail_end"]]))
    return local


def _scope_final_caption(detail, segment, plan):
    shot = segment.get("shot")
    if type(shot) is not int or segment.get("submitted_authored_cut_group") or segment.get("raw_passthrough"):
        return detail
    if not any(type(s.get("shot")) is int and s["shot"] > shot for s in plan.get("segments", [])):
        return detail
    # A shared instruction can pair a permanent package label with a final-shot-only caption.
    # Drop only the latter before its film-wide timestamps are clamped into this shot.
    clause = (
        r',\s+and the (?:closing|final) on-screen (?:line|caption|text) '
        r'(?:“[^”<>\n]+”|"[^"<>\n]+") appearing only in the final shot'
        r'(?: from \d{2}:\d{2}(?:\.\d+)? to \d{2}:\d{2}(?:\.\d+)?)?(?=\.[ \t]*(?:\n|$))'
    )
    pieces = re.split(r"(<d>.*?</d>)", detail, flags=re.S)
    pieces[::2] = [re.sub(clause, "", piece, flags=re.I) for piece in pieces[::2]]
    return "".join(pieces)


def _group_shot_headers(details):
    # A line inside a spoken utterance is never a shot boundary.
    return [match for match in re.finditer(
        r"<d>.*?</d>|(?P<header>^\[Shot (\d+)\] At (\d{2}):(\d{2}\.\d{3}),)",
        details, flags=re.M | re.S,
    ) if match["header"]]


def _owns_local_shot_clock(segment):
    if segment.get("submitted_authored_cut_group") is not True:
        return False
    cuts = segment.get("local_cut_frames", [])
    frames = segment.get("keep_count")
    if not isinstance(frames, int) or not isinstance(cuts, list) or len(cuts) < 2:
        return False
    if any(type(frame) is not int for frame in cuts) or cuts[0] != 0 or cuts[-1] >= frames:
        return False
    if any(a >= b for a, b in zip(cuts, cuts[1:])):
        return False
    detailed = segment["prompt"].partition("detailed_description:")[2].partition("overall_soundscape:")[0]
    starts = [header.group(2, 3, 4) for header in _group_shot_headers(detailed)]
    return len(starts) == len(cuts) and all(
        int(number) == index and abs((60 * int(minute) + float(second)) * 24 - frame) <= 0.5
        for index, ((number, minute, second), frame) in enumerate(zip(starts, cuts), 1)
    )


def _authored_group_rows(segment, info):
    """Match spoken blocks inside each accepted shot, using that shot's timing and role evidence."""
    cuts = segment["local_cut_frames"]
    details = segment["prompt"].partition("detailed_description:")[2].partition("overall_soundscape:")[0]
    headers = _group_shot_headers(details)
    shot_bodies = [details[header.end():next_header.start()]
                   for header, next_header in zip(headers, headers[1:])]
    shot_bodies.append(details[headers[-1].end():])
    windows = segment.get("authored_shot_windows", [])
    origins = segment.get("grouped_source_provenance", [])
    entries = info.get("windows") or info.get("shots") or []
    result = []
    for index, (start, end, body) in enumerate(zip(cuts, cuts[1:] + [segment["keep_count"]], shot_bodies)):
        tags = re.findall(r"<d>.*?</d>", body, flags=re.S)
        if not tags:
            continue
        # Keep already-authored speaker directions untouched when the clock or ownership is ambiguous.
        unresolved = [None] * len(tags)
        metadata = None
        if index < len(windows):
            window = windows[index]
            if window.get("start") == start and window.get("end") == end:
                metadata = window.get("metadata")
        elif index < len(origins):
            metadata = origins[index]
        if not metadata:
            result.extend(unresolved)
            continue
        blocks = metadata.get("source_blocks")
        if blocks is None:
            blocks = [item["source_block"] for item in metadata.get("action_provenance", [])]
        matching = [entry for entry in entries if entry.get("shot") == metadata.get("shot")
                    and all(block in entry.get("source_blocks", []) for block in blocks)]
        if len(matching) != 1 or len(blocks) != len(tags):
            result.extend(unresolved)
            continue
        entry = matching[0]
        rows = [row for row in entry["rows"] if row["source_block"] in blocks]
        evidence = {item["source_block"]: item.get("raw_dialogue") for item in metadata.get("action_provenance", [])}
        if ([row["source_block"] for row in rows] != blocks or entry["planned_seconds"] <= 0
                or any(evidence.get(block) and evidence[block] != tag for block, tag in zip(blocks, tags))):
            result.extend(unresolved)
            continue
        scale = (end - start) / 24 / entry["planned_seconds"]
        def local(seconds):
            return min(end / 24, max(start / 24, start / 24 + seconds * scale))
        for position, row in enumerate(rows):
            limit = rows[position + 1]["action_start"] if position + 1 < len(rows) else entry["planned_seconds"]
            result.append(dict(row, start=local(row["start"]), pause_before=row["pause_before"] * scale,
                               _scope=metadata, _deadline=local(limit)))
    return result


def build_duration_projection(segment_text: str, plan_text: str):
    segment = json.loads(segment_text)
    if segment.get("text_only_authored_take") is True and segment.get("raw_passthrough") is True:
        return segment
    if _owns_local_shot_clock(segment):
        return segment
    plan = json.loads(plan_text)
    info = plan.get("duration_estimate", {})
    if plan["mode"] == "without_voice" and info.get("budget_sufficient"):
        global_points = [
            (left + (entry["source_global_origin"] if entry["source_local_clock"] else 0), right + entry["output_start"] / 24)
            for entry in info.get("windows", info["shots"])
            for left, right in _shot_points(entry)
        ]
        entry = info["windows"][segment["segment_index"]] if info.get("windows") else info["shots"][segment["shot"]]
        prompt = segment["prompt"]
        local = _shot_points(entry)
        head, separator, body = prompt.partition("detailed_description:\n")
        detail, separator_2, tail = body.partition("overall_soundscape:\n")
        assert separator and separator_2, "duration_projection_sections"
        old_detail = detail
        detail = _scope_final_caption(detail, segment, plan)
        detail = _project(detail, local, True)
        segment["duration_projection"] = {"original_detail": old_detail, "projected_detail": detail}
        segment["timing_projection_pending"] = {
            "head": head,
            "tail": tail,
            "detail": detail,
            "global_points": global_points,
            "planned_seconds": entry["planned_seconds"],
        }
    return segment


def build_projection_apply(segment_text: str, plan_text: str):
    segment = json.loads(segment_text)
    json.loads(plan_text)
    if "timing_projection_pending" in segment:
        data = segment.pop("timing_projection_pending")
        head = data["head"]
        tail = data["tail"]
        detail = data["detail"]
        global_points = data["global_points"]
        data["head"] = _project(head, global_points, True)
        data["tail"] = _project(tail, global_points)
        segment["timing_projection_pending"] = data
    return segment


# Require an authored instruction, rather than guessing a duration from the action.
_ON_CAMERA_HOLD = re.compile(
    r"^[ \t]*(?:silent hold|hold in silence|pause without speaking) for "
    r"(?P<english>\d+(?:\.\d+)?) seconds? before (?:speaking(?: again)?|the next line)"
    r"[.!]?[ \t]*$"
    r"|^[ \t]*(?:(?:保持)?静默|停顿|不说话)\s*(?P<chinese>\d+(?:\.\d+)?)\s*秒"
    r"\s*(?:后|之后)?\s*再(?:说话|开口|说下一句)[。！]?[ \t]*$",
    re.I | re.M,
)
_ACTION_BEFORE_DIALOGUE = re.compile(
    r"\b(?:stops?|finishes?|completes?)\s+[a-z]+ing\b"
    r"|\bcomes? to a stop\b|\bslows? to a stop\b"
    r"|\b[a-z]+ing\s+(?:(?:gradually|finally)\s+)?stops?\b"
    r"|\bthen\s+(?:(?:she|he|they|the speaker)\s+)?(?:speaks?|says?)\b"
    r"|(?:之后|完成后|结束后|停下后|停止后|再)(?:才)?(?:开口|说话|说出)",
    re.I,
)
_ACTION_DURING_DIALOGUE = re.compile(
    r"\b(?:while (?:speaking|saying)|as (?:she|he|they) (?:speaks?|says?)"
    r"|at the (?:start|end) of this line)\b|边说边|说话时|开口的同时",
    re.I,
)


_NEGATED_ORDER = re.compile(
    r"\b(?:do not|does not|don['’]t|never|without)\s+(?:stop|finish|complete)\b"
    r"|(?:不要|不必|无需|不应|禁止)(?:先|再|等)",
    re.I,
)


def _on_camera_cue(action, has_previous_line):
    # Inspect the authored action, not the trailing model-facing speaker label.
    action = re.sub(r"(?m)^[ \t]*<Subject\s+\d+>[^\n]*\bS\d+\b[^\n]*$", "", action.replace("\r\n", "\n"))
    holds = {float(m["english"] or m["chinese"]) for m in _ON_CAMERA_HOLD.finditer(action)}
    if len(holds) == 1 and 0 < (seconds := next(iter(holds))) <= 120:
        reference = "after the preceding assigned line ends" if has_previous_line else "before this line"
        return (f"Keep {seconds:g} seconds without speech {reference}, while performing the "
                "real-time actions described for that interval. Say the following line only once. "), seconds
    if not _ACTION_DURING_DIALOGUE.search(action) and any(
        _ACTION_BEFORE_DIALOGUE.search(clause) and not _NEGATED_ORDER.search(clause)
        for clause in re.split(r"[.!?。！？\n]+", action)
    ):
        return ("Keep the stated order: finish the actions that precede this line, then speak it once. "
                "Do not move these words to the beginning of the clip or repeat them later. "), None
    return None, None


def build_clip_timing(segment_text: str, plan_text: str, *, preserve_on_camera_order: bool = False):
    segment = json.loads(segment_text)
    if segment.get("text_only_authored_take") is True and segment.get("raw_passthrough") is True:
        return segment
    plan = json.loads(plan_text)
    grouped = _owns_local_shot_clock(segment)
    if "timing_projection_pending" in segment:
        data = segment.pop("timing_projection_pending")
        head = data["head"]
        tail = data["tail"]
        detail = data["detail"]
        planned = data["planned_seconds"]
        before = re.findall(r"<d>.*?</d>", segment["prompt"], flags=re.S)

        def total_duration(match):
            return match[1] + _number(plan["actual_seconds"]) + match[2]

        def film_duration(match):
            return _number(plan["actual_seconds"]) + "-second"

        if "-second" in head.lower():
            head = re.sub(
                r"\b[0-9.]+-second\b(?=\s+(?:(?:continuous|high-end|commercial|fashion|authored)\s+){0,3}(?:video|film|clip|take|showcase|timeline)\b)",
                film_duration,
                head,
                flags=re.I,
            )
        if "duration" in head.lower():
            head = re.sub(
                r"((?:total|overall|film|video)\s+duration\s*(?:is|:|=)?\s*)\d+(?:\.\d+)?(\s*(?:seconds?|s\b))",
                total_duration,
                head,
                flags=re.I,
            )
        vocal = (
            "Do not add speech. "
            if segment["visual_only"]
            else "Speak only the assigned words at the authored natural pace; after the last word, "
        )
        timing = (
            "This clip uses local action times from 00:00.000 to "
            + _stamp(planned)
            + ". Summary and soundtrack clocks describe the complete film timeline. "
            + vocal
            + "Complete the authored silent ending actions and music without adding speech.\n"
        )
        out = head + "detailed_description:\n" + timing + detail + "overall_soundscape:\n" + tail
        assert re.findall(r"<d>.*?</d>", out, flags=re.S) == before, "duration_projection_dialogue"
        segment["prompt"] = out
    info = plan.get("duration_estimate", {})
    scheduled = info.get("budget_sufficient")
    if (plan["mode"] == "without_voice" and (scheduled or preserve_on_camera_order)
            and not segment.get("visual_only")):
        before = re.findall(r"<d>.*?</d>", segment["prompt"], flags=re.S)
        if grouped:
            rows = _authored_group_rows(segment, info) if scheduled else []
        elif scheduled:
            entry = info["windows"][segment["segment_index"]] if info.get("windows") else info["shots"][segment["shot"]]
            rows = [row for row in entry["rows"] if row["source_block"] in segment["source_blocks"]]
        else:
            rows = [{"source_block": block} for block in segment.get("source_blocks", ())]

        def role(text):
            text = re.sub(r"[\s_-]+", " ", text.lower()).replace("offscreen", "off screen").replace(
                "voiceover", "voice over"
            ).replace("oncamera", "on camera")
            found = None
            latest = -1
            positives = [
                "voice over", "narrator", "narration", "旁白", "画外音", "解说",
                "speaks off screen", "says off screen", "off screen voice", "off screen speaker",
            ]
            negatives = [
                "speaks on camera", "says on camera", "speaks on screen", "on camera speech",
                "on camera presenter", "on screen presenter", "对镜头说", "对着镜头说", "出镜口播", "现场口播",
            ]
            for word in positives + negatives:
                at = text.rfind(word)
                if at > latest and not any(
                    text[:at].rstrip().endswith(prefix)
                    for prefix in ("no", "not", "without", "not a", "not an", "无", "没有", "不是", "不要", "禁止")
                ):
                    latest = at
                    found = word in positives
            return found

        def is_voice(row):
            owner = row.get("_scope", segment)
            origins = {item["source_block"]: item["original_action"] for item in owner.get("action_provenance", [])}
            units = {item["source_block"]: item for item in owner.get("speaker_units", segment.get("speaker_units", []))}
            definitions = owner.get("source_metadata", {}).get("header", "").split("summary:", 1)[0]
            action = origins.get(row["source_block"], "")
            value = role(action)
            if value is not None:
                return value
            unit = units.get(row["source_block"], {})
            subject = unit.get("subject")
            matches = re.findall(r"\(S(\d+)\)", action)
            speaker = matches[-1] if matches else None
            blocks = re.split(r"(?m)(?=^\s*<Subject\s+\d+>)", definitions)
            for block in blocks:
                subject_match = re.match(r"\s*<Subject\s+(\d+)>", block)
                if (subject_match and subject and subject_match[1] == subject) or (
                    speaker and re.search(r"\(S" + speaker + r"\)", block)
                ):
                    value = role(block.split("<Picture ", 1)[0])
                    if value is not None:
                        return value
            return False

        if len(rows) == len(before):
            def voice_event(match):
                index = cursor.pop()
                cursor.append(index + 1)
                row = rows[index]
                if row is None:
                    return match[0]
                if not is_voice(row):
                    if not preserve_on_camera_order:
                        return match[0]
                    owner = row.get("_scope", segment)
                    evidence = [
                        item for item in owner.get("action_provenance", ())
                        if item["source_block"] == row["source_block"]
                    ]
                    if len(evidence) != 1 or evidence[0].get("raw_dialogue") != match[0]:
                        return match[0]
                    cue, seconds = _on_camera_cue(evidence[0]["original_action"], index > 0)
                    if cue:
                        ordered.append({"source_block": row["source_block"], "silence_seconds": seconds})
                        return cue + match[0]
                    return match[0]
                if not scheduled:
                    return match[0]
                onset = max(0, row["start"])
                if grouped:
                    limit = row["_deadline"]
                else:
                    limit = rows[index + 1]["action_start"] if index + 1 < len(rows) else entry["planned_seconds"]
                cue = "At " + _stamp(onset) + ", the off-screen narrator begins the following complete line as one fluent, connected utterance. "
                cue += "Use natural phrase breaks only at its written punctuation; keep words connected through the visual action and reference changes. "
                cue += "Finish the line naturally within this shot, then leave the remaining action to the requested music and ambience. "
                events.append(
                    {
                        "source_block": row["source_block"],
                        "onset": onset,
                        "deadline": limit,
                        "pause_before": row["pause_before"],
                    }
                )
                return cue + match[0]

            head, separator, body = segment["prompt"].partition("detailed_description:\n")
            detail, separator_2, tail = body.partition("overall_soundscape:\n")
            events = []
            ordered = []
            cursor = [0]
            detail = re.sub(r"<d>.*?</d>", voice_event, detail, flags=re.S)
            if ordered:
                segment["native_on_camera_order"] = {"events": ordered, "frame_budget_unchanged": True}
            if events:
                detail += (
                    "\nThe scheduled voice entry takes priority over a musical introduction. "
                    "Music and effects accompany the narrator underneath; they do not delay or restart the spoken line.\n"
                )
                segment["native_voice_entry"] = {
                    "version": "no_ref_voiceover_entry_v2",
                    "events": events,
                    "frame_budget_unchanged": True,
                }
            if events or ordered:
                segment["prompt"] = head + separator + detail + separator_2 + tail
                assert re.findall(r"<d>.*?</d>", segment["prompt"], flags=re.S) == before, "voice_entry_dialogue_changed"
    return segment


run_duration_projection = _run(build_duration_projection)
run_projection_apply = _run(build_projection_apply)
run_clip_timing = _run(build_clip_timing)
