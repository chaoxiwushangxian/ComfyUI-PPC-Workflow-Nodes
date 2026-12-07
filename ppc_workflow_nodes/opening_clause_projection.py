"""Preserve connected opening clauses at the final speech prompt boundary."""
import json
import re


DIALOGUE = re.compile(r"<d>(\[[^\]\r\n]{1,24}\])([^<>\r\n]+)</d>")
SHOT = re.compile(r"(?m)^\[Shot\s+[0-9]+\]")
SECOND_BEAT = re.compile(r"(?m)^Beat 2\b")
NEXT_LINE = "As the next line begins,"
EXPLICIT_TIME = re.compile(
    r"\b\d{1,2}:\d{2}(?:\.\d+)?\b|\b\d+(?:\.\d+)?\s*(?:seconds?|frames?)\b", re.IGNORECASE,
)
PROTECTED_SEGMENT = (
    "visual_only", "raw_passthrough", "guide_enabled", "continuation", "authored_shot_windows",
    "authored_visual_windows", "authored_insert_windows", "local_beat_delivery_frames", "authored_visual_delivery_frames",
)
PROTECTED_ROW = (
    "participants", "offscreen", "offscreen_voiceover", "pause_before", "pause_after", "measured_sentence_window",
)


def project_opening(prompt, segment, source_rows):
    if (segment.get("segment_index") != 0 or segment.get("shot") != 0 or segment.get("native_audio") is not True
            or any(segment.get(key) for key in PROTECTED_SEGMENT) or len(SHOT.findall(prompt)) != 1):
        return prompt
    blocks = segment.get("source_blocks", [])
    units = segment.get("speaker_units", [])
    tags = list(DIALOGUE.finditer(prompt))
    if (blocks[:2] != [0, 1] or not len(tags) == len(blocks) == len(units)
            or prompt.count("<d>") != len(tags) or prompt.count("</d>") != len(tags)):
        return prompt
    rows = {row.get("source_block"): row for row in source_rows}
    if None in rows or len(rows) != len(source_rows) or not {0, 1} <= rows.keys():
        return prompt
    first, second = rows[0], rows[1]
    if (first.get("shot") != 0 or not all(first.get(key) for key in ("subject", "voice", "language"))
            or any(first.get(key) != second.get(key) for key in ("shot", "subject", "voice", "language"))):
        return prompt
    for unit, row in zip(units[:2], (first, second), strict=True):
        if (any(row.get(key) for key in PROTECTED_ROW) or unit.get("participants")
                or any(unit.get(key) != row.get(key) for key in ("source_block", "subject", "voice"))):
            return prompt

    opening, following = tags[:2]
    language = f"[{first['language']}]"
    actions = prompt[opening.end():following.start()]
    if (opening[1] != language or following[1] != language
            or (opening[2], following[2]) != (first.get("text"), second.get("text"))
            or not opening[2].endswith(("，", ",")) or not SECOND_BEAT.search(actions)
            or actions.count(NEXT_LINE) != 1 or EXPLICIT_TIME.search(actions)):
        return prompt

    together = f"<d>{language}{opening[2]}{following[2]}</d>"
    actions = actions.replace(NEXT_LINE, "As the second clause begins,", 1)
    cue = "Continue the second clause of the same opening sentence during this action."
    return prompt[:opening.start()] + together + actions + cue + prompt[following.end():]


class PPCOpeningClauseProjection:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"forceInput": True}),
            "segment_json": ("STRING", {"forceInput": True}),
            "source_json": ("STRING", {"forceInput": True}),
        }, "optional": {"enabled": ("BOOLEAN", {"default": False})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "apply"
    CATEGORY = "PPC/Workflow"
    DESCRIPTION = "Join only two verified consecutive clauses from the same voiced opening shot."

    def apply(self, prompt, segment_json, source_json, enabled=False):
        if not enabled:
            return (prompt,)
        try:
            segment = json.loads(segment_json)
            source = json.loads(source_json)
            return (project_opening(prompt, segment, source["rows"]),)
        except (AttributeError, KeyError, TypeError, ValueError):
            return (prompt,)
