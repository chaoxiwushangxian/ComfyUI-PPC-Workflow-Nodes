"""Build header replacements for a contiguous, explicitly timed Chinese multi-shot script."""
import re
from decimal import Decimal, InvalidOperation

SECONDS = r"\d+(?:\.\d{1,3})?"
TIME_RANGE = rf"({SECONDS})[ \t]*秒?[ \t]*[—–~-][ \t]*({SECONDS})[ \t]*秒"
HEADER = re.compile(
    r"(?m)^[ \t]*(?:"
    r"镜头[ \t]*(?P<plain_index>\d+)[ \t]*[（(][ \t]*" + TIME_RANGE
    + r"[ \t]*[）)][ \t]*(?:(?P<colon>[:：])|[｜|]?[ \t]*)"
    + r"|【[ \t]*镜头[ \t]*(?P<wrapped_index>\d+)[ \t]*[｜|][ \t]*" + TIME_RANGE
    + r"[ \t]*】[ \t]*(?=\r?$))"
)

CHINESE_HEADING = re.compile(
    r"(?m)^[ \t]*(?:镜头[ \t]*(?:[（(]|第?[ \t]*[\d一二三四五六七八九十百零〇两])"
    r"|【[ \t]*镜头)"
)


def shot_headers(script, duration):
    try:
        duration = Decimal(str(duration))
    except InvalidOperation:
        return []
    if not duration.is_finite() or duration <= 0:
        return []

    shots = list(HEADER.finditer(script))
    if len(shots) < 2 or re.search(r"\[Shot\s+\d+\]", script, re.I):
        return []
    if len(CHINESE_HEADING.findall(script)) != len(shots):
        return []
    previous_end = Decimal(0)
    changes = []
    for number, match in enumerate(shots, 1):
        wrapped = match["wrapped_index"] is not None
        index_group = "wrapped_index" if wrapped else "plain_index"
        index_position = HEADER.groupindex[index_group]
        index, start, end = map(Decimal, match.groups()[index_position - 1:index_position + 2])
        next_start = shots[number].start() if number < len(shots) else len(script)
        if (index != number or start != previous_end or not start < end <= duration
                or not script[match.end():next_start].strip()):
            return []
        previous_end = end
        if number == 1:
            replacement = "[Shot 1]"
        else:
            minutes, seconds = divmod(start, Decimal(60))
            replacement = f"[Shot {number}] At {int(minutes):02d}:{seconds:06.3f}, the camera cuts to"
        next_char = script[match.end():match.end() + 1]
        if not wrapped and (match["colon"] is None or not next_char.isspace()):
            replacement += " "
        changes.append((match[0], replacement))
    return changes if previous_end == duration else []


def compile_shot_prompt(prompt, duration):
    """Only change matched heading spans; protect every character outside them."""
    changes = shot_headers(prompt, duration)
    if not changes:
        return prompt
    replacements = iter(value for _, value in changes)
    return HEADER.sub(lambda match: next(replacements), prompt)


class PPCH3TimedShotHeaders:
    CATEGORY = "PPC/H3"
    RETURN_TYPES = ("STRING",)
    FUNCTION = "compile"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt": ("STRING", {"forceInput": True}),
                             "duration": ("FLOAT", {"forceInput": True})}}

    def compile(self, prompt, duration):
        return (compile_shot_prompt(prompt, duration),)


NODE_CLASS_MAPPINGS = {"PPCH3TimedShotHeaders": PPCH3TimedShotHeaders}
