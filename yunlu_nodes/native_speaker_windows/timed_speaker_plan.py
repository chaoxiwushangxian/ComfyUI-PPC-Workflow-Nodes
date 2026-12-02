"""Schedule explicitly bound, untimed dialogue before H3 generation."""

from fractions import Fraction
import math
import re
import unicodedata

from .named_turns import (
    RANGE, TAG, has_unparsed_speech, named_utterance, parse_named_turns, split_bindings,
)


EXISTING_TIMING = re.compile(
    r"\b(?:at|from)\s+\d+:\d{2}|\d+(?:\.\d+)?\s*(?:秒)?\s*[-–—至到]\s*\d+(?:\.\d+)?\s*(?:秒|seconds?)",
    re.I,
)
PAUSE = re.compile(
    r"(?:停顿\s*|pause(?:\s+for)?\s+)(\d+(?:\.\d+)?)\s*(?:秒|seconds?|s)[.。]?", re.I,
)
HAN = re.compile(r"[\u3400-\u9fff]")
WORDS = re.compile(r"[A-Za-z0-9]+")
LABEL_PUNCTUATION = str.maketrans("：（）", ":()")


def minimum_speech_ms(speech):
    # A conservative estimate, independent of the remaining shot budget.
    # Give short lines room to finish without stretching them across the shot.
    value = re.sub(r"^\[[A-Za-z]+\]", "", speech.strip())
    glyphs, words = len(HAN.findall(value)), len(WORDS.findall(value))
    if not glyphs and not words:
        return None
    return max(400, glyphs * 250 + words * 420 + 140)


def prepare_timed_prompt(prompt, duration, is_final, tail_seconds, voice_bindings):
    lines = prompt.splitlines(keepends=True)
    # Single-character punctuation folding allows the matching spans to be
    # applied to the original source verbatim, including its dialogue text.
    normalized = [line.rstrip("\r\n").translate(LABEL_PUNCTUATION) for line in lines]
    if any(RANGE.match(line) or EXISTING_TIMING.search(line) for line in normalized):
        return prompt
    if re.search(r"(?im)^\s*[AB] alone speaks with <Audio", prompt):
        return prompt

    declared, content = split_bindings(normalized)
    supplied, unparsed = split_bindings(unicodedata.normalize("NFKC", voice_bindings).splitlines())
    if declared is None or supplied is None or any(line.strip() for _, line in unparsed):
        return prompt
    if any(name in declared and declared[name] != slot for name, slot in supplied.items()):
        return prompt
    owners = {**declared, **supplied}
    if len(owners) != 2 or set(owners.values()) != {"1", "2"}:
        return prompt

    try:
        available = Fraction(str(duration)) * 1000
        tail = Fraction(str(tail_seconds)) * 1000 if is_final else 0
    except (ValueError, ZeroDivisionError):
        return prompt
    if available <= 0 or tail < 0:
        return prompt

    default_newline = "\r\n" if "\r\n" in prompt else "\n"
    cursor = 100
    changes = {}
    pause = 0
    names = {}
    for index, original in content:
        stripped = original.lstrip()
        utterance = named_utterance(stripped)
        if utterance is None:
            if has_unparsed_speech(stripped):
                return prompt
            if timed_pause := PAUSE.fullmatch(stripped.strip()):
                pause += math.ceil(Fraction(timed_pause[1]) * 1000)
            continue

        name, (lo, hi) = utterance
        slot = owners.get(name.casefold())
        if slot is None:
            return prompt
        indent = len(original) - len(stripped)
        lo, hi = lo + indent, hi + indent
        source = lines[index][lo:hi]
        if tagged := TAG.fullmatch(source):
            speech = tagged[0][3:-4]
            converted = lines[index]
        elif "<" not in source and ">" not in source:
            # Two roles on one physical line do not provide two independently
            # delimited utterances. Preserve the whole prompt in that case.
            if any(named_utterance(part.strip().translate(LABEL_PUNCTUATION))
                   for part in re.split(r"[。！？;；]", source)[1:]):
                return prompt
            speech = source
            converted = f"{lines[index][:lo]}<d>{source}</d>{lines[index][hi:]}"
        else:
            return prompt
        length = minimum_speech_ms(speech)
        if length is None:
            return prompt

        start = cursor + (max(120, pause) if changes else pause)
        end = start + length
        original_line = lines[index]
        newline = original_line[len(original):] or default_newline
        changes[index] = f"{start // 1000}.{start % 1000:03d}–{end // 1000}.{end % 1000:03d} 秒:{newline}{converted}"
        cursor = end
        pause = 0
        names.setdefault(name.casefold(), name)
    if {owners[name] for name in names} != {"1", "2"} or cursor + max(pause, tail) > available:
        return prompt

    # Keep an explicit binding in the same prompt consumed by generation and
    # the router. Existing authored bindings remain exactly where they were.
    header = "".join(f"{names[name]} = <Audio {slot}>{default_newline}"
                     for name, slot in supplied.items() if name not in declared)
    candidate = header + "".join(changes.get(i, line) for i, line in enumerate(lines))
    return candidate if parse_named_turns(candidate) is not None else prompt


class PPCH3TimedSpeakerPlan:
    CATEGORY = "PPC/H3"
    FUNCTION = "prepare"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"forceInput": True}),
            "duration": ("FLOAT", {"forceInput": True, "min": 0.0}),
            "is_final": ("BOOLEAN", {"default": False}),
            "tail_seconds": ("FLOAT", {"default": 0.5, "min": 0.0}),
            "voice_bindings": ("STRING", {"multiline": True, "default": ""}),
        }}

    def prepare(self, prompt, duration, is_final, tail_seconds, voice_bindings):
        return (prepare_timed_prompt(prompt, duration, is_final, tail_seconds, voice_bindings),)
