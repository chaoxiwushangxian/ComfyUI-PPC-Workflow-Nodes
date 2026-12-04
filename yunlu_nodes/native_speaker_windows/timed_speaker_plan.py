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
    r"(?:(?:(?:两人|双方|[AB])\s*)?(?:停顿|静默|沉默)\s*(?:约莫|大约|约|大概|至少)?\s*"
    r"(?P<zh>\d+(?:\.\d+)?|半|一|两|二)\s*秒(?:钟)?"
    r"|pause(?:\s+for)?\s+(?P<en>\d+(?:\.\d+)?)\s*(?:seconds?|s))[.。]?", re.I,
)
ACTION = re.compile(r"^(?:动作|导演指令)\s*:\s*(.*)$")
QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"')
PAUSE_SECONDS = {"半": Fraction(1, 2), "一": Fraction(1), "两": Fraction(2), "二": Fraction(2)}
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


def authored_pause_ms(direction):
    direction = direction.strip()
    action = ACTION.fullmatch(direction)
    if action:
        unquoted = QUOTED.sub("…", action[1])
        clauses = re.split(r"[，,。；;]", unquoted)
    else:
        clauses = [direction]
    matches = [match for clause in clauses if (match := PAUSE.fullmatch(clause.strip()))]
    if len(matches) != 1:
        return None if matches else 0
    value = matches[0]["zh"] or matches[0]["en"]
    seconds = PAUSE_SECONDS[value] if value in PAUSE_SECONDS else Fraction(value)
    return math.ceil(seconds * 1000)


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
            stated_pause = authored_pause_ms(stripped)
            if stated_pause is None:
                return prompt
            pause += stated_pause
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



SINGLE_SPEECH = re.compile(r"^[ \t]*(?:角色[ \t]*)?([AB])\s*:\s*(\S.*)$", re.I)


def prepare_single_reference_prompt(prompt, duration, is_final, tail_seconds, owner):
    """Schedule closed A/B handoffs without expanding or replacing dialogue."""
    if owner not in ("A", "B"):
        return prompt
    try:
        budget_ms = Fraction(str(duration)) * 1000
        hold_ms = Fraction(str(tail_seconds)) * 1000 if is_final else 0
    except (ValueError, ZeroDivisionError):
        return prompt
    if budget_ms <= 0 or hold_ms < 0:
        return prompt

    lines = prompt.splitlines(keepends=True)
    cursor = 100
    pause = 0
    changes = {}
    roles = set()
    for index, original in enumerate(lines):
        line = original.rstrip("\r\n")
        normalized = line.translate(LABEL_PUNCTUATION)
        if EXISTING_TIMING.search(normalized) or RANGE.match(normalized):
            return prompt
        read = SINGLE_SPEECH.fullmatch(normalized)
        if read is None:
            if has_unparsed_speech(normalized.strip()):
                return prompt
            stated_pause = authored_pause_ms(normalized)
            if stated_pause is None:
                return prompt
            if changes:
                pause += stated_pause
            continue

        role = read[1].upper()
        source = line[slice(*read.span(2))]
        if TAG.fullmatch(source):
            spoken = source[3:-4]
        elif "<" not in source and ">" not in source and not re.search(r"[。！？;；][ \t]*[AB][：:]", source):
            spoken = source
            source = f"<d>{source}</d>"
        else:
            return prompt
        length = minimum_speech_ms(spoken)
        if length is None:
            return prompt
        start = cursor + (max(120, pause) if changes else 0)
        stop = start + length
        binding = "with <Audio 1>" if role == owner else "without a voice reference"
        clock = lambda value: f"{value // 60000}:{value // 1000 % 60:02d}.{value % 1000:03d}"
        changes[index] = (f"{role} alone speaks {binding} from {clock(start)}, "
                          f"finishes by {clock(stop)}: {source}{original[len(line):]}")
        roles.add(role)
        cursor, pause = stop, 0

    if roles != {"A", "B"} or cursor + max(pause, hold_ms) > budget_ms:
        return prompt
    return "".join(changes.get(index, line) for index, line in enumerate(lines))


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
        }, "optional": {
            "single_reference_role": (["disabled", "A", "B"], {"default": "disabled"}),
        }}

    def prepare(self, prompt, duration, is_final, tail_seconds, voice_bindings,
                single_reference_role="disabled"):
        if single_reference_role != "disabled":
            if voice_bindings.strip():
                return (prompt,)
            return (prepare_single_reference_prompt(prompt, duration, is_final, tail_seconds, single_reference_role),)
        return (prepare_timed_prompt(prompt, duration, is_final, tail_seconds, voice_bindings),)
