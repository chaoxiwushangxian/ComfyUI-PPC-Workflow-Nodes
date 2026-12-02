"""Parse explicitly bound speakers without rewriting the generation prompt."""

from fractions import Fraction
import re
import unicodedata


NAME = r"(?:[\u3400-\u9fff]{1,12}|[A-Za-z][A-Za-z0-9_'-]*(?:[ \t]+[A-Za-z][A-Za-z0-9_'-]*){0,2})"
AUDIO = r"<Audio\s*([12])>"
BINDINGS = (
    re.compile(rf"({NAME})\s*(?:=|:|→|->|uses?|使用|绑定)\s*{AUDIO}(?:\s*(?:作为音色|for voice))?", re.I),
    re.compile(rf"({NAME})\s*\(\s*(?:音色|voice)\s*:?\s*{AUDIO}\s*\)", re.I),
    re.compile(rf"{AUDIO}\s*(?:=|:|→|->)\s*({NAME})", re.I),
)
CLOCK = r"(?:[0-9]+:[0-5][0-9](?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)"
RANGE = re.compile(
    rf"^\s*(?:镜头\s*\d+\s*\(\s*)?(?:from\s+)?(?P<start>{CLOCK})\s*(?:秒|seconds?|s)?\s*"
    rf"(?:[-–—]|至|到|\bto\b)\s*(?P<end>{CLOCK})\s*(?:秒|seconds?|s)?\s*\)?"
    r"(?:\s*[:，,|]\s*|\s*$)", re.I,
)
SHOT = re.compile(r"^\s*(?:\[Shot\s+\d+\]|镜头\s*\d+|第.+?镜头)", re.I)
WITHIN = re.compile(rf"Within this shot,\s*({NAME})\s+is the speaker for this exact line:\s*(<d>[^<>]+</d>)(?:[.!。].*)?", re.I)
NAMED = re.compile(
    rf"(?:台词|内心独白|旁白)\s*\(\s*({NAME})\s*\)\s*:\s*(.+)"
    rf"|({NAME})\s*\(\s*(?:台词|内心独白|旁白|inner monologue|voiceover)\s*\)\s*:\s*(.+)", re.I,
)
PLAIN = re.compile(rf"({NAME})\s*:\s*(.+)")
TAG = re.compile(r"<d>[^<>]+</d>", re.I)
NON_SPEECH = {
    "画面", "动作", "场景", "音效", "环境声", "声音", "音乐", "镜头", "导演", "导演指令",
    "summary", "detailed_description", "overall_soundscape", "non_diegetic_music", "subject_definitions",
    "audio 1", "audio 2", "action", "setting", "camera", "sound", "music", "ambience", "performance",
}


def clock_seconds(value):
    minutes, colon, seconds = value.partition(":")
    return int(minutes) * 60 + Fraction(seconds) if colon else Fraction(minutes)


def parse_named_turns(prompt):
    # NFKC is for matching punctuation only. The original prompt never leaves
    # the caller and neither dialogue nor lip-sync instructions are rewritten.
    lines = unicodedata.normalize("NFKC", prompt).splitlines()
    owners = {}
    content = []
    for line in lines:
        parts = [part.strip().rstrip("。") for part in line.split(";") if part.strip()]
        matches = [next((match for pattern in BINDINGS
                         if (match := pattern.fullmatch(part))), None) for part in parts]
        if matches and all(matches):
            for match in matches:
                first, second = match.groups()
                name, slot = (second, first) if first in ("1", "2") else (first, second)
                name = name.casefold()
                if name in owners and owners[name] != slot:
                    return None
                owners[name] = slot
            continue
        if any(matches):
            return None
        content.append(line.strip())
    if len(owners) != 2 or set(owners.values()) != {"1", "2"}:
        return None

    current = None
    turns = []
    tagged = 0
    for line in content:
        timed = RANGE.match(line)
        if timed:
            current = tuple(map(clock_seconds, timed.group("start", "end")))
            line = line[timed.end():]
        elif (heading := SHOT.match(line)):
            current = None
            line = line[heading.end():].lstrip(" :")
        match = WITHIN.fullmatch(line)
        if match:
            name, speech = match.groups()
        elif (match := NAMED.fullmatch(line)):
            first, first_speech, second, second_speech = match.groups()
            name, speech = (first, first_speech) if first else (second, second_speech)
        elif (match := PLAIN.fullmatch(line)) and match[1].casefold() not in NON_SPEECH:
            name, speech = match.groups()
        else:
            if re.search(r"</?d>|^(?:台词|旁白|内心独白|Within this shot)", line, re.I):
                return None
            continue
        if "<" in speech or ">" in speech:
            if not TAG.fullmatch(speech.strip()):
                return None
            tagged += 1
        if not speech.strip() or name.casefold() not in owners or not current:
            return None
        lo, hi = current
        if hi <= lo or (turns and lo < turns[-1][1]):
            return None
        slot = owners[name.casefold()]
        turns.append((lo, hi, "A" if slot == "1" else "B"))
        current = None  # A second utterance needs its own explicit interval.
    if tagged != len(re.findall(r"<d>", prompt, re.I)) or {turn[2] for turn in turns} != {"A", "B"}:
        return None
    return turns
