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
ROLE_NOTE = re.compile(r"^(?:角色|人物)\s*:\s*(.*)$")
ROLE_NOTE_OWNER = re.compile(r"^([AB])(?=\s|外观|音色|在|用|[:(])")
ROLE_NOTE_AUDIO = re.compile(r"音色\s*(?:使用|用|绑定|[:=])\s*@(?:音频|音色)\s*([12])(?!\d)")
NON_SPEECH = {
    "画面", "动作", "场景", "音效", "环境声", "声音", "音乐", "镜头", "导演", "导演指令",
    "角色", "人物", "参考用途", "收尾",
    "summary", "detailed_description", "overall_soundscape", "non_diegetic_music", "subject_definitions",
    "audio 1", "audio 2", "action", "setting", "camera", "sound", "music", "ambience", "performance",
}


def clock_seconds(value):
    minutes, colon, seconds = value.partition(":")
    return int(minutes) * 60 + Fraction(seconds) if colon else Fraction(minutes)


def split_bindings(lines):
    owners = {}
    content = []
    for index, line in enumerate(lines):
        note = ROLE_NOTE.fullmatch(line.strip())
        if note and re.search(r"@(?:音频|音色)", note[1]):
            name = ROLE_NOTE_OWNER.match(note[1])
            refs = ROLE_NOTE_AUDIO.findall(note[1])
            roles = {match[1] for clause in re.split(r"[；;]", note[1])
                     if (match := ROLE_NOTE_OWNER.match(clause.strip()))}
            if (not name or roles != {name[1]} or len(refs) != 1
                    or len(re.findall(r"@(?:音频|音色)", note[1])) != 1):
                return None, []
            owner, slot = name[1].casefold(), refs[0]
            if owner in owners and owners[owner] != slot:
                return None, []
            owners[owner] = slot
            content.append((index, line))
            continue
        parts = [part.strip().rstrip("。") for part in line.split(";") if part.strip()]
        matches = [next((match for pattern in BINDINGS
                         if (match := pattern.fullmatch(part))), None) for part in parts]
        if matches and all(matches):
            for match in matches:
                first, second = match.groups()
                name, slot = (second, first) if first in ("1", "2") else (first, second)
                name = name.casefold()
                if name in owners and owners[name] != slot:
                    return None, []
                owners[name] = slot
            continue
        if any(matches):
            return None, []
        content.append((index, line))
    return owners, content


def named_utterance(line):
    """Return the name and speech span, leaving compiler directions outside it."""
    if match := WITHIN.fullmatch(line):
        return match[1], match.span(2)
    if match := NAMED.fullmatch(line):
        return (match[1], match.span(2)) if match[1] else (match[3], match.span(4))
    if (match := PLAIN.fullmatch(line)) and match[1].casefold() not in NON_SPEECH:
        return match[1], match.span(2)
    return None


def has_unparsed_speech(line):
    return bool(re.search(
        r"</?d>|^(?:台词|旁白|内心独白|Within this shot|[AB]\s*的\s*(?:台词|旁白|内心独白)\s*:)",
        line, re.I,
    ))


def parse_named_turns(prompt):
    # NFKC affects matching only; the original prompt is not rewritten.
    owners, content = split_bindings(unicodedata.normalize("NFKC", prompt).splitlines())
    if owners is None or len(owners) != 2 or set(owners.values()) != {"1", "2"}:
        return None

    current = None
    turns = []
    tagged = 0
    for _, line in content:
        line = line.strip()
        timed = RANGE.match(line)
        if timed:
            current = tuple(map(clock_seconds, timed.group("start", "end")))
            line = line[timed.end():]
        elif (heading := SHOT.match(line)):
            current = None
            line = line[heading.end():].lstrip(" :")
        utterance = named_utterance(line)
        if utterance is None:
            if has_unparsed_speech(line):
                return None
            continue
        name, speech_span = utterance
        speech = line[speech_span[0]:speech_span[1]]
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
