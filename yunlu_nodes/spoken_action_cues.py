"""Keep quoted dialogue in the voice block when actions use it as a timing cue."""
import re

DIALOGUE = re.compile(r"<d>(?:\[Chinese\])?([^<>]*)</d>", re.I)
ACTION = re.compile(
    r'\b(?:lifts?|raises?|lowers?|turns?|nods?|points?|places?|reaches?)\b'
    r'(?P<object>[^.;:!?\n<>“”"]{0,70}?)\bon\s+(?:“(?P<curly>[^“”\n]+)”|"(?P<plain>[^"\n]+)")',
    re.I,
)
VISIBLE_TEXT = re.compile(
    r'\b(?:labels?|signs?|captions?|subtitles?|screens?|text|prints?|printed|'
    r'reads?|written|lettering|words?|inscriptions?|logos?|packaging|cards?|tags?|slogans?|'
    r'storefronts?|shopfronts?)\b', re.I
)
SENTENCE_END = re.compile(r"[.;!?\n。；！？]")
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")


def normalize_action_cues(prompt):
    lines = list(DIALOGUE.finditer(prompt))
    if len(lines) != 1 or len(re.findall(r"<d>", prompt, re.I)) != 1:
        return prompt
    line = lines[0]
    phrases = [part.strip() for part in re.split(r"[，,、。！!？?；;]+", line[1]) if part.strip()]

    def replace(match):
        words = match["curly"] or match["plain"]
        start = max(match.string.rfind(char, 0, match.start()) for char in ".;!?\n。；！？") + 1
        following_boundary = SENTENCE_END.search(match.string, match.end())
        stop = following_boundary.start() if following_boundary else len(match.string)
        if VISIBLE_TEXT.search(match.string[start:stop]) or phrases.count(words) != 1:
            return match[0]
        index = phrases.index(words)
        if index >= len(ORDINALS):
            return match[0]
        return match.string[match.start():match.end("object")] + "during the " + ORDINALS[index] + " spoken phrase"

    return ACTION.sub(replace, prompt[:line.start()]) + line[0] + ACTION.sub(replace, prompt[line.end():])
