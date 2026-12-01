"""Assemble native exchange prompts with immutable dialogue windows and separate visual translation."""
import re

WINDOW = re.compile(r'At \d+:\d{2}\.\d+–\d+:\d{2}\.\d+, .+? says in sync: <d>\[Chinese\][^<>\n]+</d>')
TAIL = re.compile(r'末字自然收音后保留至少(\d+(?:\.\d+)?)秒同机位安静表演，室内底噪。')
LISTENER = re.compile(r'The listener \(.+?\) keeps lips closed in the same frame\.')
HEADER = 'Continuous fixed medium two-shot. Match the reference actors, clothing, positions, framing and room across the entire conversation. Each actor retains their own natural voice.'
ACTION = '画内动作：'

def visual_requests(source):
    lines = source.splitlines()
    if not lines or not lines[0].startswith('一镜到底，固定机位双人中景。'):
        raise ValueError('Unknown exchange header')
    actors = [tuple(field.split('是',1)) for field in lines[0].split('。') if '是' in field and all(field.split('是',1))]
    requests = {}
    for i, line in enumerate(lines[1:], 1):
        if WINDOW.fullmatch(line):
            if i+1 >= len(lines) or not LISTENER.fullmatch(lines[i+1]):
                raise ValueError('Missing listener')
            continue
        if LISTENER.fullmatch(line) and WINDOW.fullmatch(lines[i-1]) or TAIL.fullmatch(line):
            continue
        # Silent-only beats from the same compiler may lack the action prefix.
        if '<d' in line or '</d' in line or line.startswith(('At ', 'The listener', '末字自然收音后')):
            raise ValueError('Invalid reserved control')
        action = line.removeprefix(ACTION).strip()
        if not action:
            continue
        for name, description in sorted(actors, key=lambda pair: -len(pair[0])):
            action = action.replace(name, description)
        requests[i] = ('Describe only the physical action below in concise English for a silent film. Use left/right and clothing when supplied. '
                       'Use neutral subjects when ambiguous. For gestures describe visible movement. For writing describe its physical surface; '
                       'do not reproduce the wording, numbers or gesture labels. No quotes, dialogue, voiceover, headings or subtitles.\n'+action)
    return requests

SPEECH_CUE = re.compile(
    r"\b(?:sa(?:y(?:s|ing)?|id)|speak(?:s|ing)?|spoke[n]?|talk(?:s|ed|ing)?|"
    r"whisper\w*|utter\w*|narrat\w*|dialogue|voice[ -]?over|vocali[sz]\w*|"
    r"repl(?:y|ies|ied|ying)|ask(?:s|ed|ing)?|shout\w*|yell\w*|murmur\w*|"
    r"tell(?:s|ing)?|told|exclaim\w*|answer(?:s|ed|ing)?|aloud|out loud|"
    r"sing(?:s|ing)?|sang|recit\w*|chant\w*|pronounc\w*|mouths|mouthing|mouthed|"
    r"lip[ -]?sync\w*|say the words|form(?:s|ing|ed)? (?:the |a )?(?:words?|syllables?))\b", re.I)


def assemble(source, visuals):
    requests = visual_requests(source)
    if set(visuals) != set(requests):
        raise ValueError('Missing or additional action translations')
    result = [HEADER] if any(WINDOW.fullmatch(line) for line in source.splitlines()) else ["Continuous fixed medium two-shot matching the reference. Both actors keep their lips closed throughout. Only ambient room tone."]
    for i, line in enumerate(source.splitlines()[1:], 1):
        if i in requests:
            visual = visuals[i].strip()
            if SPEECH_CUE.search(visual):
                raise ValueError('Speech cue in a visual-only translation')
            if not visual or re.search(r'[\u3400-\u9fff“”「」"<>]|(?:^|\n)(?:At \d|The listener)', visual):
                raise ValueError('Visual action contains unexpected text')
            # The native speech windows own mouth movement in this exchange.
            visual = re.sub(r',?\s*(?:his |her |their )?lips parting[^.!?]*', '', visual, flags=re.I)
            result.append('Visible action: '+visual)
        elif tail := TAIL.fullmatch(line):
            result.append(f'After the final syllable ends, hold the same shot for {tail[1]} seconds with closed lips and room tone.')
        elif line.strip() and line.strip() != ACTION:
            result.append(line)
    return '\n'.join(result)
