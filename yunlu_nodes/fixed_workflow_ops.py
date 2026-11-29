"""Fixed operations for the PPC multi-reference workflow."""
import re


class _Fixed:
    CATEGORY = "PPC/Fixed workflow operations"
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {name: (kind, {"forceInput": True}) for name, kind in cls.ports}}


def _seconds(value):
    text = str(value)
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text):
        raise ValueError("Expected a nonnegative decimal time")
    return float(text)


def _shot_numbers(value):
    text = str(value)
    if not re.fullmatch(r"(?:-1|[0-9]+(?:\|[0-9]+)*)?", text):
        raise ValueError("Expected a list of shot numbers")
    return text


class PPCFixedOp500015_db235730(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{{"selected_seconds":{a},"duration_mode":"{b}"}}'.format(b=b, a=a),)


class PPCFixedOp799250_d40a982c(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{{"segment":{a},"env":{b}}}'.format(b=b, a=a),)


class PPCFixedOp982064516_84da058c(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'), ('f', '*'), ('d', '*'), ('e', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a, f, d, e):
        return ('{{"crop_enabled":true,"crop_start_frames":{a},"crop_start_seconds":{b},"delivered_frames":{c},"delivered_seconds":{d},"speech_tail_end_keep_v1":{{"version":"speech_tail_end_keep_v1","applied":true,"reason":"vip0001_unreviewed_tail_guard","start_frames":{a},"end_frames":{e},"length_frames":{c},"planned_frames":{f}}}}}'.format(b=b, c=c, a=a, f=f, d=d, e=e),)


class PPCFixedOp982084118_80c36979(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{a}\n-- PPC ROOM VAD --\n{b}'.format(b=b, a=a),)


class PPCFixedOp799280_998c7860(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'), ('d', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a, d):
        return ('{a}|{b}|{c}|{d}'.format(b=b, c=c, a=a, d=d),)


class PPCFixedOp982084119_547a08f6(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A\\s*\\{\\s*"original"\\s*:\\s*\\{(?=[^}]*"peak_dbfs"\\s*:\\s*-(?:[3-9][0-9])(?:\\.\\d+)?(?=\\s*[,}]))(?=[^}]*"rms_dbfs"\\s*:\\s*-(?:[4-8][0-9])(?:\\.\\d+)?(?=\\s*[,}]))[\\s\\S]*?\\\n\\-\\-\\ PPC\\ ROOM\\ VAD\\ \\-\\-\\\n\\s*\\Z', 16)
        return (pattern.sub('PPC_ROOM_TONE_ELIGIBLE', text, count=1),)


class PPCFixedOp982084126_80c36979(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{a}\n-- PPC ROOM VAD --\n{b}'.format(b=b, a=a),)


class PPCFixedOp982084127_547a08f6(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A\\s*\\{\\s*"original"\\s*:\\s*\\{(?=[^}]*"peak_dbfs"\\s*:\\s*-(?:[3-9][0-9])(?:\\.\\d+)?(?=\\s*[,}]))(?=[^}]*"rms_dbfs"\\s*:\\s*-(?:[4-8][0-9])(?:\\.\\d+)?(?=\\s*[,}]))[\\s\\S]*?\\\n\\-\\-\\ PPC\\ ROOM\\ VAD\\ \\-\\-\\\n\\s*\\Z', 16)
        return (pattern.sub('PPC_ROOM_TONE_ELIGIBLE', text, count=1),)


class PPCFixedOp409611_4eaebffa(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('{a}'.format(a=a),)


class PPCFixedOp97020061_91594c2e(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('ppc_encoder_{a}_{b}'.format(b=b, a=a),)


class PPCFixedOp876100001_64e29da4(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A([a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12})\\Z', 0)
        match = pattern.search(text)
        return (match.group(1) if match else "",)


class PPCFixedOp876100003_22a32c09(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('"paths"\\s*:\\s*\\[\\s*("output/selflift_auto_segment_[A-Za-z0-9_-]+\\.mp4"(?:\\s*,\\s*"output/selflift_auto_segment_[A-Za-z0-9_-]+\\.mp4")*)\\s*\\]', 0)
        match = pattern.search(text)
        return (match.group(1) if match else "",)


class PPCFixedOp97020068_4eaebffa(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('{a}'.format(a=a),)


class PPCFixedOp982087001_20436c20(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?im)\\A(?=[\\s\\S]*<\\s*d(?:\\s|>))(?![\\s\\S]*^\\[Shot [1-9]\\d*\\][ \\t]+At\\b)[\\s\\S]*?^\\[Shot [1-9]\\d*\\][ \\t]*\\r?\\n(?:(?!^\\[Shot [1-9]\\d*\\]|^overall_soundscape:|<\\s*d(?:\\s|>))[\\s\\S])*?^[ \\t]*Silent hold for \\d+(?:\\.\\d+)? seconds?\\s*[.。](?:[ \\t]|$)(?:(?!^\\[Shot [1-9]\\d*\\]|^overall_soundscape:|<\\s*d(?:\\s|>))[\\s\\S])*(?=^\\[Shot [1-9]\\d*\\]|^overall_soundscape:|\\Z)[\\s\\S]*\\Z', 0)
        return (pattern.sub('PPC_AUTHORED_VISUAL_HOLD_ROUTE', text, count=1),)


class PPCFixedOp579999998_eb50d7bd(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('^/data/ComfyUI/personal/[a-f0-9]{32}/(?=output/selflift_auto_segment_[A-Za-z0-9_-]+\\.mp4$)', 0)
        return (pattern.sub('', text, count=1),)


class PPCFixedOp982068002_18515e93(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?:\\A(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"route_audio_slot_1"\\s*:\\s*).)*?(?<!\\\\)"route_audio_slot_1"\\s*:\\s*1(?=\\s*[,}]))(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"route_audio_slot_2"\\s*:\\s*).)*?(?<!\\\\)"route_audio_slot_2"\\s*:\\s*0(?=\\s*[,}]))(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"route_audio_slot_3"\\s*:\\s*).)*?(?<!\\\\)"route_audio_slot_3"\\s*:\\s*0(?=\\s*[,}]))(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"prompt"\\s*:\\s*).)*?(?<!\\\\)"prompt"\\s*:\\s*"(?:(?!<Audio\\s+\\d+>|</?d>)(?:\\\\[\\s\\S]|[^"\\\\]))*")(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n).)*?\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"visual_only"\\s*:\\s*).)*?(?<!\\\\)"visual_only"\\s*:\\s*true\\b)(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"source_blocks"\\s*:\\s*).)*?(?<!\\\\)"source_blocks"\\s*:\\s*\\[\\s*\\])(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"speaker_units"\\s*:\\s*).)*?(?<!\\\\)"speaker_units"\\s*:\\s*\\[\\s*\\])(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"text"\\s*:\\s*).)*?(?<!\\\\)"text"\\s*:\\s*"\\s*")(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n).)*?\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"mode"\\s*:\\s*).)*?(?<!\\\\)"mode"\\s*:\\s*"with_voice")(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"audios"\\s*:\\s*).)*?(?<!\\\\)"audios"\\s*:\\s*\\[\\s*1\\s*\\])(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"header"\\s*:\\s*).)*?(?<!\\\\)"header"\\s*:\\s*"(?:(?!<Audio\\s+\\d+>)(?:\\\\[\\s\\S]|[^"\\\\]))*(?:only on-screen speaker,\\s+and\\s+)?(?:her\\s+|his\\s+|their\\s+)?voice identity is (?:referenced by|from)\\s+<Audio\\s+1>(?:(?!<Audio\\s+\\d+>)(?:\\\\[\\s\\S]|[^"\\\\]))*")(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"tail"\\s*:\\s*).)*?(?<!\\\\)"tail"\\s*:\\s*"(?:(?!<Audio\\s+\\d+>)(?:\\\\[\\s\\S]|[^"\\\\]))*")(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n).)*?(?<!\\\\)"shots"\\s*:\\s*\\[(?:(?!<Audio\\s+\\d+>|(?<!\\\\)"mode"\\s*:\\s*").)*(?<!\\\\)"mode"\\s*:\\s*"with_voice")(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n).)*?\\Z|\\A(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"route_audio_slot_1"\\s*:\\s*).)*?(?<!\\\\)"route_audio_slot_1"\\s*:\\s*1(?=\\s*[,}]))(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"route_audio_slot_2"\\s*:\\s*).)*?(?<!\\\\)"route_audio_slot_2"\\s*:\\s*0(?=\\s*[,}]))(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"route_audio_slot_3"\\s*:\\s*).)*?(?<!\\\\)"route_audio_slot_3"\\s*:\\s*0(?=\\s*[,}]))(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"prompt"\\s*:\\s*).)*?(?<!\\\\)"prompt"\\s*:\\s*"(?:(?!<Audio\\s+\\d+>|</?d(?:\\s|>))(?:\\\\[\\s\\S]|[^"\\\\]))*Transfer[ \\t]+only[ \\t]+the[ \\t]+(?:voice[ \\t-]timbre|voice[ \\t-]identity|voiceprint)[ \\t]+from[ \\t]+<Audio\\s+1>[ \\t]+for[ \\t]+(?:the|their|his|her)[ \\t]+[^<".\\\\]{0,65}\\b(?:spoken lines?|dialogue|speech)\\.(?:(?!<Audio\\s+\\d+>|</?d(?:\\s|>))(?:\\\\[\\s\\S]|[^"\\\\]))*")(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n).)*?\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"visual_only"\\s*:\\s*).)*?(?<!\\\\)"visual_only"\\s*:\\s*true\\b)(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"source_blocks"\\s*:\\s*).)*?(?<!\\\\)"source_blocks"\\s*:\\s*\\[\\s*\\])(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"speaker_units"\\s*:\\s*).)*?(?<!\\\\)"speaker_units"\\s*:\\s*\\[\\s*\\])(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"text"\\s*:\\s*).)*?(?<!\\\\)"text"\\s*:\\s*"\\s*")(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n).)*?\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"mode"\\s*:\\s*).)*?(?<!\\\\)"mode"\\s*:\\s*"with_voice")(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"audios"\\s*:\\s*).)*?(?<!\\\\)"audios"\\s*:\\s*\\[\\s*1\\s*\\])(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"header"\\s*:\\s*).)*?(?<!\\\\)"header"\\s*:\\s*"(?:(?!<Audio\\s+\\d+>)(?:\\\\[\\s\\S]|[^"\\\\]))*<Audio\\s+1>[ \\t]+(?:is|provides)[ \\t]+(?:the |only the )?[^<".\\\\]{0,90}\\b(?:voice[ \\t-]identity|voice[ \\t-]timbre|voiceprint|speaker[ \\t-]identity)[ \\t-]+(?:reference|conditioning|guide)\\b[^<".\\\\]{0,80}\\.(?:(?!<Audio\\s+\\d+>)(?:\\\\[\\s\\S]|[^"\\\\]))*Transfer[ \\t]+only[ \\t]+the[ \\t]+(?:voice[ \\t-]timbre|voice[ \\t-]identity|voiceprint)[ \\t]+from[ \\t]+<Audio\\s+1>[ \\t]+for[ \\t]+(?:the|their|his|her)[ \\t]+[^<".\\\\]{0,65}\\b(?:spoken lines?|dialogue|speech)\\.(?:(?!<Audio\\s+\\d+>)(?:\\\\[\\s\\S]|[^"\\\\]))*")(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n|(?<!\\\\)"tail"\\s*:\\s*).)*?(?<!\\\\)"tail"\\s*:\\s*"(?:(?!<Audio\\s+\\d+>)(?:\\\\[\\s\\S]|[^"\\\\]))*")(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n).)*?(?<!\\\\)"shots"\\s*:\\s*\\[(?:(?!<Audio\\s+\\d+>|(?<!\\\\)"mode"\\s*:\\s*").)*(?<!\\\\)"mode"\\s*:\\s*"with_voice")(?:(?!\\\n\\-\\-\\-\\ PPC\\ NATIVE\\ AUDIO\\ SCOPE\\ \\-\\-\\-\\\n).)*?\\Z)', 18)
        return (pattern.sub('PPC_UNUSED_REFERENCE_VOICE_ONLY', text, count=1),)


class PPCFixedOp982068001_1b45cd95(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a):
        return ('{a}\n--- PPC NATIVE AUDIO SCOPE ---\n{b}\n--- PPC NATIVE AUDIO SCOPE ---\n{c}'.format(b=b, c=c, a=a),)


class PPCFixedOp982068004_e8e0bb10(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(\\A\\s*\\{\\s*"prompt"\\s*:\\s*")((?:\\\\[\\s\\S]|[^"\\\\])*?)(?:Retains all (?:the |[\\w-]+ )?original dialogue lines in order and with exact wording, each delivered once by Subject \\d+\\.|Transfer[ \\t]+only[ \\t]+the[ \\t]+(?:voice[ \\t-]timbre|voice[ \\t-]identity|voiceprint)[ \\t]+from[ \\t]+<Audio\\s+1>[ \\t]+for[ \\t]+(?:the|their|his|her)[ \\t]+[^<".\\\\]{0,65}\\b(?:spoken lines?|dialogue|speech)\\.)[ \\t]*', 16)
        return (pattern.sub('\\g<1>\\g<2>', text, count=1),)


class PPCFixedOp982068006_10027a0c(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(\\A\\s*\\{\\s*"prompt"\\s*:\\s*")((?:\\\\[\\s\\S]|[^"\\\\])*?)the\\ authored\\ action\\ and\\ dialogue\\ continue\\ in\\ the\\ same\\ take', 16)
        return (pattern.sub('\\g<1>\\g<2>the authored action continues in the same take', text, count=1),)


class PPCFixedOp982068005_aa6b2a63(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(\\A\\s*\\{\\s*"prompt"\\s*:\\s*")((?:\\\\[\\s\\S]|[^"\\\\])*?)Perform\\ each\\ described\\ action\\ with\\ its\\ adjacent\\ exact\\ spoken\\ line,\\ preserving\\ authored\\ silent\\ holds\\ and\\ emotional\\ pauses\\.\\ The\\ complete\\ natural\\ dialogue\\ determines\\ timing;\\ numeric\\ speaking\\ deadlines\\ are\\ advisory\\.', 16)
        return (pattern.sub('\\g<1>\\g<2>', text, count=1),)


class PPCFixedOp982068008_35ac41c6(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(\\A\\s*\\{\\s*"prompt"\\s*:\\s*")((?:\\\\[\\s\\S]|[^"\\\\])*?)[ \\t]+Begin the exact assigned dialogue (?:(?!\\\\n)(?:\\\\[\\s\\S]|[^"\\\\]))*?(?=\\\\n|")', 16)
        return (pattern.sub('\\g<1>\\g<2>', text, count=1),)


class PPCFixedOp982068007_39e13eac(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(\\A\\s*\\{\\s*"prompt"\\s*:\\s*")((?:\\\\[\\s\\S]|[^"\\\\])*?)Low,\\ nonverbal\\ location\\ ambience,\\ kept\\ beneath\\ the\\ assigned\\ dialogue\\ with\\ no\\ intelligible\\ or\\ speech\\-like\\ background\\ voices\\.', 16)
        return (pattern.sub('\\g<1>\\g<2>Low, nonverbal location ambience with no intelligible or speech-like background voices.', text, count=1),)


class PPCFixedOp982068009_709f64c6(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?<!\\\\)("route_audio_slot_1"\\s*:\\s*)1(?=\\s*[,}])', 16)
        return (pattern.sub('\\g<1>0', text, count=1),)


class PPCFixedOp99713003_129c49d0(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\n', 0)
        return (pattern.sub('|', text, count=0),)


class PPCFixedOp99713002_8182b7d2(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\{\\s*"shot"\\s*:\\s*(\\d+)\\s*,\\s*"body"\\s*:\\s*"(?=(?:(?!</?d>|\\b(?:cut(?:s|ting)? to|reverse shot|shot/reverse-shot|switch(?:es)? (?:to|angles?)|change(?:s)? (?:camera|angle)|camera (?:pans?|tilts?|moves?|zooms?)|dissolve to)\\b|切到|切换机位|镜头切换|正反打)(?:\\\\.|[^"\\\\]))*?\\bfixed camera\\b)(?:(?!</?d>|\\b(?:cut(?:s|ting)? to|reverse shot|shot/reverse-shot|switch(?:es)? (?:to|angles?)|change(?:s)? (?:camera|angle)|camera (?:pans?|tilts?|moves?|zooms?)|dissolve to)\\b|切到|切换机位|镜头切换|正反打)(?:\\\\.|[^"\\\\]))*?<Subject (?P<person>[12])>[ \\t]*\\(S(?P=person)\\)[ \\t]*(?:speaks?|says?)\\b(?:(?!</?d>|\\b(?:cut(?:s|ting)? to|reverse shot|shot/reverse-shot|switch(?:es)? (?:to|angles?)|change(?:s)? (?:camera|angle)|camera (?:pans?|tilts?|moves?|zooms?)|dissolve to)\\b|切到|切换机位|镜头切换|正反打)(?:\\\\.|[^"\\\\]))*?<d>\\[(?:[A-Za-z -]+)\\](?:(?!</?d>)(?:\\\\.|[^"\\\\]))+</d>(?:(?!</?d>|\\b(?:cut(?:s|ting)? to|reverse shot|shot/reverse-shot|switch(?:es)? (?:to|angles?)|change(?:s)? (?:camera|angle)|camera (?:pans?|tilts?|moves?|zooms?)|dissolve to)\\b|切到|切换机位|镜头切换|正反打)(?:\\\\.|[^"\\\\]))*?<Subject (?!(?P=person))(?P<other>[12])>[ \\t]*\\(S(?P=other)\\)[ \\t]*(?:speaks?|says?)\\b(?:(?!</?d>|\\b(?:cut(?:s|ting)? to|reverse shot|shot/reverse-shot|switch(?:es)? (?:to|angles?)|change(?:s)? (?:camera|angle)|camera (?:pans?|tilts?|moves?|zooms?)|dissolve to)\\b|切到|切换机位|镜头切换|正反打)(?:\\\\.|[^"\\\\]))*?<d>\\[(?:[A-Za-z -]+)\\](?:(?!</?d>)(?:\\\\.|[^"\\\\]))+</d>(?:(?!</?d>|\\b(?:cut(?:s|ting)? to|reverse shot|shot/reverse-shot|switch(?:es)? (?:to|angles?)|change(?:s)? (?:camera|angle)|camera (?:pans?|tilts?|moves?|zooms?)|dissolve to)\\b|切到|切换机位|镜头切换|正反打)(?:\\\\.|[^"\\\\]))*"', 2)
        return ("\n".join(match.group(1) for match in pattern.finditer(text)),)


class PPCFixedOp99713001_376e4a61(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('BOOLEAN',)

    def apply(self, text):
        pattern = re.compile('"inventory"\\s*:\\s*\\{[^{}]*"audios"\\s*:\\s*\\[\\s*1\\s*,\\s*2\\s*\\]', 0)
        return (pattern.search(text) is not None,)


class PPCFixedOp99713008_a0b6bf60(_Fixed):
    ports = (('text', 'STRING'), ('shot_a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, shot_a):
        pattern = re.compile('(?P<row>\\{{\\s*"source_block"\\s*:\\s*\\d+\\s*,\\s*"shot"\\s*:\\s*(?:-1|{a})\\s*,\\s*"subject"\\s*:\\s*)"[12]"(?P<sep>\\s*,\\s*"voice"\\s*:\\s*)[12](?=\\s*,\\s*"text"\\s*:)'.format(a=_shot_numbers(shot_a)), 0)
        return (pattern.sub('\\g<row>"1"\\g<sep>1', text, count=0),)


class PPCFixedOp99713007_a0b6bf60(_Fixed):
    ports = (('text', 'STRING'), ('shot_a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, shot_a):
        pattern = re.compile('(?P<row>\\{{\\s*"source_block"\\s*:\\s*\\d+\\s*,\\s*"shot"\\s*:\\s*(?:-1|{a})\\s*,\\s*"subject"\\s*:\\s*)"[12]"(?P<sep>\\s*,\\s*"voice"\\s*:\\s*)[12](?=\\s*,\\s*"text"\\s*:)'.format(a=_shot_numbers(shot_a)), 0)
        return (pattern.sub('\\g<row>"1"\\g<sep>1', text, count=0),)


class PPCFixedOp99713006_2b273471(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('(?P<row>\\{{\\s*"source_block"\\s*:\\s*\\d+\\s*,\\s*"shot"\\s*:\\s*(?:-1|{a})\\s*,\\s*"subject"\\s*:\\s*)"[12]"(?P<sep>\\s*,\\s*"voice"\\s*:\\s*)[12](?=\\s*,\\s*"text"\\s*:)'.format(a=_shot_numbers(a)),)


class PPCFixedOp99713009_26caf022(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('BOOLEAN',)

    def apply(self, text):
        pattern = re.compile('"speaker_units"\\s*:\\s*\\[\\s*\\{[^{}]*"voice"\\s*:\\s*(?P<v>[12])\\s*\\}\\s*,\\s*\\{[^{}]*"voice"\\s*:\\s*(?!(?P=v))[12]\\s*\\}\\s*\\]', 0)
        return (pattern.search(text) is not None,)


class PPCFixedOp99713010_644479cb(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?m)^detailed_description:\\r?\\n', 0)
        return (pattern.sub('detailed_description:\nOne uninterrupted fixed-camera take in the authored framing. During the speaker handoff the same camera holds the same position, angle, and crop. Keep both characters and props continuous through both lines. No reverse angle, inserted reaction shot, or camera reset.\n', text, count=1),)


class PPCFixedOp982081001_a302fca4(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{a}\n--- PPC FOLEY SCOPE ---\n{b}'.format(b=b, a=a),)


class PPCFixedOp982081002_8ec61317(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ FOLEY\\ SCOPE\\ \\-\\-\\-\\\n).)*?\\b(?:low|quiet|soft),?\\s+(?:nonverbal|non-verbal)\\s+(?:location |room |mall )?(?:ambience|ambient sound|room tone)\\b)(?!(?:(?!\\\n\\-\\-\\-\\ PPC\\ FOLEY\\ SCOPE\\ \\-\\-\\-\\\n).)*(?:\\b(?:sound effect|foley|specified audio|exact sound|background music|chosen track|prescribed sound)\\b|<(?:Audio|Video)\\s+[1-9]\\d*>|</?d(?:\\s[^<>]*)?>))(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ FOLEY\\ SCOPE\\ \\-\\-\\-\\\n).)*?\\nnon_diegetic_music:\\s*(?:N/A\\.?|None|No background music\\.|Use only the specified environmental ambience and synchronized physical sounds\\. Keep the soundscape free of music, rhythm and melody\\.)\\s*\\\n\\-\\-\\-\\ PPC\\ FOLEY\\ SCOPE\\ \\-\\-\\-\\\n)(?:(?!\\\n\\-\\-\\-\\ PPC\\ FOLEY\\ SCOPE\\ \\-\\-\\-\\\n).)*\\\n\\-\\-\\-\\ PPC\\ FOLEY\\ SCOPE\\ \\-\\-\\-\\\n(?!.*(?<!\\\\)"(?:continuation|guide_enabled|raw_passthrough|first_frame_enabled)"\\s*:\\s*true\\b).*\\Z', 18)
        return (pattern.sub('PPC_AUTHORED_NONVERBAL_AMBIENCE', text, count=1),)


class PPCFixedOp500119_a405c774(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a):
        return ('{{"crop_none":"{a}","segment":{b},"env":{c}}}'.format(b=b, c=c, a=a),)


class PPCFixedOp400500_b2b9c321(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'), ('d', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a, d):
        return ('{{"primary":{a},"quality":{b},"row":{c},"fallback":{d}}}'.format(b=b, c=c, a=a, d=d),)


class PPCFixedOp982086007_f8c5f746(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('segments.{a}'.format(a=a),)


class PPCFixedOp982084006_81488b23(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'), ('d', '*'), ('e', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a, d, e):
        return ('{a}end={b};samples={c};foley={d};scene={e}\n'.format(b=b, c=c, a=a, d=d, e=e),)


class PPCFixedOp982084007_2d59a2d1(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?![\\s\\S]*;foley=true;[\\s\\S]*;foley=true;)[\\s\\S]*?end=(\\d+(?:\\.\\d+)?);samples=\\d+;foley=false;scene=true\\r?\\nend=(\\d+(?:\\.\\d+)?);samples=\\d+;foley=true;scene=true\\r?\\nend=(\\d+(?:\\.\\d+)?);samples=\\d+;foley=false;scene=true\\r?\\n[\\s\\S]*\\Z', 18)
        return (pattern.sub('{"start":\\g<1>,"stop":\\g<2>,"neighbor_end":\\g<3>}', text, count=1),)


class PPCFixedOp982084004_dfbc964a(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?=[\\s\\S]*(?:environment|scene) reference in the first shot,\\s*consistent through the following shots)(?=[\\s\\S]*Use the same commercial mall concourse in this photograph throughout this shot\\.)(?![\\s\\S]*\\b(?:cut|switch|move|transition)\\s+(?:in)?to\\s+(?:a\\s+)?(?:different|new|another)\\s+(?:scene|room|location)\\b)[\\s\\S]*\\Z', 18)
        return (pattern.sub('PPC_SHARED_AUTHORED_SCENE', text, count=1),)


class PPCFixedOp982074002_c650e4bc(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?!(?:(?!\\\n\\-\\-\\-\\ PPC\\ SCENE\\ INPUT\\ \\-\\-\\-\\\n).)*(?<!\\\\)"(?:raw_passthrough|continuation|guide_enabled|first_frame_enabled)"\\s*:\\s*true\\b)(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ SCENE\\ INPUT\\ \\-\\-\\-\\\n).)*?(?<!\\\\)"header"\\s*:\\s*"(?:(?!<Picture\\s+[1-9]>\\s*[—–-]\\s*(?:the\\s+)?(?:environment|scene|setting|background) reference in the first shot,\\s*consistent through the following shots\\.?)(?:\\\\[\\s\\S]|[^"\\\\]))*?<Picture\\s+(?P<original>[1-9])>\\s*[—–-]\\s*(?:the\\s+)?(?:environment|scene|setting|background) reference in the first shot,\\s*consistent through the following shots\\.?(?:(?!<Picture\\s+[1-9]>\\s*[—–-]\\s*(?:the\\s+)?(?:environment|scene|setting|background) reference in the first shot,\\s*consistent through the following shots\\.?)(?:\\\\[\\s\\S]|[^"\\\\]))*")(?=(?:(?!\\\n\\-\\-\\-\\ PPC\\ SCENE\\ INPUT\\ \\-\\-\\-\\\n).)*?(?<!\\\\)"bindings"\\s*:\\s*\\[(?:(?!\\\n\\-\\-\\-\\ PPC\\ SCENE\\ INPUT\\ \\-\\-\\-\\\n).)*?\\{\\s*"original_slot"\\s*:\\s*(?P=original)\\s*,\\s*"local_picture"\\s*:\\s*(?P<local>[1-9])(?=\\s*[,}]))(?:(?!\\\n\\-\\-\\-\\ PPC\\ SCENE\\ INPUT\\ \\-\\-\\-\\\n).)*\\\n\\-\\-\\-\\ PPC\\ SCENE\\ INPUT\\ \\-\\-\\-\\\n(?![\\s\\S]*?(?:\\b(?:cut|switch|move|enter|transition)(?:s|ed|ing)?\\s+(?:in)?to\\s+(?:a\\s+|the\\s+)?(?:different|another|new)\\s+(?:scene|location|room|setting|environment)\\b|切换到(?:新|另一个)(?:场景|房间|地点)|转场到))(?![\\s\\S]*?(?:(?:\\A|(?<=\\n))\\s*<Picture\\s+[1-9]>.{0,140}?\\b(?:environment|background|scene|setting)\\s+reference\\b))(?P<heading>subject_definitions:[ \\t]*\\r?\\n)(?P<body>[\\s\\S]*)\\Z', 18)
        return (pattern.sub('\\g<heading><Picture \\g<local>> — scene reference for the same location established in the first shot. Preserve that location throughout this shot. Other references control only their declared roles.\\n\\g<body>', text, count=1),)


class PPCFixedOp982074001_e8334e9a(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{a}\n--- PPC SCENE INPUT ---\n{b}'.format(b=b, a=a),)


class PPCFixedOp982086059_7c215b6c(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('\\g<1>{a}'.format(a=a),)


class PPCFixedOp982086058_44c9eb7f(_Fixed):
    ports = (('text', 'STRING'), ('replacement_a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, replacement_a):
        pattern = re.compile('(?<!\\\\)("output_frames"\\s*:\\s*)\\d+', 16)
        return (pattern.sub('\\g<1>{a}'.format(a=replacement_a), text, count=1),)


class PPCFixedOp982086055_d06ed2b3(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(.*?(?<!\\\\)"segments"\\s*:\\s*)\\[.*?\\](\\s*(?:,\\s*"duration_estimate"\\s*:.*|\\})\\s*)\\Z', 16)
        return (pattern.sub('\\g<2>', text, count=1),)


class PPCFixedOp982086054_20e54777(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(.*?(?<!\\\\)"segments"\\s*:\\s*)\\[.*?\\](\\s*(?:,\\s*"duration_estimate"\\s*:.*|\\})\\s*)\\Z', 16)
        return (pattern.sub('\\g<1>', text, count=1),)


class PPCFixedOp982086057_7c215b6c(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('\\g<1>{a}'.format(a=a),)


class PPCFixedOp982086056_a2f2170a(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a):
        return ('{a}[{b}]{c}'.format(b=b, c=c, a=a),)


class PPCFixedOp982086050_cfb28beb(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('^,', 16)
        return (pattern.sub('', text, count=1),)


class PPCFixedOp982086060_06229968(_Fixed):
    ports = (('text', 'STRING'), ('replacement_a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, replacement_a):
        pattern = re.compile('(?<!\\\\)("actual_seconds"\\s*:\\s*)\\d+(?:\\.\\d+)?', 16)
        return (pattern.sub('\\g<1>{a}'.format(a=replacement_a), text, count=1),)


class PPCFixedOp982067510_9c961331(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(\\\\n\\[Auto\\ visual\\ duration\\]\\ Silent\\ hold\\ for\\ 3\\ seconds\\.)(?="[ \\t\\r\\n]*,[ \\t\\r\\n]*"parts"\\s*:\\s*\\[\\s*\\]\\s*,\\s*"tail"\\s*:\\s*"(?:\\\\.|[^"\\\\])*"\\s*,\\s*"source_blocks"\\s*:\\s*\\[\\s*\\]\\s*,\\s*"text"\\s*:\\s*""\\s*,\\s*"global_action"\\s*:\\s*"(?:\\\\.|[^"\\\\])*"\\s*,\\s*"visual_only"\\s*:\\s*true\\s*,\\s*"authored_start"\\s*:\\s*null\\s*,\\s*"authored_end"\\s*:\\s*null\\s*,\\s*"hold_seconds"\\s*:\\s*3(?:\\.0)?\\s*\\})', 2)
        return (pattern.sub('', text, count=0),)


class PPCFixedOp982067502_f520d405(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('"mode"\\s*:\\s*"([^"]+)"\\s*\\}\\s*$', 0)
        match = pattern.search(text)
        return (match.group(1) if match else "",)


class PPCFixedOp982067503_b667c196(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?P<body>\\{\\s*"shot"\\s*:\\s*\\d+\\s*,\\s*"body"\\s*:\\s*"(?:(?!\\d+(?:\\.\\d+)?\\s*-?\\s*(?:seconds?\\b|s\\b|秒))(?:\\\\.|[^"\\\\]))*)(?="[ \\t\\r\\n]*,[ \\t\\r\\n]*"parts"\\s*:\\s*\\[\\s*\\]\\s*,\\s*"tail"\\s*:\\s*"(?:\\\\.|[^"\\\\])*"\\s*,\\s*"source_blocks"\\s*:\\s*\\[\\s*\\]\\s*,\\s*"text"\\s*:\\s*""\\s*,\\s*"global_action"\\s*:\\s*"(?:\\\\.|[^"\\\\])*"\\s*,\\s*"visual_only"\\s*:\\s*true\\s*,\\s*"authored_start"\\s*:\\s*null\\s*,\\s*"authored_end"\\s*:\\s*null\\s*\\})', 2)
        return (pattern.sub('\\g<body>\\\\n[Auto visual duration] Silent hold for 3 seconds.', text, count=0),)


class PPCFixedOp982086018_efd6e652(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('shots.{a}'.format(a=a),)


class PPCFixedOp982086014_ea32584d(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('shots.{a}.shot'.format(a=a),)


class PPCFixedOp982086016_4eaebffa(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('{a}'.format(a=a),)


class PPCFixedOp982086029_b08fd741(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?=.*"visual_only"\\s*:\\s*true)(?=.*"parts"\\s*:\\s*\\[\\s*\\])(?=.*"authored_start"\\s*:\\s*null)(?=.*"authored_end"\\s*:\\s*null).*\\Z', 16)
        return (pattern.sub('ELIGIBLE_SHOT', text, count=1),)


class PPCFixedOp982086021_f1303719(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?im)\\A(?![\\s\\S]*^[ \\t]*Silent hold for \\d+(?:\\.\\d+)? seconds?\\s*[.。](?:[ \\t]|$)[\\s\\S]*^[ \\t]*Silent hold for \\d+(?:\\.\\d+)? seconds?\\s*[.。](?:[ \\t]|$))[\\s\\S]*?^[ \\t]*Silent hold for (\\d+(?:\\.\\d+)?) seconds?\\s*[.。](?:[ \\t]|$)[\\s\\S]*\\Z', 16)
        return (pattern.sub('{"seconds":\\1}', text, count=1),)


class PPCFixedOp500107_4eaebffa(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('{a}'.format(a=a),)


class PPCFixedOp798245_4ca558d1(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{{"source":{a},"plan":{b}}}'.format(b=b, a=a),)


class PPCFixedOp982086031_8f2b1b5a(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?=.*(?<!\\\\)"visual_only"\\s*:\\s*true)(?=.*(?<!\\\\)"speaker_units"\\s*:\\s*\\[\\s*\\])(?=.*(?<!\\\\)"text"\\s*:\\s*"")(?!.*(?<!\\\\)"(?:guide_enabled|continuation|first_frame_enabled|raw_passthrough)"\\s*:\\s*true).*\\Z', 16)
        return (pattern.sub('ELIGIBLE_SEGMENT', text, count=1),)


class PPCFixedOp982086047_dabbd412(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{a},{b}'.format(b=b, a=a),)


class PPCFixedOp982086043_3e344d0c(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\}\\s*\\Z', 16)
        return (pattern.sub(',"c1_authored_cut_v1":true}', text, count=1),)


class PPCFixedOp982086046_86dcb163(_Fixed):
    ports = (('text', 'STRING'), ('replacement_a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, replacement_a):
        pattern = re.compile('(?<!\\\\)("output_start"\\s*:\\s*)\\d+', 16)
        return (pattern.sub('\\g<1>{a}'.format(a=replacement_a), text, count=1),)


class PPCFixedOp982086045_7c215b6c(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('\\g<1>{a}'.format(a=a),)


class PPCFixedOp982086042_7e06bdee(_Fixed):
    ports = (('text', 'STRING'), ('replacement_a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, replacement_a):
        pattern = re.compile('(?<!\\\\)("keep_count"\\s*:\\s*)\\d+', 16)
        return (pattern.sub('\\g<1>{a}'.format(a=replacement_a), text, count=1),)


class PPCFixedOp982086041_7c215b6c(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('\\g<1>{a}'.format(a=a),)


class PPCFixedOp414012_6720ece4(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a):
        return ('[{a},{b},{c}]'.format(b=b, c=c, a=a),)


class PPCFixedOp99712901_d49f903e(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A\\ufeff?(?:[ \\t]*\\r?\\n)*[ \\t]*subject_definitions[ \\t]*:[ \\t]*\\r?\\n(?:(?![ \\t]*(?:subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music)[ \\t]*:)(?![^\\r\\n]*</?d\\b)[^\\r\\n]*\\r?\\n)*(?=[ \\t]*(?:summary|retention_analysis|detailed_description)[ \\t]*:)', 2)
        match = pattern.search(text)
        return (match.group(0) if match else "",)


class PPCFixedOp99712902_58e8be80(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('^([ \\t]*)Subject[ \\t]+([1-9][0-9]*)(?=[ \\t]*(?:\\(S[1-9][0-9]*\\)[ \\t]*)?:)', 10)
        return (pattern.sub('\\g<1><Subject \\g<2>>', text, count=0),)


class PPCFixedOp99712903_e1b08124(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A\\ufeff?(?:[ \\t]*\\r?\\n)*[ \\t]*subject_definitions[ \\t]*:[ \\t]*\\r?\\n(?:(?![ \\t]*(?:subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music)[ \\t]*:)(?![^\\r\\n]*</?d\\b)[^\\r\\n]*\\r?\\n)*(?=[ \\t]*(?:summary|retention_analysis|detailed_description)[ \\t]*:)', 2)
        return (pattern.sub('', text, count=1),)


class PPCFixedOp99712904_3c45c05f(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{a}{b}'.format(b=b, a=a),)


class PPCFixedOp982082012_3b300f4b(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'), ('d', '*'), ('e', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a, d, e):
        return ('{{"crop_enabled":true,"crop_start_frames":{a},"crop_start_seconds":{b},"render_frames":{c},"delivered_frames":{d},"delivered_seconds":{e},"explicit_visual_retain_v1":true}}'.format(b=b, c=c, a=a, d=d, e=e),)


class PPCFixedOp982082015_7623f4ca(_Fixed):
    ports = (('text', 'STRING'), ('replacement_a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, replacement_a):
        pattern = re.compile('(?<!\\\\)("model_frames"\\s*:\\s*)\\d+', 0)
        return (pattern.sub('\\g<1>{a}'.format(a=replacement_a), text, count=1),)


class PPCFixedOp982082014_7c215b6c(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('\\g<1>{a}'.format(a=a),)


class PPCFixedOp1403_38a9aed6(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a):
        return ('{a}|{b}|true,true,true|{c}'.format(b=b, c=c, a=a),)


class PPCFixedOp1401_1dbc9b83(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a):
        return ('{a},{b},{c}'.format(b=b, c=c, a=a),)


class PPCFixedOp1400_f7e13f7e(_Fixed):
    ports = (('b', '*'), ('c', '*'), ('a', '*'), ('f', '*'), ('g', '*'), ('d', '*'), ('e', '*'), ('h', '*'), ('i', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, c, a, f, g, d, e, h, i):
        return ('{a},{b},{c},{d},{e},{f},{g},{h},{i}'.format(b=b, c=c, a=a, f=f, g=g, d=d, e=e, h=h, i=i),)


class PPCFixedOp400288_71bb2ed8(_Fixed):
    ports = (('b', '*'), ('a', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, b, a):
        return ('{a}\n{b}'.format(b=b, a=a),)


class PPCFixedOp400274_4eaebffa(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('{a}'.format(a=a),)


class PPCFixedOp982082004_20c65185(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?=.*(?<!\\\\)"visual_only"\\s*:\\s*true\\b)(?=.*(?<!\\\\)"c1_authored_cut_v1"\\s*:\\s*true\\b)(?!.*(?<!\\\\)"(?:guide_enabled|continuation|first_frame_enabled|raw_passthrough)"\\s*:\\s*true\\b).*\\Z', 16)
        return (pattern.sub('PPC_EXPLICIT_VISUAL_RETAIN', text, count=1),)


class PPCFixedOp990710005_1165a10e(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('BOOLEAN',)

    def apply(self, text):
        pattern = re.compile('(?is)<d>[^<]+</d>.*?<d>[^<]+</d>', 0)
        return (pattern.search(text) is not None,)


class PPCFixedOp990710010_b9383a9c(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a):
        result = max(1, round(a*24))
        return float(result), int(result), bool(result)


class PPCFixedOp990710012_68ebdcbc(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('BOOLEAN',)

    def apply(self, text):
        pattern = re.compile('(?ims)\\A.*?^\\[Shot\\s+\\d+\\]\\s*0(?:\\.0+)?\\s*[-–]\\s*(\\d+(?:\\.\\d+)?)\\s*seconds\\b.*\\Z', 0)
        return (pattern.search(text) is not None,)


class PPCFixedOp990710013_eea5cc13(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?ims)\\A.*?^\\[Shot\\s+\\d+\\]\\s*0(?:\\.0+)?\\s*[-–]\\s*(\\d+(?:\\.\\d+)?)\\s*seconds\\b.*\\Z', 0)
        return (pattern.sub('\\1', text, count=0),)


class PPCFixedOp990710014_5a42720e(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?!\\d+(?:\\.\\d+)?\\Z)[\\s\\S]*\\Z', 0)
        return (pattern.sub('0', text, count=0),)


class PPCFixedOp990710015_4bfd3256(_Fixed):
    ports = (('seconds', 'STRING'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, seconds):
        result = _seconds(seconds)
        return float(result), int(result), bool(result)


class PPCFixedOp990710016_3454efa5(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a):
        result = max(1,min(360,round(a*24)))
        return float(result), int(result), bool(result)


class PPCFixedOp990710017_66d41838(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a):
        result = min(360,max(120,round(a+24*min(3.0,max(1.8,a/110)))))
        return float(result), int(result), bool(result)


class PPCFixedOp990710021_2f654a0d(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a):
        result = a + (5 - a % 17) % 17
        return float(result), int(result), bool(result)


class PPCFixedOp990710022_766fd54f(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?is)\\A.*<d>(?:\\[[^]]+\\])?([^<]+)</d>.*\\Z', 0)
        return (pattern.sub('\\1', text, count=0),)


class PPCFixedOp990710023_47257846(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('[^\\w]', 0)
        return (pattern.sub('', text, count=0),)


class PPCFixedOp990710024_239f02b9(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\w', 0)
        return (pattern.sub('+1', text, count=0),)


class PPCFixedOp990710025_1c13640f(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, a):
        return ('0{a}'.format(a=a),)


class PPCFixedOp990710026_4bbdb003(_Fixed):
    ports = (('line', 'STRING'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, line):
        result = len(re.findall(r'\w', line))
        return float(result), int(result), bool(result)


class PPCFixedOp990710027_f7a9221f(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('BOOLEAN',)

    def apply(self, text):
        pattern = re.compile('(?s)\\A.*"audio_seconds"\\s*:\\s*([0-9]+(?:\\.[0-9]+)?).*\\Z', 0)
        return (pattern.search(text) is not None,)


class PPCFixedOp990710028_c050a069(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?s)\\A.*"audio_seconds"\\s*:\\s*([0-9]+(?:\\.[0-9]+)?).*\\Z', 0)
        return (pattern.sub('\\1', text, count=0),)


class PPCFixedOp990710029_c2f004cf(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a):
        result = max(0.65, a / 4.1)
        return float(result), int(result), bool(result)


class PPCFixedOp990710030_29f2d84f(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?![0-9]+(?:\\.[0-9]+)?\\Z)[\\s\\S]*\\Z', 0)
        return (pattern.sub('0', text, count=0),)


class PPCFixedOp990710031_4bfd3256(_Fixed):
    ports = (('seconds', 'STRING'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, seconds):
        result = _seconds(seconds)
        return float(result), int(result), bool(result)


class PPCFixedOp990710033_ce44b6f9(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a):
        result = round(max(0.5, a-min(1.45,max(1.15,a*0.145))),2)
        return float(result), int(result), bool(result)


class PPCFixedOp990710034_5a1d4b51(_Fixed):
    ports = (('a', '*'), ('b', '*'))
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a, b):
        result = round(max(0.1, a-max(1.1,b*1.35)),2)
        return float(result), int(result), bool(result)


class PPCFixedOp990710035_a3fa0500(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('BOOLEAN',)

    def apply(self, text):
        pattern = re.compile('(?ims)\\A.*^\\s*From\\s+(\\d+(?:\\.\\d+)?)\\s+to\\s+(\\d+(?:\\.\\d+)?)\\s+seconds\\s+within\\s+this\\s+shot[^\\r\\n]*<d>[^\\r\\n]*?</d>[^\\r\\n]*\\s*$(?!.*<d>).*\\Z', 0)
        return (pattern.search(text) is not None,)


class PPCFixedOp990710036_d3c425e1(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?ims)\\A.*^\\s*From\\s+(\\d+(?:\\.\\d+)?)\\s+to\\s+(\\d+(?:\\.\\d+)?)\\s+seconds\\s+within\\s+this\\s+shot[^\\r\\n]*<d>[^\\r\\n]*?</d>[^\\r\\n]*\\s*$(?!.*<d>).*\\Z', 0)
        return (pattern.sub('\\1', text, count=0),)


class PPCFixedOp990710037_5a42720e(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?!\\d+(?:\\.\\d+)?\\Z)[\\s\\S]*\\Z', 0)
        return (pattern.sub('0', text, count=0),)


class PPCFixedOp990710038_4bfd3256(_Fixed):
    ports = (('seconds', 'STRING'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, seconds):
        result = _seconds(seconds)
        return float(result), int(result), bool(result)


class PPCFixedOp990710039_6d9d9b2a(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?ims)\\A.*^\\s*From\\s+(\\d+(?:\\.\\d+)?)\\s+to\\s+(\\d+(?:\\.\\d+)?)\\s+seconds\\s+within\\s+this\\s+shot[^\\r\\n]*<d>[^\\r\\n]*?</d>[^\\r\\n]*\\s*$(?!.*<d>).*\\Z', 0)
        return (pattern.sub('\\2', text, count=0),)


class PPCFixedOp990710040_5a42720e(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('\\A(?!\\d+(?:\\.\\d+)?\\Z)[\\s\\S]*\\Z', 0)
        return (pattern.sub('0', text, count=0),)


class PPCFixedOp990710041_4bfd3256(_Fixed):
    ports = (('seconds', 'STRING'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, seconds):
        result = _seconds(seconds)
        return float(result), int(result), bool(result)


class PPCFixedOp990710048_25eab819(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?ims)^Opening beat [^\\r\\n]*\\r?\\n.*?(?=^\\[Shot\\s+\\d+\\])', 0)
        return (pattern.sub('', text, count=0),)


class PPCFixedOp990710049_6c52d29d(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('(?m)^(?:Opening beat [^\\r\\n]*|Opening-beat sound:[^\\r\\n]*)\\r?\\n?', 0)
        return (pattern.sub('', text, count=0),)


class PPCFixedOp990710050_829fe970(_Fixed):
    ports = (('text', 'STRING'),)
    RETURN_TYPES = ('STRING',)

    def apply(self, text):
        pattern = re.compile('The complete natural dialogue determines timing(?:; numeric speaking deadlines are advisory)?\\.?', 0)
        return (pattern.sub('', text, count=0),)


class PPCFixedOp990710051_ffaa45e3(_Fixed):
    ports = (('a', '*'), ('b', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, a, b):
        return ('From {a} to {b} seconds within this shot, complete the final spoken line with the mouth clear: \\g<line>'.format(a=a, b=b),)


class PPCFixedOp990710052_0b370895(_Fixed):
    ports = (('text', 'STRING'), ('replacement_a', '*'), ('replacement_b', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, replacement_a, replacement_b):
        pattern = re.compile('(?is)(?P<line><d>[^<]+</d>)(?!.*<d>)', 0)
        return (pattern.sub('From {a} to {b} seconds within this shot, complete the final spoken line with the mouth clear: \\g<line>'.format(a=replacement_a, b=replacement_b), text, count=0),)


class PPCFixedOp990710053_42edb3e5(_Fixed):
    ports = (('a', '*'), ('b', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, a, b):
        return ('From {a} to {b} seconds the final word has already ended. In the same continuous shot, lips rest closed, the speaker breathes quietly and holds the final gaze. Natural ambient room sound continues throughout this visible reaction.\\noverall_soundscape:'.format(a=a, b=b),)


class PPCFixedOp990710054_c918b14f(_Fixed):
    ports = (('text', 'STRING'), ('replacement_a', '*'), ('replacement_b', '*'))
    RETURN_TYPES = ('STRING',)

    def apply(self, text, replacement_a, replacement_b):
        pattern = re.compile('(?im)^overall_soundscape:', 0)
        return (pattern.sub('From {a} to {b} seconds the final word has already ended. In the same continuous shot, lips rest closed, the speaker breathes quietly and holds the final gaze. Natural ambient room sound continues throughout this visible reaction.\\noverall_soundscape:'.format(a=replacement_a, b=replacement_b), text, count=0),)


class PPCFixedOp990710057_16e8c44f(_Fixed):
    ports = (('a', '*'), ('b', '*'))
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a, b):
        result = min(360,a+round(24*min(0.85,max(0.55,b*0.08))))
        return float(result), int(result), bool(result)


class PPCFixedOp990710059_2f654a0d(_Fixed):
    ports = (('a', '*'),)
    RETURN_TYPES = ('FLOAT', 'INT', 'BOOLEAN')

    def apply(self, a):
        result = a + (5 - a % 17) % 17
        return float(result), int(result), bool(result)


NODE_CLASS_MAPPINGS = {
    "PPCFixedOp500015_db235730": PPCFixedOp500015_db235730,
    "PPCFixedOp799250_d40a982c": PPCFixedOp799250_d40a982c,
    "PPCFixedOp982064516_84da058c": PPCFixedOp982064516_84da058c,
    "PPCFixedOp982084118_80c36979": PPCFixedOp982084118_80c36979,
    "PPCFixedOp799280_998c7860": PPCFixedOp799280_998c7860,
    "PPCFixedOp982084119_547a08f6": PPCFixedOp982084119_547a08f6,
    "PPCFixedOp982084126_80c36979": PPCFixedOp982084126_80c36979,
    "PPCFixedOp982084127_547a08f6": PPCFixedOp982084127_547a08f6,
    "PPCFixedOp409611_4eaebffa": PPCFixedOp409611_4eaebffa,
    "PPCFixedOp97020061_91594c2e": PPCFixedOp97020061_91594c2e,
    "PPCFixedOp876100001_64e29da4": PPCFixedOp876100001_64e29da4,
    "PPCFixedOp876100003_22a32c09": PPCFixedOp876100003_22a32c09,
    "PPCFixedOp97020068_4eaebffa": PPCFixedOp97020068_4eaebffa,
    "PPCFixedOp982087001_20436c20": PPCFixedOp982087001_20436c20,
    "PPCFixedOp579999998_eb50d7bd": PPCFixedOp579999998_eb50d7bd,
    "PPCFixedOp982068002_18515e93": PPCFixedOp982068002_18515e93,
    "PPCFixedOp982068001_1b45cd95": PPCFixedOp982068001_1b45cd95,
    "PPCFixedOp982068004_e8e0bb10": PPCFixedOp982068004_e8e0bb10,
    "PPCFixedOp982068006_10027a0c": PPCFixedOp982068006_10027a0c,
    "PPCFixedOp982068005_aa6b2a63": PPCFixedOp982068005_aa6b2a63,
    "PPCFixedOp982068008_35ac41c6": PPCFixedOp982068008_35ac41c6,
    "PPCFixedOp982068007_39e13eac": PPCFixedOp982068007_39e13eac,
    "PPCFixedOp982068009_709f64c6": PPCFixedOp982068009_709f64c6,
    "PPCFixedOp99713003_129c49d0": PPCFixedOp99713003_129c49d0,
    "PPCFixedOp99713002_8182b7d2": PPCFixedOp99713002_8182b7d2,
    "PPCFixedOp99713001_376e4a61": PPCFixedOp99713001_376e4a61,
    "PPCFixedOp99713008_a0b6bf60": PPCFixedOp99713008_a0b6bf60,
    "PPCFixedOp99713007_a0b6bf60": PPCFixedOp99713007_a0b6bf60,
    "PPCFixedOp99713006_2b273471": PPCFixedOp99713006_2b273471,
    "PPCFixedOp99713009_26caf022": PPCFixedOp99713009_26caf022,
    "PPCFixedOp99713010_644479cb": PPCFixedOp99713010_644479cb,
    "PPCFixedOp982081001_a302fca4": PPCFixedOp982081001_a302fca4,
    "PPCFixedOp982081002_8ec61317": PPCFixedOp982081002_8ec61317,
    "PPCFixedOp500119_a405c774": PPCFixedOp500119_a405c774,
    "PPCFixedOp400500_b2b9c321": PPCFixedOp400500_b2b9c321,
    "PPCFixedOp982086007_f8c5f746": PPCFixedOp982086007_f8c5f746,
    "PPCFixedOp982084006_81488b23": PPCFixedOp982084006_81488b23,
    "PPCFixedOp982084007_2d59a2d1": PPCFixedOp982084007_2d59a2d1,
    "PPCFixedOp982084004_dfbc964a": PPCFixedOp982084004_dfbc964a,
    "PPCFixedOp982074002_c650e4bc": PPCFixedOp982074002_c650e4bc,
    "PPCFixedOp982074001_e8334e9a": PPCFixedOp982074001_e8334e9a,
    "PPCFixedOp982086059_7c215b6c": PPCFixedOp982086059_7c215b6c,
    "PPCFixedOp982086058_44c9eb7f": PPCFixedOp982086058_44c9eb7f,
    "PPCFixedOp982086055_d06ed2b3": PPCFixedOp982086055_d06ed2b3,
    "PPCFixedOp982086054_20e54777": PPCFixedOp982086054_20e54777,
    "PPCFixedOp982086057_7c215b6c": PPCFixedOp982086057_7c215b6c,
    "PPCFixedOp982086056_a2f2170a": PPCFixedOp982086056_a2f2170a,
    "PPCFixedOp982086050_cfb28beb": PPCFixedOp982086050_cfb28beb,
    "PPCFixedOp982086060_06229968": PPCFixedOp982086060_06229968,
    "PPCFixedOp982067510_9c961331": PPCFixedOp982067510_9c961331,
    "PPCFixedOp982067502_f520d405": PPCFixedOp982067502_f520d405,
    "PPCFixedOp982067503_b667c196": PPCFixedOp982067503_b667c196,
    "PPCFixedOp982086018_efd6e652": PPCFixedOp982086018_efd6e652,
    "PPCFixedOp982086014_ea32584d": PPCFixedOp982086014_ea32584d,
    "PPCFixedOp982086016_4eaebffa": PPCFixedOp982086016_4eaebffa,
    "PPCFixedOp982086029_b08fd741": PPCFixedOp982086029_b08fd741,
    "PPCFixedOp982086021_f1303719": PPCFixedOp982086021_f1303719,
    "PPCFixedOp500107_4eaebffa": PPCFixedOp500107_4eaebffa,
    "PPCFixedOp798245_4ca558d1": PPCFixedOp798245_4ca558d1,
    "PPCFixedOp982086031_8f2b1b5a": PPCFixedOp982086031_8f2b1b5a,
    "PPCFixedOp982086047_dabbd412": PPCFixedOp982086047_dabbd412,
    "PPCFixedOp982086043_3e344d0c": PPCFixedOp982086043_3e344d0c,
    "PPCFixedOp982086046_86dcb163": PPCFixedOp982086046_86dcb163,
    "PPCFixedOp982086045_7c215b6c": PPCFixedOp982086045_7c215b6c,
    "PPCFixedOp982086042_7e06bdee": PPCFixedOp982086042_7e06bdee,
    "PPCFixedOp982086041_7c215b6c": PPCFixedOp982086041_7c215b6c,
    "PPCFixedOp414012_6720ece4": PPCFixedOp414012_6720ece4,
    "PPCFixedOp99712901_d49f903e": PPCFixedOp99712901_d49f903e,
    "PPCFixedOp99712902_58e8be80": PPCFixedOp99712902_58e8be80,
    "PPCFixedOp99712903_e1b08124": PPCFixedOp99712903_e1b08124,
    "PPCFixedOp99712904_3c45c05f": PPCFixedOp99712904_3c45c05f,
    "PPCFixedOp982082012_3b300f4b": PPCFixedOp982082012_3b300f4b,
    "PPCFixedOp982082015_7623f4ca": PPCFixedOp982082015_7623f4ca,
    "PPCFixedOp982082014_7c215b6c": PPCFixedOp982082014_7c215b6c,
    "PPCFixedOp1403_38a9aed6": PPCFixedOp1403_38a9aed6,
    "PPCFixedOp1401_1dbc9b83": PPCFixedOp1401_1dbc9b83,
    "PPCFixedOp1400_f7e13f7e": PPCFixedOp1400_f7e13f7e,
    "PPCFixedOp400288_71bb2ed8": PPCFixedOp400288_71bb2ed8,
    "PPCFixedOp400274_4eaebffa": PPCFixedOp400274_4eaebffa,
    "PPCFixedOp982082004_20c65185": PPCFixedOp982082004_20c65185,
    "PPCFixedOp990710005_1165a10e": PPCFixedOp990710005_1165a10e,
    "PPCFixedOp990710010_b9383a9c": PPCFixedOp990710010_b9383a9c,
    "PPCFixedOp990710012_68ebdcbc": PPCFixedOp990710012_68ebdcbc,
    "PPCFixedOp990710013_eea5cc13": PPCFixedOp990710013_eea5cc13,
    "PPCFixedOp990710014_5a42720e": PPCFixedOp990710014_5a42720e,
    "PPCFixedOp990710015_4bfd3256": PPCFixedOp990710015_4bfd3256,
    "PPCFixedOp990710016_3454efa5": PPCFixedOp990710016_3454efa5,
    "PPCFixedOp990710017_66d41838": PPCFixedOp990710017_66d41838,
    "PPCFixedOp990710021_2f654a0d": PPCFixedOp990710021_2f654a0d,
    "PPCFixedOp990710022_766fd54f": PPCFixedOp990710022_766fd54f,
    "PPCFixedOp990710023_47257846": PPCFixedOp990710023_47257846,
    "PPCFixedOp990710024_239f02b9": PPCFixedOp990710024_239f02b9,
    "PPCFixedOp990710025_1c13640f": PPCFixedOp990710025_1c13640f,
    "PPCFixedOp990710026_4bbdb003": PPCFixedOp990710026_4bbdb003,
    "PPCFixedOp990710027_f7a9221f": PPCFixedOp990710027_f7a9221f,
    "PPCFixedOp990710028_c050a069": PPCFixedOp990710028_c050a069,
    "PPCFixedOp990710029_c2f004cf": PPCFixedOp990710029_c2f004cf,
    "PPCFixedOp990710030_29f2d84f": PPCFixedOp990710030_29f2d84f,
    "PPCFixedOp990710031_4bfd3256": PPCFixedOp990710031_4bfd3256,
    "PPCFixedOp990710033_ce44b6f9": PPCFixedOp990710033_ce44b6f9,
    "PPCFixedOp990710034_5a1d4b51": PPCFixedOp990710034_5a1d4b51,
    "PPCFixedOp990710035_a3fa0500": PPCFixedOp990710035_a3fa0500,
    "PPCFixedOp990710036_d3c425e1": PPCFixedOp990710036_d3c425e1,
    "PPCFixedOp990710037_5a42720e": PPCFixedOp990710037_5a42720e,
    "PPCFixedOp990710038_4bfd3256": PPCFixedOp990710038_4bfd3256,
    "PPCFixedOp990710039_6d9d9b2a": PPCFixedOp990710039_6d9d9b2a,
    "PPCFixedOp990710040_5a42720e": PPCFixedOp990710040_5a42720e,
    "PPCFixedOp990710041_4bfd3256": PPCFixedOp990710041_4bfd3256,
    "PPCFixedOp990710048_25eab819": PPCFixedOp990710048_25eab819,
    "PPCFixedOp990710049_6c52d29d": PPCFixedOp990710049_6c52d29d,
    "PPCFixedOp990710050_829fe970": PPCFixedOp990710050_829fe970,
    "PPCFixedOp990710051_ffaa45e3": PPCFixedOp990710051_ffaa45e3,
    "PPCFixedOp990710052_0b370895": PPCFixedOp990710052_0b370895,
    "PPCFixedOp990710053_42edb3e5": PPCFixedOp990710053_42edb3e5,
    "PPCFixedOp990710054_c918b14f": PPCFixedOp990710054_c918b14f,
    "PPCFixedOp990710057_16e8c44f": PPCFixedOp990710057_16e8c44f,
    "PPCFixedOp990710059_2f654a0d": PPCFixedOp990710059_2f654a0d,
}
