"""Fixed replacement for the storyboard parser (node 500009).

Dialogue inside ``<d>`` tags is copied through. Alias normalization runs only
outside those tags. Nothing in this module rewrites spoken text.
"""

from __future__ import annotations

import json
import re

from .references import validate_references
from .serialize import pack_error, pack_success

_PARSER_ALIAS = re.compile(r"@(?:参考)?(图片|图|音频|音色|视频)\s*(\d+)")
_ALIAS_FAMILY = {
    "图片": "Picture",
    "图": "Picture",
    "音频": "Audio",
    "音色": "Audio",
    "视频": "Video",
}
_SHOT = re.compile(r"(?m)^[ \t]*\[Shot[ \t]+(\d+)\]")
_BACKGROUND = re.compile(
    r"background|music|sound effect|ambience|背景|音乐|音效|环境",
    re.I,
)

# A single definition may also declare an exclusive reference for a prop or
# location. Bind each occurrence independently: a later identity mention wins.
_PICTURE = re.compile(r"<Picture\s+(\d+)>", re.I)
_EXCLUSIVE_USE = re.compile(
    r"^\s*(?:(?:is\s+)?(?:registered|used|referenced|provided)?\s*(?:only|solely|exclusively)\s+(?:as|for)\b|仅(?:作为|用作|用于)|只(?:作为|用于))",
    re.I,
)
_NON_PERSON = re.compile(r"\b(?:prop|product|ingredients?|basin|bowl|equipment|object|setting|background|location|floor plan|scene|packaging)\b|道具|商品|配料|食材|器械|物品|场景|背景|包装", re.I)
_PERSON = re.compile(r"\b(?:face|hair|wardrobe|clothing|outfit|person|character|identity|hands?|body|appearance)\b|人脸|人物|外观|服饰|体型|双手", re.I)


def plain_voice_declaration(line):
    """A plain subject heading and a matching explicit speaker/voice clause."""
    heading = re.match(r"^Subject ([1-9]\d*) [—–-] ", line, re.I)
    if not heading or re.findall(r"\(S(\d+)\)", line, re.I) != [heading[1]]:
        return None
    binding = re.search(r"(?:^|[.;]\s+)(?:she|he|they) (?:is|are) \(S\d+\), "
                        r"voice identity referenced by <Audio (\d+)>\.(?=\s|$)", line, re.I)
    if not binding or re.findall(r"<Audio\s+(\d+)>", line, re.I) != [binding[1]]:
        return None
    others = line[:binding.start()] + "." + line[binding.end():]
    if re.search(r"\b(?:voice|timbre|audio|speaker)\b|<Subject\s+", others, re.I):
        return None
    return heading[1], int(binding[1])


def identity_picture_ids(line):
    result = []
    for picture in _PICTURE.finditer(line):
        description = re.split(r"[.;。；\n]|<Picture\s+", line[picture.end():], maxsplit=1)[0]
        if _EXCLUSIVE_USE.search(description) and _NON_PERSON.search(description) and not _PERSON.search(description):
            continue
        result.append(int(picture[1]))
    return result


def scope_picture_context(text, allowed):
    """Keep nonvisual and audio clauses; discard only out-of-scope visual context."""
    clauses=re.split(r"(?<=[.;。；!?！？])(?=\s|<)|(?<=\n)",text)
    keep=[]
    for clause in clauses:
        refs={int(m[1]) for m in _PICTURE.finditer(clause)}
        if refs-allowed:
            if re.search(r"<(?:Audio|Video)\s+|<d>",clause,re.I):
                return text
            continue
        keep.append(clause)
    result="".join(keep)
    if text.endswith("\n") and result and not result.endswith("\n"):
        result+="\n"
    return result


def _normalize_alias(match: re.Match) -> str:
    return "<" + _ALIAS_FAMILY[match[1]] + " " + match[2] + ">"


def _blank_dialogue(match: re.Match) -> str:
    return " " * len(match[0])


_JOINT_LABEL = re.compile(
    r"^[ \t]*(?P<subjects><Subject\s+\d+>(?:\s*(?:,|and|&)\s*<Subject\s+\d+>)+)"
    r"[ \t]*\((?P<aliases>S\d+(?:\s*[,、&]\s*S\d+)+)\)[ \t]*"
    r"(?:shout|say|speak|call|sing)(?:\s+(?:together|in unison))\b[^\n<>]*[:：]\s*\Z",
    re.I | re.M,
)
_EXCLUDED_VOICE = re.compile(r"\b(?:not|never)\s+referenced\s+(?:to|by)\s*<Audio\s+(\d+)>", re.I)


def joint_participants(action, voices, subject_defs):
    label = _JOINT_LABEL.search(action)
    if not label:
        return []
    subjects = re.findall(r"<Subject\s+(\d+)>", label["subjects"], re.I)
    aliases = re.findall(r"S(\d+)", label["aliases"], re.I)
    if subjects != aliases or len(set(subjects)) != len(subjects) or not set(subjects) <= subject_defs.keys():
        raise ValueError("ambiguous_voice_ownership")
    return [{"subject": subject, "voice": voices.get(subject)} for subject in subjects]


_NARRATOR_ROLE = r"(?:off[- ]screen[ \t]+)(?:(?:female|male)[ \t]+)?narrator"
_NARRATOR_DECL = re.compile(
    rf"(?:The[ \t]+)?{_NARRATOR_ROLE}[ \t]+\(S([1-9]\d*)\),[ \t]+voice identity "
    r"referenced by <Audio ([1-9]\d*)>(?:, never appears on screen)?\.?", re.I)
_NARRATOR_RECAP = re.compile(
    rf"\b{_NARRATOR_ROLE}(?:'s)? voice identity from <Audio ([1-9]\d*)>(?=[.,;]|$)", re.I)


def build_parser_result(input_text: str, scene_scope_contract=False, bind_offscreen_narrator=False, external_character_asset=False, *, _native_subjects=()):
    parsed = json.loads(input_text)
    source = parsed.get("prompt", "")
    assert source.strip() and len(source) <= 24000, "prompt_invalid"
    inventory = {}
    for name, cap in (("images", 9), ("audios", 3), ("videos", 3)):
        ids = parsed.get(name, [])
        assert len(ids) == len(set(ids)) and set(ids) <= set(range(1, cap + 1)), (
            "invalid_inventory"
        )
        inventory[name] = sorted(ids)
    pieces = re.split(r"(<d>.*?</d>)", source, flags=re.S)
    for index in range(0, len(pieces), 2):
        pieces[index] = _PARSER_ALIAS.sub(_normalize_alias, pieces[index])
    text = "".join(pieces)
    validate_references(text, inventory)
    if "detailed_description:" in text:
        header, body = text.split("detailed_description:", 1)
    else:
        header, body = "", text
    if "overall_soundscape:" in body:
        body, tail = body.split("overall_soundscape:", 1)
    else:
        tail = ""
    subject_defs = {}
    banks = {}
    voices = {}
    excluded_voices = {}
    background = set()
    narrator_slots = set()
    permanently_offscreen = set()
    for line in header.splitlines():
        subject_ids = set(re.findall(r"<Subject\s+(\d+)>", line))
        if bind_offscreen_narrator and not subject_ids:
            narrator = _NARRATOR_DECL.fullmatch(line.strip())
            if narrator:
                subject_ids.add(narrator[1])
                narrator_slots.add(int(narrator[2]))
                if re.search(r", never appears on screen\.?$", line.strip(), re.I):
                    permanently_offscreen.add(narrator[1])
        if scene_scope_contract and not subject_ids:
            declared = plain_voice_declaration(line)
            if declared:
                subject_ids.add(declared[0])
        pictures = identity_picture_ids(line) if scene_scope_contract else [int(m) for m in re.findall(r"<Picture\s+(\d+)>",line)]
        voice_line = _EXCLUDED_VOICE.sub("", line) if subject_ids else line
        audios = [int(x) for x in re.findall(r"<Audio\s+(\d+)>", voice_line)]
        if len(subject_ids) == 1:
            sid = list(subject_ids)[0]
            excluded_voices.setdefault(sid, set()).update(map(int, _EXCLUDED_VOICE.findall(line)))
            subject_defs.setdefault(sid, []).append(line)
            banks[sid] = list(dict.fromkeys(banks.get(sid, []) + pictures))
            if audios:
                assert len(set(audios)) == 1, "ambiguous_voice_ownership"
                assert voices.get(sid, audios[0]) == audios[0], "ambiguous_voice_ownership"
                voices[sid] = audios[0]
        elif (
            not subject_ids
            and audios
            and _BACKGROUND.search(line)
        ):
            # A retention paragraph can mention a visual background and recap the
            # narrator separately. Keep all independent audio references visible.
            remaining = _NARRATOR_RECAP.sub(
                lambda m: "" if int(m[1]) in narrator_slots else m[0], line
            ) if narrator_slots else line
            background.update(int(slot) for slot in re.findall(r"<Audio\s+(\d+)>", remaining))
    if external_character_asset is True or external_character_asset == "true":
        wardrobe_pattern = re.compile(
            r"<Picture\s+(\d+)>\s+(?:as\s+|for\s+)?(?:clothing|wardrobe)\s+only"
            r"|<Picture\s+(\d+)>\s*(?:仅作|仅用于|只参考)(?:服装|穿搭)", re.I
        )
        wardrobe_slots = {int(a or b) for a, b in wardrobe_pattern.findall(
            re.sub(r"<d\b[^>]*>.*?</d\s*>", "", header + "\n" + body, flags=re.I | re.S)
        )}
        if wardrobe_slots:
            banks = {subject: [slot for slot in slots if slot not in wardrobe_slots]
                     for subject, slots in banks.items()}
    voice_candidates = [x for x in inventory["audios"] if x not in background]
    masked = re.sub(r"<d>.*?</d>", _blank_dialogue, body, flags=re.S)
    marks = list(_SHOT.finditer(masked))
    if marks:
        shot_numbers = [int(mark[1]) for mark in marks]
        if shot_numbers != list(range(1, len(marks) + 1)):
            numbers = ",".join(map(str, shot_numbers))
            raise AssertionError(f"shot_order_invalid: shots={numbers}")
        ranges = [
            (m.start(), marks[i + 1].start() if i + 1 < len(marks) else len(body))
            for i, m in enumerate(marks)
        ]
    else:
        ranges = [(0, len(body))]
    global_action = body[: marks[0].start()] if marks else ""
    shots = []
    rows = []
    for index, (start, end) in enumerate(ranges):
        chunk = body[start:end]
        parts = []
        cursor = 0
        ids = []
        for dialogue in re.finditer(r"<d>\[([^\]]+)\](.*?)</d>", chunk, re.S):
            action = chunk[cursor : dialogue.start()]
            words = dialogue[2]
            assert words.strip(), "empty_dialogue"
            people = re.findall(r"(?:<Subject\s+|\bS)(\d+)>?", action)
            sid = people[-1] if people else (
                list(subject_defs)[0] if len(subject_defs) == 1 else None
            )
            if sid is None and not subject_defs:
                sid = "1"
            participants = joint_participants(action, voices, subject_defs)
            if participants:
                # The duration queue measures a simultaneous utterance once.
                measured = [p["subject"] for p in participants if p["voice"] is not None]
                sid = min(measured or [p["subject"] for p in participants], key=int)
            local_audio = re.findall(r"<Audio\s+(\d+)>", action) if not participants else []
            voice = voices.get(sid)
            if local_audio:
                assert len(set(local_audio)) == 1, "ambiguous_voice_ownership"
                voice = int(local_audio[-1])
            if (voice is None and len(voice_candidates) == 1 and len(subject_defs) <= 1
                    and voice_candidates[0] not in excluded_voices.get(sid, ())):
                voice = voice_candidates[0]
            if sid in _native_subjects:
                if voice is not None or participants or local_audio:
                    raise ValueError("conflicting_native_source")
            elif voice_candidates:
                assert sid is not None and voice in voice_candidates, (
                    "ambiguous_voice_ownership"
                )
            row = {
                "source_block": len(rows),
                "shot": index,
                "subject": sid,
                "voice": voice,
                "text": words,
                "language": dialogue[1],
                "action": action,
                "raw_dialogue": dialogue[0],
            }
            if participants:
                row["participants"] = participants
            elif sid in permanently_offscreen:
                row["offscreen_voiceover"] = True
            rows.append(row)
            ids.append(row["source_block"])
            parts.append(row)
            cursor = dialogue.end()
        assert chunk.count("<d>") == len(parts) and chunk.count("</d>") == len(parts), (
            "dialogue_tag_boundaries"
        )
        shots.append(
            {
                "shot": index,
                "body": chunk,
                "parts": parts,
                "tail": chunk[cursor:],
                "source_blocks": ids,
                "text": "".join(row["text"] for row in parts),
                "global_action": global_action,
                "visual_only": not parts,
            }
        )
    mode = "with_voice" if rows and voice_candidates else "without_voice"
    return {
        "schema": "rh-native-source-v1",
        "source": source,
        "header": header,
        "tail": tail,
        "inventory": inventory,
        "subject_defs": subject_defs,
        "identity_banks": banks,
        "rows": rows,
        "shots": shots,
        "mode": mode,
    }


def run_parser(input_text, scene_scope_contract=False, bind_offscreen_narrator=False, external_character_asset=False):
    text = "" if input_text is None else input_text
    try:
        return pack_success(build_parser_result(text, scene_scope_contract, bind_offscreen_narrator, external_character_asset))
    except Exception as exc:
        return pack_error(exc)


class PPCStoryboardParser:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"input_text": ("STRING", {"forceInput": True})},
                "optional": {"scene_scope_contract": ("BOOLEAN", {"default": False}),
                             "bind_offscreen_narrator": ("BOOLEAN", {"default": False}),
                             "external_character_asset": ("BOOLEAN", {"default": False, "forceInput": True}),
                             "mixed_auto_options": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("result_text", "result_json", "has_error")
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"
    DESCRIPTION = "Parse a prepared storyboard JSON object. Does not accept code."

    def run(self, input_text, scene_scope_contract=False, bind_offscreen_narrator=False, external_character_asset=False, mixed_auto_options=None):
        original=run_parser(input_text, scene_scope_contract, bind_offscreen_narrator, external_character_asset)
        if (type(mixed_auto_options) is str and scene_scope_contract is True and
                bind_offscreen_narrator is False and external_character_asset is False and
                original[2] and original[0]=="AssertionError: ambiguous_voice_ownership"):
            try:
                from .mixed_turns import start
                return pack_success(start(input_text,mixed_auto_options))
            except (ValueError,TypeError,KeyError,AssertionError,IndexError):
                pass
        return original
