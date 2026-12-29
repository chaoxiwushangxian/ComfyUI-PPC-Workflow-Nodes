"""Single-speaker audio route for node 7801602.

Deliberate bug-fix: the recorded VRGDG sandbox does not provide isinstance, so
this script raised NameError before the route could run. This function is
ordinary Python and keeps the script's route rules, including isinstance.
It does not read a code string and it does not restore that NameError.
"""

from __future__ import annotations

import json
import re

from .minimum_delivery import SPOKEN_DEFAULT_PACING
from .parser import plain_voice_declaration
from .serialize import pack_error, pack_success


SPEAKER_PREFIX = (
    r"^[ \t]*<Subject (?P<subject>[1-9]\d*)>[ \t]*\(S(?P<alias>[1-9]\d*)\)"
)
SPEAKER_SUFFIX = r"\b[^\r\n<>]*?:[ \t]*(?=<d>)"
SPEAKER_LINE = re.compile(
    SPEAKER_PREFIX + r"[ \t]*(?:speaks?|says?|murmurs? to (?:herself|himself|themselves))" + SPEAKER_SUFFIX,
    re.I | re.M,
)
GROUPED_VOICE_CUE = "Use the vocal timbre of <Audio {voice}> only for this line by <Subject {subject}>."
GROUPED_SPEAKER = re.compile(
    r"<Subject (?P<subject>[1-9]\d*)>[ \t]*\(S(?P<alias>[1-9]\d*)\)"
    r"(?:[ \t]*(?:speaks?|says?|murmurs? to (?:herself|himself|themselves))\b(?:[^\r\n<>]|<Audio [1-9]\d*>)*)?"
    r"[ \t]*[:：]\s*\Z", re.I)


def bind_grouped_lines(prompt, speaker_units, owners):
    """Attach each validated local audio reference to its own written line."""
    dialogue = list(re.finditer(r"<d>.*?</d>", prompt, re.I | re.S))
    if not dialogue:
        return prompt
    if len(dialogue) != len(speaker_units):
        raise ValueError("grouped_reference_voice_mismatch")
    revised = []
    cursor = 0
    for line, unit in zip(dialogue, speaker_units):
        match = GROUPED_SPEAKER.search(prompt, cursor, line.start())
        if not match or match["subject"] != str(unit["subject"]) or match["alias"] != match["subject"]:
            raise ValueError("grouped_reference_voice_mismatch")
        subject = match["subject"]
        cue = GROUPED_VOICE_CUE.format(voice=owners[subject], subject=subject)
        revised.append(prompt[cursor:match.start()])
        if not prompt[:match.start()].endswith(cue + "\n"):
            revised.append(cue + "\n")
        revised.append(prompt[match.start():line.end()])
        cursor = line.end()
    revised.append(prompt[cursor:])
    return "".join(revised)


def verified_role_voice_summary(line, preamble, expected_owners):
    """Check repeated role-name declarations against unique subject definitions."""
    clauses = line.strip().split(". ")
    for clause in clauses:
        assignment = re.fullmatch(r"<Audio (\d+)> is the ([\w-]+)'s (?:main )?voice timbre\.?",
                                  clause, re.I)
        if not assignment:
            return False
        role = re.escape(assignment[2])
        pattern = rf"^<Subject (\d+)> is the (?:[\w-]+ ){{0,4}}{role}:"
        subjects = re.findall(pattern, preamble, re.I | re.M)
        if len(subjects) != 1 or expected_owners.get(subjects[0]) != int(assignment[1]):
            return False
    return True


def grouped_voice_route(payload, segment, uploaded):
    slots = segment["confirmed_group_voice_slots"]
    units = segment.get("speaker_units", [])
    prompt = re.sub(r"<d>.*?</d>", "", payload["prompt"], flags=re.I | re.S)
    if (not isinstance(slots, list) or any(type(slot) is not int for slot in slots)
            or slots != sorted({unit["voice"] for unit in units})
            or not set(slots) <= set(uploaded)
            or set(map(int, re.findall(r"<Audio\s+(\d+)>", prompt, re.I))) != set(range(1, len(slots) + 1))):
        raise ValueError("grouped_reference_voice_mismatch")
    expected_owners = {str(unit["subject"]): slots.index(unit["voice"]) + 1 for unit in units}
    preamble = prompt.partition("detailed_description:")[0]
    found = set()
    for line in preamble.splitlines():
        refs = set(map(int, re.findall(r"<Audio\s+(\d+)>", line, re.I)))
        if not refs:
            continue
        owner = re.match(r"\s*-?\s*<Subject\s+(\d+)>", line, re.I)
        if not owner:
            declared = plain_voice_declaration(line)
            if declared and expected_owners.get(declared[0]) == declared[1]:
                found.add(declared[0])
                continue
            # A separate affirmative sentence may repeat the S-number binding
            # after visual references. Every audio token must be accounted for.
            repeated = re.search(r"(?:^|[.]\s+)<Audio (\d+)> retains the S(\d+) "
                                 r"voice identity throughout\.$", line, re.I)
            if (repeated and expected_owners.get(repeated[2]) == int(repeated[1])
                    and not re.search(r"<Audio\s+\d+>", line[:repeated.start()], re.I)):
                continue
        if not owner and verified_role_voice_summary(line, preamble, expected_owners):
            continue
        if not owner or refs != {expected_owners.get(owner[1])}:
            raise ValueError("grouped_reference_voice_mismatch")
        found.add(owner[1])
    if found != set(expected_owners):
        raise ValueError("grouped_reference_voice_mismatch")
    for index in (1, 2, 3):
        payload[f"route_audio_slot_{index}"] = slots[index - 1] if index <= len(slots) else 0
    if len(slots) > 1:
        payload["prompt"] = bind_grouped_lines(payload["prompt"], units, expected_owners)
    payload["reference_audio_route_v1"] = {"applied": True, "reason": "verified_grouped_voice_slots"}
    return payload


def authored_single_voice(payload, segment, uploaded):
    """Compact an unambiguous single-line native shot, including offscreen speech."""
    if not segment.get("native_audio") or any(segment.get(key) for key in (
            "raw_passthrough", "visual_only", "guide_enabled", "continuation", "internal_split_origin")):
        return None
    units = segment.get("speaker_units", [])
    if len(units) != 1 or units[0].get("participants") or len(uploaded) < 2:
        return None
    unit = units[0]
    voice = unit.get("voice")
    owner = str(unit.get("subject"))
    prompt = payload["prompt"]
    if type(voice) is not int or voice not in uploaded or prompt.count("<d>") != 1 or prompt.count("</d>") != 1:
        return None
    matches = list(SPEAKER_LINE.finditer(prompt))
    if len(matches) != 1 or matches[0]["subject"] != owner or matches[0]["alias"] != owner:
        return None
    tag = f"<Audio {voice}>"
    # Every audio tag must belong to the one explicit voice definition.
    # Any other use (including audio inside dialogue) keeps the existing route.
    refs = re.findall(r"<Audio\s+\d+>", prompt, re.I)
    if refs != [tag]:
        return None
    definitions, sep, _ = prompt.partition("summary:")
    owner_heading = re.compile(rf"^[ 	]*(?:-[ 	]+)?<Subject {re.escape(owner)}>")
    owner_lines = [line for line in definitions.splitlines() if owner_heading.match(line)]
    if not sep:
        return None
    # Some authored definitions end with a separate picture-ownership sentence.
    # Match the complete affirmative voice sentence before that visual clause.
    assignment = (r"(?:\bstable voice identity is referenced by " + re.escape(tag) + r"\.[ \t]*$"
                  r"|\.[ \t]+(?:Her|His|Their) voice identity is referenced by " + re.escape(tag)
                  + r"\.(?:[ \t]*$|[ \t]+<Picture \d+> is (?:her|his|their) identity and "
                    r"(?:wardrobe|costume) reference\.[ \t]*$))")
    if not any(re.search(assignment, line) for line in owner_lines):
        return None
    return dict(prompt=prompt.replace(tag, "<Audio 1>", 1), voice=voice, speaker=owner)


VISUAL_ONLY_CUE = "This authored visual interval has no dialogue. Preserve requested ambience without inventing speech."
VOICE_REFERENCE = re.compile(r"<Audio[ \t]+([1-9]\d*)>", re.I)
PRIMARY_VOICE_DECLARATION = re.compile(
    r"^[ \t]*(?:-[ \t]+)?<Subject (?P<subject>[1-9]\d*)>[^\r\n]*?"
    r"[.;][ \t]+(?:her|his|their) fixed speaking source is \(S(?P=subject)\), "
    r"with voice identity referenced by "
    r"<Audio (?P<audio>[1-9]\d*)>\.[ \t]*$", re.I | re.M,
)
TIMBRE_ONLY_DECLARATION = re.compile(
    r"^[ \t]*(?:-[ \t]+)?(?:<Subject (?P<tagged>[1-9]\d*)>|Subject (?P<plain>[1-9]\d*))"
    r"[ \t]+[^\r\n]+?\.[ \t]+(?:she|he|they) (?:is|are) \(S(?P<alias>[1-9]\d*)\), "
    r"with voice identity referenced by <Audio (?P<audio>[1-9]\d*)>, "
    r"used only as (?:her|his|their) voice[- ]timbre reference and not as source dialogue\.(?=[ \t]|$)",
    re.I | re.M,
)
REFERENCE_PLAYBACK = re.compile(
    r"\b(?:play|reuse|include|loop|keep|preserve|retain)\b[^.!?\r\n]{0,70}"
    r"\b(?:uploaded|reference|supplied)\s+(?:audio|soundtrack|recording)\b"
    r"|(?:沿用|播放|循环|保留)[^。；\r\n]{0,25}(?:上传|参考)(?:音频|声音|原声)",
    re.I,
)


def isolate_visual_voice_slots(payload, context, uploaded):
    """Clear only dedicated voice references on an explicitly silent native interval."""
    segment = context.get("segment", {})
    if (segment.get("visual_only") is not True or segment.get("native_audio") is not True
            or any(segment.get(key) for key in ("text", "speaker_units", "raw_passthrough",
                                                "guide_enabled", "continuation", "internal_split_origin"))):
        return None
    source = context.get("env", {}).get("source")
    prompt = payload.get("prompt")
    if not isinstance(source, str) or not isinstance(prompt, str) or not uploaded:
        return None
    if (VISUAL_ONLY_CUE not in prompt.splitlines() or VOICE_REFERENCE.search(prompt)
            or re.search(r"<\s*/?\s*d\b", prompt, re.I) or REFERENCE_PLAYBACK.search(source)):
        return None

    definitions, separator, _ = source.partition("\nsummary:")
    if not separator or not definitions.startswith("subject_definitions:"):
        return None
    bindings = [(entry["subject"], int(entry["audio"]))
                for entry in PRIMARY_VOICE_DECLARATION.finditer(definitions)]
    for entry in TIMBRE_ONLY_DECLARATION.finditer(definitions):
        subject = entry["tagged"] or entry["plain"]
        if subject != entry["alias"]:
            return None
        bindings.append((subject, int(entry["audio"])))
    declared = sorted(audio for _, audio in bindings)
    all_uses = sorted(int(number) for number in VOICE_REFERENCE.findall(source))
    if (declared != sorted(set(uploaded)) or all_uses != declared
            or len({subject for subject, _ in bindings}) != len(bindings)):
        return None

    # Keep authored soundscape details and remove only compiler-owned speech pacing
    # and the exact inherited foreground-speech suffix in the overall soundscape.
    visual, sound_header, rest = prompt.partition("\noverall_soundscape:\n")
    sound, music_header, music = rest.partition("\nnon_diegetic_music:")
    if not sound_header or not music_header:
        return None
    visual = re.sub(r"(?m)^" + re.escape(SPOKEN_DEFAULT_PACING) + r"(?:\r?\n|\Z)", "", visual)
    sound = sound.replace(", with clear foreground dialogue and ", ", with ", 1)
    return visual + sound_header + sound + music_header + music


def route_single_speaker(input_text, input_json="", isolate_authored_voice=False,
                         isolate_visual_voice_references=False, mixed_source=None):
    result = ""
    try:
        result=json.loads(input_text)
        route_context=json.loads(input_json)
        uploaded_audio_slots=route_context['env']['inventory']['audios']
        if (not isinstance(uploaded_audio_slots,list) or
            any(not isinstance(slot,int) or isinstance(slot,bool) or slot not in (1,2,3) for slot in uploaded_audio_slots)):
            raise ValueError('invalid_audio_inventory')
        segment = route_context.get("segment", {})
        if "_explicit_mixed_v1" in segment or (type(mixed_source) is str and
                "_explicit_mixed_v1" in json.loads(mixed_source)):
            from .mixed_turns import deliver, confirm
            confirm(mixed_source,segment,uploaded_audio_slots)
            return pack_success(deliver(segment,result,uploaded_audio_slots))
        if "confirmed_group_voice_slots" in segment:
            return pack_success(grouped_voice_route(result, segment, uploaded_audio_slots))
        if isolate_visual_voice_references:
            quiet_prompt = isolate_visual_voice_slots(result, route_context, uploaded_audio_slots)
            if quiet_prompt is not None:
                result.update(prompt=quiet_prompt, route_audio_slot_1=0, route_audio_slot_2=0, route_audio_slot_3=0,
                              reference_audio_route_v1={"applied": True, "reason": "visual_interval_without_speech"})
                return pack_success(result)
        for slot in (1,2,3):
            result['route_audio_slot_'+str(slot)]=slot if slot in uploaded_audio_slots else 0
        def route_single_speaker_audio(payload,context):
            segment=context['segment'];env=context['env']
            audios=env.get('inventory',{}).get('audios',[])
            if len(audios)<2 or audios!=list(range(1,len(audios)+1)):return None,'not_dense_multiple_reference_voices'
            if not segment.get('native_audio') or any(segment.get(k) for k in ['raw_passthrough','visual_only','guide_enabled','continuation','internal_split_origin','voice_visual_scope']):return None,'different_or_offscreen_route'
            units=segment.get('speaker_units') or []
            if not units:return None,'no_speaker_units'
            if any(u.get('participants') for u in units):return None,'joint_utterance'
            voices=sorted({int(u['voice']) for u in units})
            speakers=sorted({str(u['subject']) for u in units})
            if len(voices)!=1 or len(speakers)!=1:return None,'multiple_voices_in_segment'
            voice=voices[0];speaker=speakers[0]
            if voice not in audios:return None,'voice_not_uploaded'
            prompt=payload['prompt']
            dialogues=re.findall(r'<d>.*?</d>',prompt,re.S)
            if len(dialogues)!=len(units):return None,'nonexact_utterance_scope'
            for line in dialogues:
                if re.search(r'<Audio\s+\d+>',line):return None,'audio_tag_in_dialogue'
            def blank(m):return ' '*len(m[0])
            masked=re.sub(r'<d>.*?</d>',blank,prompt,flags=re.S)
            cues=re.findall(r'(?m)^Utterance voice/mouth binding: <Subject (\d+)> \(S(\d+)\) alone delivers the following written line using the vocal timbre of <Audio (\d+)>\.',masked)
            if len(cues)!=len(units):return None,'binding_not_applied'
            for cue in cues:
                if cue[0]!=speaker or int(cue[2])!=voice:return None,'binding_disagreement'
            guard="Each referenced audio supplies only its declared character's timbre, never the other character's speech or mouth motion."
            if masked.count(guard)!=1:return None,'binding_guard_missing'
            keys=['subject_definitions','summary','retention_analysis','detailed_description','overall_soundscape','non_diegetic_music']
            marks=list(re.finditer(r'(?m)^('+'|'.join(keys)+r'):[ \t]*\r?\n',masked))
            if [m[1] for m in marks]!=keys:return None,'noncanonical_sections'
            owners={}
            for line in masked[marks[0].end():marks[1].start()].splitlines():
                refs=re.findall(r'<Audio\s+(\d+)>',line)
                if not refs:continue
                owner=re.match(r'^\s*-?\s*<Subject\s+(\d+)>',line)
                if not owner or len(set(refs))!=1:return None,'unowned_audio_definition'
                number=int(refs[0])
                if number in owners and owners[number]!=owner[1]:return None,'conflicting_audio_owner'
                owners[number]=owner[1]
            if owners.get(voice)!=speaker:return None,'speaker_definition_disagreement'
            for number in re.findall(r'<Audio\s+(\d+)>',masked[marks[3].start():]):
                if int(number)!=voice:return None,'other_audio_used_by_current_action'
            for number in re.findall(r'<Audio\s+(\d+)>',masked):
                if int(number)!=voice and int(number) not in owners:return None,'unowned_audio_mention'
            for number in re.findall(r'(?:emotion|情绪|语气|mood|tone)[^<\n]{0,40}<Audio\s+(\d+)>',masked,re.I):
                if int(number)!=voice:return None,'other_audio_used_as_emotion'
            def renumber(m):
                number=int(m[1])
                if number==voice:return '<Audio 1>'
                return 'the separate voice of <Subject '+owners[number]+'> (its reference audio is not attached in this segment)'
            parts=re.split(r'(<d>.*?</d>)',prompt,flags=re.S)
            pieces=[]
            for i,part in enumerate(parts):
                if i%2:pieces.append(part)
                else:pieces.append(re.sub(r'<Audio\s+(\d+)>',renumber,part))
            out=''.join(pieces)
            out=out.replace(guard,guard+' In this segment only <Audio 1> is attached: it is the voice of <Subject '+speaker+'>, who alone speaks every scripted line here; every other visible character keeps its mouth closed except for separately authored non-speech reactions.',1)
            assert re.findall(r'<d>.*?</d>',out,re.S)==dialogues,'AUDIO_ROUTE_DIALOGUE_CHANGED'
            expected=re.findall(r'<(?:Picture|Video|Subject)\s+\d+>',masked)+['<Subject '+speaker+'>']
            for number in re.findall(r'<Audio\s+(\d+)>',masked):
                if int(number)!=voice:expected.append('<Subject '+owners[int(number)]+'>')
            assert sorted(re.findall(r'<(?:Picture|Video|Subject)\s+\d+>',re.sub(r'<d>.*?</d>','',out,flags=re.S)))==sorted(expected),'AUDIO_ROUTE_REFERENCE_CHANGED'
            assert set(re.findall(r'<Audio\s+\d+>',re.sub(r'<d>.*?</d>','',out,flags=re.S)))=={'<Audio 1>'},'AUDIO_ROUTE_LOCAL_NUMBERING'
            return dict(prompt=out,voice=voice,speaker=speaker),'single_speaker_segment'
        try:
            routed,reason=route_single_speaker_audio(result,route_context)
        except Exception:
            routed,reason=None,'fail_closed_original_route'
        if routed is None and isolate_authored_voice:
            routed = authored_single_voice(result, segment, uploaded_audio_slots)
            if routed is not None:
                reason = "single_authored_voice_definition"
        if routed is not None:
            result['prompt']=routed['prompt']
            result['route_audio_slot_1']=routed['voice']
            result['route_audio_slot_2']=0
            result['route_audio_slot_3']=0
        result['reference_audio_route_v1']=dict(applied=routed is not None,reason=reason)
        return pack_success(result)
    except Exception as exc:
        return pack_error(exc)


class PPCFixed7801602:
    """Fixed single-speaker audio route. isinstance works; the sandbox NameError does not."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_text": ("STRING", {"forceInput": True}),
                "input_json": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "isolate_authored_voice": ("BOOLEAN", {"default": False}),
                "isolate_visual_voice_references": ("BOOLEAN", {"default": False}),
                "mixed_source": ("STRING", {"forceInput": True})},
        }

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("result_text", "result_json", "has_error")
    FUNCTION = "run"
    CATEGORY = "PPC/Workflow"
    DESCRIPTION = "Route one dense reference voice onto Audio 1 without rewriting <d> lines."

    def run(self, input_text, input_json, isolate_authored_voice=False, isolate_visual_voice_references=False, mixed_source=None):
        return route_single_speaker(input_text, input_json, isolate_authored_voice, isolate_visual_voice_references, mixed_source)
