"""Plan authored, fixed-duration text-only scenes without replaying dialogue across takes."""

from copy import deepcopy
from decimal import Decimal
import re

if __package__ and "." in __package__:
    from ..ppc_workflow_nodes.storyboard_normalize import _SHOT as CHINESE_SHOT
else:
    from ppc_workflow_nodes.storyboard_normalize import _SHOT as CHINESE_SHOT

from .submitted_cut_plan import (
    ACTION_CARRIES_TO_NEXT_SHOT, MAX_AUTHORED_SAMPLE_FRAMES, MIN_AUTHORED_TAKE_FRAMES,
    frames, full_authored_budget_blocks,
)

_NORMALIZED_SHOT = re.compile(
    r"(?im)^\[Shot[ \t]+(\d+)\][ \t]+From[ \t]+(\d+(?:\.\d+)?)[ \t]+to[ \t]+"
    r"(\d+(?:\.\d+)?)[ \t]+seconds,[ \t]*\r?$"
)
_NORMALIZED_SOUND = re.compile(r"(?m)^overall_soundscape:")
_DIALOGUE = re.compile(
    r'^(?:台词旁白|台词|对白|旁白)[（(]([^，,）)]+)[，,]([^）)]+)[）)]\s*[：:]\s*'
    r'(?:"([^"]+)"|“([^”]+)”|「([^」]+)」)\s*$'
)
_DIALOGUE_FIELD = re.compile(r"^(?:台词旁白|台词|对白|旁白)[（(：:]")
_SILENT_FIELD = re.compile(r"^(?:台词旁白|台词|对白|旁白)\s*[：:]\s*(?:无|无台词|无对白|无旁白)[。.]?$")
_ACTION_FIELD = re.compile(r"^(?:人物动作|动作)[：:]")
_SPEAK_CUE = re.compile(
    r"(?:[：:。；，,;])\s*(?:她|他)?(?:这时|此时|随后|接着|再|才|随即)?"
    r"开口(?:说明|解释|回答|询问|回应|说话)?[，,。.]"
)
_OFFSCREEN = re.compile(r"画外|旁白|不入镜")
_ONSCREEN = re.compile(r"画内|同期对白")
_CARRY = re.compile(r"跨镜(?:对白|继续说)|这句话(?:跨镜|未说完)|(?:台词|对白)延续到下一镜|同一连续镜头|一镜到底")
_POSTSCRIPT = re.compile(r"(?m)^【(?:版权处理|排除项|保留项)】")
_VOICE_DIRECTION_SECTION = re.compile(
    r"(?ms)^【(?:音色|语气情绪)】[ \t]*\r?\n.*?(?=^【[^\r\n】]+】|\Z)"
)
_PRODUCTION_CREDIT = re.compile(
    r"(?m)^【版权处理】[ \t]*\r?\n使用本次原创剧情与商品示例设定[。.]?[ \t]*(?:\r?\n|$)"
)
_CONTINUITY = ("与原视频一致性：", "连续性：", "衔接：")
_PREVIOUS_SHOT_ACTION = re.compile(r"(?:发生|完成)在本镜(?:头)?|本镜(?:头)?(?:内)?(?:完成|发生)")
_MUSIC_FIELD = ("音效BGM：", "背景音乐：", "配乐：", "BGM：")
_NO_MUSIC = re.compile(r"无配乐|无背景音乐|不加配乐|不配乐")
_EXPLICIT_REFERENCE = re.compile(r"<(?:Picture|Audio|Video)\s+\d+>", re.I)
_EXACT_30S_DELIVERY_FRAMES = 720
_VERIFIED_TEXT_ONLY_MEGAPIXELS = 0.79


def _clock(frame):
    return f"{Decimal(frame) / 24:.3f}"


def _sampler_frames(delivery_frames):
    # H3 accepts 5 + 17k frames. Keep the exact delivery length after the crop.
    return 5 + 17 * max(0, (delivery_frames - 5 + 16) // 17)


def _order_spoken_action(entries, turns):
    # Keep a single marked line at the writer's explicit point in the action.
    if len(turns) != 1:
        return entries
    cues = [(index, match) for index, entry in enumerate(entries) if _ACTION_FIELD.match(entry)
            for match in _SPEAK_CUE.finditer(entry)]
    if len(cues) != 1:
        return entries
    index, cue = cues[0]
    before, after = entries[index][:cue.end()], entries[index][cue.end():].strip()
    if not after:
        return entries
    line_index = next(i for i, entry in enumerate(entries) if entry.startswith("<Subject ") and "<d>" in entry)
    if index >= line_index:
        return entries
    label = _ACTION_FIELD.match(before)[0]
    return (entries[:index] + [before, entries[line_index], label + after]
            + entries[index + 1:line_index] + entries[line_index + 1:])


def _parse(source):
    marks = list(CHINESE_SHOT.finditer(source))
    normalized = not marks
    if normalized:
        marks = list(_NORMALIZED_SHOT.finditer(source))
    if not marks or [int(mark[1]) for mark in marks] != list(range(1, len(marks) + 1)):
        return None
    header = source[:marks[0].start()].strip()
    if normalized and header.startswith("subject_definitions:"):
        header = header.removeprefix("subject_definitions:").partition("\nsummary:")[0].strip()
    sound = _NORMALIZED_SOUND.search(source, marks[-1].end()) if normalized else None
    end_of_source = sound.start() if sound else len(source)
    postscript = _POSTSCRIPT.search(source, marks[-1].end(), end_of_source)
    last = postscript.start() if postscript else end_of_source
    shots = []
    cast = {}
    cursor = Decimal(0)
    for index, mark in enumerate(marks):
        start, finish = map(Decimal, mark.groups()[1:])
        if start != cursor or finish <= start or frames(finish) <= frames(start):
            return None
        cursor = finish
        end = marks[index + 1].start() if index + 1 < len(marks) else last
        body = source[mark.end():end].strip()
        entries, turns = [], []
        continuity = ""
        explicitly_silent = False
        for raw in body.splitlines():
            line = raw.strip()
            turn = _DIALOGUE.fullmatch(line)
            if turn:
                actor, placement = (value.strip() for value in turn.groups()[:2])
                words = next(value for value in turn.groups()[2:] if value is not None)
                if not actor or not words.strip() or "<" in words or ">" in words:
                    return None
                if not (_OFFSCREEN.search(placement) or _ONSCREEN.search(placement)):
                    return None
                number = cast.setdefault(actor, len(cast) + 1)
                screen = "off-screen" if _OFFSCREEN.search(placement) else "on-screen"
                direction = ("speaks off screen from the established location; keep the speaker's face "
                             "and mouth outside the frame and show only body details requested in this shot"
                             if screen == "off-screen" else "speaks visibly on camera")
                entries.append(f"<Subject {number}> (S{number}) {direction}: <d>[Chinese]{words}</d>")
                turns.append({"speaker": actor, "subject": number, "placement": screen, "text": words})
            elif _SILENT_FIELD.fullmatch(line):
                explicitly_silent = True
                entries.append("No spoken dialogue in this shot. Preserve its natural sound.")
            elif _DIALOGUE_FIELD.match(line):
                return None
            else:
                entries.append(raw)
                if line.startswith(_CONTINUITY):
                    continuity = line.split("：", 1)[1].strip()
        if not body or (explicitly_silent and turns):
            return None
        entries = _order_spoken_action(entries, turns)
        shots.append({"number": index + 1, "start": frames(start), "end": frames(finish),
                      "source": body, "body": "\n".join(entries), "turns": turns,
                      "continuity": continuity, "continues": bool(_CARRY.search(body)),
                      "action_carries": any(ACTION_CARRIES_TO_NEXT_SHOT.search(line) for line in entries if "<d>" not in line),
                      "explicitly_silent": explicitly_silent})
    return shots, cast, header, source[last:end_of_source].strip(), cursor


def _prompt(selected, cast, header, postscript, previous_state):
    start = selected[0]["start"]
    character_labels = "\n".join(f"<Subject {number}> (S{number}): {actor}" for actor, number in cast.items())
    detail = []
    # A completed action explicitly scoped to the previous shot is not an opening state.
    state = "".join(clause for clause in re.split(r"(?<=[；;。])", previous_state)
                    if not _PREVIOUS_SHOT_ACTION.search(clause)).strip().rstrip("；;")
    if state:
        detail.append(f"At the opening, carry forward this authored state: {state} "
                      "These are the results of actions already completed. Start in the new shot's "
                      "framing with that state in place. Do not replay earlier actions or lines.")
    for position, shot in enumerate(selected, 1):
        left = _clock(shot["start"] - start)
        right = _clock(shot["end"] - start)
        body = shot["body"]
        if shot["turns"] and not shot["continues"]:
            body += ("\nPlay each marked line once in this shot. Once its last marked line is spoken, "
                     "leave the remaining action and the transition free of dialogue until the next marked line.")
        detail.append(f"[Shot {position}] From {left} to {right} seconds,\n{body}")
    postscript = _PRODUCTION_CREDIT.sub("", postscript).strip()
    if postscript:
        detail.append(postscript)
    natural_audio = "\n".join(
        f"Shot {shot['number']}: {line.strip()}"
        for shot in selected for line in shot["source"].splitlines()
        if line.strip().startswith(_MUSIC_FIELD)
    )
    sound_rules = "Use the authored ambience and synchronized physical sounds."
    if any(shot["turns"] for shot in selected):
        sound_rules += (" Say the marked lines once, in their assigned shot and speaker order. "
                        "Scene and action notes are not spoken dialogue.")
    else:
        header = _VOICE_DIRECTION_SECTION.sub("", header).strip()
        sound_rules += (" No spoken dialogue or narration occurs in this segment. "
                        "Treat the story context and action descriptions as silent production directions.")
    music = ("No non-diegetic music." if natural_audio and _NO_MUSIC.search(natural_audio)
             else "Use only background music explicitly requested in these shots.")
    duration = _clock(selected[-1]["end"] - start)
    definitions = "\n".join(value for value in (character_labels, header) if value)
    summary = f"Generate a {duration}-second audiovisual sequence."
    if len(selected) > 1:
        cuts = ", ".join(_clock(shot["start"] - start) for shot in selected[1:])
        summary += (f" Edit between the listed camera setups at these exact elapsed times in seconds: {cuts}. "
                    "Time actions and lines within their assigned shots and preserve explicitly authored carryovers. "
                    "Carry ambient sound through each cut unless the script specifies a sound change.")
    return (f"subject_definitions:\n{definitions}\n\nsummary:\n{summary}\n\n"
            "retention_analysis:\nMaintain authored characters, scene details, prop positions, and continuity.\n\n"
            "detailed_description:\n" + "\n\n".join(value for value in detail if value)
            + "\n\noverall_soundscape:\n" + sound_rules + ("\n" + natural_audio if natural_audio else "")
            + "\n\nnon_diegetic_music:\n" + music)


def plan_text_only_authored_takes(plan, envelope, duration_mode, *, diagnostics=None,
                                  sampling_megapixels=0.0):
    """Return a candidate only for a precise, reference-free, authored custom timeline."""
    inventory = envelope.get("inventory") or {}
    if (duration_mode != "自定义时长" or plan.get("schema") != "rh-native-plan-v1"
            or plan.get("mode") != "without_voice" or any(inventory.get(k) for k in ("images", "audios", "videos"))):
        return None
    source = envelope.get("raw", "")
    if not source or "<d>" in source or "integrated_multimodal_description:" in source or _EXPLICIT_REFERENCE.search(source):
        return None
    parsed = _parse(source)
    if parsed is None:
        return None
    shots, cast, header, postscript, source_seconds = parsed
    requested = envelope.get("selected_seconds")
    if (type(requested) not in (int, float) or not Decimal(str(requested)).is_finite()
            or not Decimal("4") <= source_seconds <= Decimal(str(plan.get("max_seconds", 60)))
            or Decimal(str(requested)) != source_seconds):
        return None
    if not plan["segments"] or not (cast or all(shot["explicitly_silent"] for shot in shots)):
        return None
    bounds = [0, *(shot["end"] for shot in shots)]
    blocked = {index for index, shot in enumerate(shots[:-1], 1) if shot["continues"] or shot["action_carries"]}
    # The current text-only Standard sampler delivered 720 frames from a
    # 736-frame take at this canvas budget. Keep longer requests on authored cuts.
    verified_exact_30 = (bounds[-1] == _EXACT_30S_DELIVERY_FRAMES
                         and 0 < sampling_megapixels <= _VERIFIED_TEXT_ONLY_MEGAPIXELS)
    maximum = _EXACT_30S_DELIVERY_FRAMES if verified_exact_30 else MAX_AUTHORED_SAMPLE_FRAMES
    ends = full_authored_budget_blocks(bounds, blocked, maximum=maximum)
    if not ends:
        if diagnostics is not None:
            diagnostics.update(
                reason="no_safe_duration_cut", fps=24, authored_frames=bounds[-1],
                max_sample_frames=MAX_AUTHORED_SAMPLE_FRAMES, cut_frames=bounds[1:-1],
                message="原稿超过已验证的单段采样帧数，现有镜头时码无法在动作或整句对白结束后安全分段。",
            )
        return None
    segments = []
    first = 0
    template = plan["segments"][0]
    for index, end in enumerate(ends):
        selected = shots[first:end]
        start, finish = bounds[first], bounds[end]
        delivery = finish - start
        if not MIN_AUTHORED_TAKE_FRAMES <= delivery <= maximum:
            return None
        sample = _sampler_frames(delivery)
        segment = deepcopy(template)
        segment.update(
            segment_index=index, shot=first, source_blocks=[], text="", speaker_units=[],
            identity_subjects=[], declared_subjects=[], subject_roles=[], source_metadata={},
            prompt=_prompt(selected, cast, header, postscript, shots[first - 1]["continuity"] if first else ""),
            original_slots=[], bindings=[], native_audio=True, visual_only=False, raw_passthrough=True, text_only_authored_take=True,
            continuation=False, guide_enabled=False, crop_source=0, keep_start=0,
            model_frames=sample, keep_count=delivery, delivered_frames=delivery,
            exact_group_delivery_clock=True,
            protect_group_audio_crop=sample > delivery and any(shot["turns"] for shot in selected),
            output_start=start, measured_seconds=delivery / 24, slot_indices=[0] * 9,
            authored_shots=[{"number": shot["number"], "start_frame": shot["start"] - start,
                             "end_frame": shot["end"] - start, "dialogue": shot["turns"]} for shot in selected],
        )
        segment.update({f"slot_{n}": 0 for n in range(1, 10)})
        segments.append(segment)
        first = end
    return {**plan, "count": len(segments), "segments": segments, "output_frames": bounds[-1],
            "actual_seconds": bounds[-1] / 24, "text_only_authored_takes": True}
