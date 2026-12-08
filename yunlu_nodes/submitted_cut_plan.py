"""Compile an eligible submission into sampled blocks with authored local cuts."""
import json
import math
import re
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache

from .submitted_take_plan import CLOCK, PIC, SAME, SHOT, SOUND, stamp

BOUNDARY=re.compile(r"@(PPC_)|(?:first|last|key)\s*frame\s+(?:is|from|must match|uses?)\s*<Picture|(?:show|display|insert)\s+(?:the\s+)?original\s+(?:image|photo|page)|\b(?:is|as)\s+(?:the\s+)?(?:[\w-]+\s+){0,2}insert source\b|\b(?:shown|used)\s+(?:only\s+)?as\s+(?:the\s+)?(?:original|complete)\s+(?:page|image|photo)\b|首帧图|尾帧图|原图插镜|原样展示|明确插图",re.I)
PROTECTED=("first_frame_enabled","last_frame_enabled","guide_enabled","continuation","carry_image",
           "internal_split_origin","boundary_image_inherit","authored_still","authored_insert_enabled")
AUDIO = re.compile(r"<Audio\s+(\d+)>", re.I)
SHOT_RANGE = re.compile(r"\s*From[ \t]+(\d+):([0-5]\d(?:\.\d+)?)[ \t]+to[ \t]+(\d+):([0-5]\d(?:\.\d+)?)[ \t]*[,，][ \t]*", re.I)
SHOT_COVER = re.compile(r"\s*This shot covers[ \t]+(\d+):([0-5]\d(?:\.\d+)?)[ \t]*[-–—][ \t]*(\d+):([0-5]\d(?:\.\d+)?)\.(?=\s|$)", re.I)
SPOKEN_BY = re.compile(
    r"<Subject\s+(\d+)>\s*\(S(\d+)\)\s*(?:(?:speaks?|says?|murmurs? to (?:herself|himself|themselves))"
    r"\b[^\r\n:]*(?:\bpace:[^\r\n:<>]*)?)?\s*[:：]\s*$",
    re.I,
)
VOICE_ROLE = re.compile(r"\b(?:voice|vocal|timbre)\b|声音|音色", re.I)
NEGATED_VOICE = re.compile(r"\b(?:not|never|exclude|unassigned)\b|禁止|不使用", re.I)
DIALOGUE = re.compile(r"(<d>.*?</d>)", re.I | re.S)
SCENE_TRANSITION = r"<(?:scenetrans|\|scenetrans\|)>"
CONTINUED_LINE = re.compile(r"<d>\s*(?:\[[^\]\n<>]+\]\s*)?" + SCENE_TRANSITION, re.I)
CONTINUING_LINE = re.compile(SCENE_TRANSITION + r"\s*</d>\Z", re.I)
ACTION_CARRIES_TO_NEXT_SHOT = re.compile(
    r"动作(?:继续|延续)到下一镜|\b(?:the|this|same) action continues (?:into|in) the next shot\b", re.I
)
AUTHORED_SILENT_HOLD = re.compile(
    r"\A(?:本镜头?|该镜头?)(?:无对白|无台词)[，,；;][ \t]*(?:画面|镜头)?停留"
    r"[ \t]*(\d+(?:\.\d+)?)[ \t]*秒(?:[。.]|(?=[ \t]*\r?$))", re.M,
)
CONFIRMED_SILENT_HOLD_ACTION = "Hold the described action without speech."

def frames(seconds):
    return int((Decimal(str(seconds))*24).to_integral_value(rounding=ROUND_HALF_UP))

def cue_frame(minute,second):
    return frames(Decimal(minute)*60+Decimal(second))

def natural_blocks(bounds, blocked_boundaries=(), *, authored_clock=False, explain_conflicts=False,
                   maximum=480, minimum=240, tail_minimum=None):
    """Find eligible cuts, or the route with the fewest conflicts for a diagnostic."""
    last=len(bounds)-1
    @lru_cache(None)
    def best(i, minimum):
        if i==last: return (0,0,0,())
        candidates=[]
        for j in range(i+1,last+1):
            count=bounds[j]-bounds[i]
            if count>maximum: break
            needs_edit = j in blocked_boundaries
            required = tail_minimum if j == last and tail_minimum is not None else minimum
            if (needs_edit and not explain_conflicts) or (bounds[-1]>maximum and count<required): continue
            tail=best(j, minimum)
            if tail:
                candidates.append((tail[0]+needs_edit,tail[1]+1,tail[2]+(count-maximum*85//100)**2,(j,)+tail[3]))
        return min(candidates) if candidates else None
    result=best(0, minimum)
    if authored_clock and minimum == 240 and (not result or explain_conflicts):
        # Keep the exact authored cut. A 239-frame delivery still samples
        # 243 frames on H3's grid before trimming.
        relaxed=best(0, 239)
        if relaxed and (not result or relaxed[0]<result[0]):
            result=relaxed
    return result[3] if result else ()

MAX_AUTHORED_SAMPLE_FRAMES = 719
MIN_AUTHORED_TAKE_FRAMES = 96
PREFERRED_MIN_AUTHORED_TAKE_FRAMES = 480


def full_authored_budget_blocks(bounds, blocked, *, explain_conflicts=False,
                                maximum=MAX_AUTHORED_SAMPLE_FRAMES):
    """Prefer whole 20–30s takes, then a short tail, then other safe authored cuts."""
    for minimum, tail in (
        (PREFERRED_MIN_AUTHORED_TAKE_FRAMES, None),
        (PREFERRED_MIN_AUTHORED_TAKE_FRAMES, MIN_AUTHORED_TAKE_FRAMES),
        (MIN_AUTHORED_TAKE_FRAMES, None),
    ):
        ends = natural_blocks(bounds, blocked, maximum=maximum,
                              minimum=minimum, tail_minimum=tail, explain_conflicts=explain_conflicts)
        if ends:
            return ends
    return ()


def silent_cut_edit(bounds):
    """Find the nearest one-boundary edit that leaves 10–20 s takes."""
    def reachable(points):
        visited = {points[0]}
        for point in points[1:]:
            if any(240 <= point - earlier <= 480 for earlier in visited):
                visited.add(point)
        return visited

    reachable_from_start = reachable(bounds)
    reachable_to_end = {-point for point in reachable([-point for point in reversed(bounds)])}
    shortest_shot = min(b - a for a, b in zip(bounds, bounds[1:]))
    choices = []
    for index, start in enumerate(bounds[1:-1], 1):
        shot_low = bounds[index - 1] + shortest_shot
        shot_high = bounds[index + 1] - shortest_shot
        for before in bounds[:index]:
            if before not in reachable_from_start or before + 480 < shot_low:
                continue
            for after in bounds[index + 1:]:
                if after - 480 > shot_high:
                    break
                if after not in reachable_to_end:
                    continue
                low = max(shot_low, before + 240, after - 480)
                high = min(shot_high, before + 480, after - 240)
                if low <= high:
                    target = min(max(start, low), high)
                    if target != start:
                        choices.append((abs(target - start), index, target))
    if choices:
        _, index, target = min(choices)
        edited = [*bounds[:index], target, *bounds[index + 1:]]
        cuts = [0, *(edited[i] for i in natural_blocks(edited))]
        return {"before_shot": index + 1, "from_frame": bounds[index], "to_frame": target,
                "take_frames": [b - a for a, b in zip(cuts, cuts[1:])]}


PICTURE_LIST = r"<Picture \d+>(?:(?:, (?:and )?| and )<Picture \d+>)*"
SHOT_PROP_LIST = re.compile(
    rf"(?<![^\s])({PICTURE_LIST}) are (?:product|prop|product or prop) references as assigned in the shots:"
    rf"(?: {PICTURE_LIST} (?:also )?references? [^.;:\n<>]+[;.])+", re.I)
UPLOAD_LIST = re.compile(rf"^Declared uploaded references, with their original user roles: ({PICTURE_LIST})\.$", re.M)


def scoped_prop_lists(header, actions, sound):
    """Narrow explicit per-shot prop lists while retaining global and unnumbered dependencies."""
    used = set()
    for action in actions:
        prose = DIALOGUE.sub("", action).strip()
        # A passing picture mention does not constitute a shot's allocation list.
        if not re.match(r"Use <Picture \d+> for\b", prose, re.I):
            return header
        used.update(PIC.findall(prose))
    inventory_free = UPLOAD_LIST.sub("", header)
    declarations = list(SHOT_PROP_LIST.finditer(inventory_free))
    if len(declarations) != 1 or not declarations[0][0].endswith("."):
        return header
    block = declarations[0]
    external = "\n".join((inventory_free[:block.start()], inventory_free[block.end():], sound))
    if re.search(r"\b(?:all|every|each) (?:uploaded |reference )?(?:images?|pictures?|references?)\b"
                 r"|\b(?:throughout|in every shot|in all shots)\b|全片共用|贯穿全片", header, re.I):
        return header
    unused = set(PIC.findall(block[1])) - used - set(PIC.findall(external))
    if not unused:
        return header
    series = re.compile(PICTURE_LIST, re.I)
    def remaining(match):
        return ", ".join(tag[0] for tag in PIC.finditer(match[0]) if tag[1] not in unused)
    # An empty role clause may describe an implicitly required prop. Preserve it intact.
    if any(not remaining(match) for match in series.finditer(block[0])):
        return header
    narrowed = series.sub(remaining, block[0])
    narrowed = re.sub(r"^(<Picture \d+>) are (.*?) references as assigned", r"\1 is a \2 reference as assigned", narrowed)
    narrowed = re.sub(r"([:;] <Picture \d+> (?:also )?)reference ", r"\1references ", narrowed)
    header = header.replace(block[0], narrowed, 1)
    def scope_inventory(match):
        kept = series.sub(remaining, match[1])
        return match[0].replace(match[1], kept) if kept else ""
    return UPLOAD_LIST.sub(scope_inventory, header)


def scoped_cast_header(header, shots, actions, sound):
    """Drop an unused standalone cast declaration only for explicitly pictured shots."""
    active = set()
    for shot, action in zip(shots, actions):
        pictures = set(map(int, PIC.findall(DIALOGUE.sub("", action))))
        if not pictures or pictures != set(shot["original_slots"]):
            return header
        active.update(pictures)

    # Shared scene, product and compound declarations have their own semantics.
    declaration = re.compile(
        r"^\s*<Subject (\d+)> \(S\1\): The ([\w-]+) from <Picture (\d+)>\. "
        r"The voice timbre is from <Audio \d+>\.\s*$", re.I)
    lines = header.splitlines(keepends=True)
    spoken_context = "\n".join([*actions, sound])
    retained = []
    dropped = set()
    for idx, line in enumerate(lines):
        match = declaration.fullmatch(line)
        if match and int(match[3]) not in active:
            other_text = spoken_context + "\n" + "".join(lines[:idx] + lines[idx + 1:])
            role = re.escape(match[2])
            if not re.search(rf"<Subject\s+{match[1]}>|\bS{match[1]}\b|\b{role}\b", other_text, re.I):
                dropped.add(int(match[3]))
                continue
        retained.append(line)
    if not dropped:
        return header
    inventory = re.compile(r"(Declared uploaded references, with their original user roles: )"
                           r"(<Picture \d+>(?:, <Picture \d+>)*)(\.\s*)")
    for i, line in enumerate(retained):
        listed = inventory.fullmatch(line)
        if listed:
            tags = [tag for tag in PIC.finditer(listed[2]) if int(tag[1]) not in dropped]
            retained[i] = listed[1] + ", ".join(tag[0] for tag in tags) + listed[3] if tags else ""
    return "".join(retained)


def verified_reference_voice_owners(env, segments, sound):
    """Prove that grouping retains the parser's exact utterance and upload ownership."""
    if __package__ and "." in __package__:
        from ..ppc_workflow_nodes.parser import build_parser_result, plain_voice_declaration
    else:
        from ppc_workflow_nodes.parser import build_parser_result, plain_voice_declaration

    audio_slots = env["inventory"]["audios"]
    if (not isinstance(audio_slots, list) or not audio_slots
            or any(type(slot) is not int or not 1 <= slot <= 3 for slot in audio_slots)
            or audio_slots != sorted(set(audio_slots))):
        return {}
    parsed = build_parser_result(env["parser_input"], scene_scope_contract=True)
    if (parsed["mode"] != "with_voice" or len(parsed["shots"]) != len(segments)
            or AUDIO.search(sound)):
        return {}
    owners = {}
    for subject, definitions in parsed["subject_defs"].items():
        for definition in definitions:
            refs = set(map(int, AUDIO.findall(definition)))
            if not refs:
                continue
            if (len(refs) != 1 or not VOICE_ROLE.search(definition)
                    or (NEGATED_VOICE.search(definition) and not plain_voice_declaration(definition))
                    or not refs <= set(audio_slots)):
                return {}
            slot, = refs
            if owners.setdefault(subject, slot) != slot:
                return {}
    if sorted(owners.values()) != audio_slots:
        return {}
    used = set()
    for shot, segment in zip(parsed["shots"], segments):
        if not segment.get("native_audio") or segment.get("audio_context"):
            return {}
        units = segment.get("speaker_units", [])
        if len(units) != len(shot["parts"]):
            return {}
        for row, unit in zip(shot["parts"], units):
            label = SPOKEN_BY.search(row["action"])
            subject, voice = str(row["subject"]), row["voice"]
            if (not label or label[1] != subject or label[2] != subject
                    or owners.get(subject) != voice
                    or set(map(int, AUDIO.findall(row["action"]))) - {voice}
                    or [unit.get(k) for k in ("source_block", "subject", "voice")]
                    != [row["source_block"], subject, voice]):
                return {}
            used.add(voice)
    return {slot: subject for subject, slot in owners.items()} if used == set(audio_slots) else {}


def native_speech_clock_conflicts(plan, bounds):
    """Return verified timing overruns, or None when the clock is unverified."""
    estimate = plan.get("duration_estimate") or {}
    if estimate.get("budget_sufficient") is not True:
        return None
    entries = estimate.get("windows") or estimate.get("shots") or []
    conflicts = []
    for segment, begin, end in zip(plan["segments"], bounds, bounds[1:]):
        blocks = segment.get("source_blocks", [])
        if not blocks:
            continue
        aligned = [entry for entry in entries if entry.get("shot") == segment["shot"]
                   and entry.get("source_blocks") == blocks]
        if len(aligned) != 1:
            return None
        rows = aligned[0].get("rows", [])
        if [row.get("source_block") for row in rows] != blocks:
            return None
        last_end = 0
        for row in rows:
            start = row.get("start")
            length = row.get("speech_seconds")
            if (type(start) not in (int, float) or type(length) not in (int, float)
                    or not math.isfinite(start) or not math.isfinite(length)
                    or start < last_end or length <= 0):
                return None
            last_end = start + length
        available = (end - begin) / 24
        if last_end > available:
            conflicts.append({"shot": segment["shot"] + 1, "available_frames": end - begin,
                              "required_seconds": round(last_end, 6),
                              "overrun_seconds": round(last_end - available, 6)})
    return conflicts


def authored_cut_plan(plan,env,duration_mode,*,group_authored_inserts=False,
                      group_reference_voices=False, protect_native_speech_clock=False,
                      isolate_silent_shot_references=False, use_full_authored_budget=False, diagnostics=None):
    source=json.loads(env["parser_input"])["prompt"]
    source_prose = DIALOGUE.sub("", source)
    if SAME.search(env["source"]): return None
    pictures=env["inventory"]["images"]
    has_reference_voices = bool(env["inventory"]["audios"])
    seg=plan["segments"]
    marks=list(SHOT.finditer(source))
    if duration_mode not in ("自动时长","自定义时长"):
        return None
    if (plan.get("schema")!="rh-native-plan-v1" or not 2<=len(marks)==len(seg)<=120
            or [int(m[1]) for m in marks]!=list(range(1,len(seg)+1))
            or plan.get("count")!=len(seg)
            or plan.get("mode") != ("with_voice" if has_reference_voices else "without_voice")
            or (has_reference_voices and not group_reference_voices)
            or env["inventory"]["videos"] or not pictures
            or SAME.search(source) or (not has_reference_voices and AUDIO.search(source_prose))
            or re.search(r"<Video\s",source_prose,re.I)):
        return None
    if not group_authored_inserts and BOUNDARY.search(source):
        return None
    if any(s.get("shot")!=i
           or s.get("keep_start",0)!=0 or any(s.get(k) for k in PROTECTED) for i,s in enumerate(seg)):
        return None
    # Use the submitted delivery clock, independently of the model's 5+17k sample grid.
    # Use native weights for wholly untimed scripts. Decline partial clocks.
    total=frames(env["selected_seconds"]) if duration_mode=="自定义时长" else plan["output_frames"]
    if not isinstance(total,int) or total<=0:
        return None
    signed=sum(bool(m[2]) for m in marks)
    ranges = [SHOT_RANGE.match(source, mark.end()) for mark in marks]
    if use_full_authored_budget and (duration_mode != "自定义时长" or not (signed or any(ranges))):
        return None
    if signed and any(ranges):
        return None
    if signed:
        ranges = [SHOT_COVER.match(source, mark.end()) for mark in marks]
    if any(ranges):
        if not all(ranges) or (signed and signed != len(marks)):
            return None
        # Reference speech is checked against every authored span and its
        # physical voice owner below. Other spoken routes keep their native clock.
        if not has_reference_voices and any(s.get("source_blocks") or s.get("speaker_units") for s in seg):
            return None
        spans = [(cue_frame(r[1], r[2]), cue_frame(r[3], r[4])) for r in ranges]
        if any(mark[2] and cue_frame(mark[2], mark[3]) != start for mark, (start, _) in zip(marks, spans)):
            return None
        bounds = [left for left, right in spans] + [spans[-1][1]]
        if any(right != bounds[i+1] for i, (_, right) in enumerate(spans)):
            return None
        if duration_mode == "自定义时长" and bounds[-1] != total:
            return None
        # These are content frames. The delivery floor extends the final shot
        # after grouping, so a short authored clock must survive this stage.
        # Automatic measured speech can already have a native budget above
        # 60 seconds. Regroup that approved time without extending its budget.
        limit = 1440
        if duration_mode == "自动时长" and has_reference_voices and plan.get("max_seconds") == 120:
            limit = max(limit, min(total, 2880))
        if not 0 < bounds[-1] <= limit:
            return None
        total = bounds[-1]
    elif signed==len(marks):
        starts = [int(m[2]) * 60 + float(m[3]) for m in marks]
        final = seg[-1]
        if duration_mode == "自动时长" and has_reference_voices and final.get("visual_only"):
            if __package__ and "." in __package__:
                from ..ppc_workflow_nodes.visual_shot_window import infer_visual_end
            else:
                from ppc_workflow_nodes.visual_shot_window import infer_visual_end
            # Use the same original closing beat or summary that the native clock
            # used for this silent hold. Model-grid padding is not its authored end.
            final_body = SOUND.split(source[marks[-1].end():], maxsplit=1)[0]
            end = infer_visual_end({"header": source[:marks[0].start()]}, {"body": final_body}, starts)
            if (end is not None and end <= 120 and (end <= 60 or frames(end) <= total)
                    and math.isclose(end - starts[-1], final["measured_seconds"])):
                total = frames(end)
        bounds=[cue_frame(m[2],m[3]) for m in marks]+[total]
    elif signed==0:
        counts=[s["keep_count"] for s in seg]
        if min(counts)<1: return None
        native_total=sum(counts)
        running=0
        bounds=[0]
        for count in counts:
            running+=count
            bounds.append((running*total+native_total//2)//native_total)
    else:
        return None
    if bounds[0]!=0 or any(a>=b for a,b in zip(bounds,bounds[1:])):
        return None
    footer=SOUND.search(source,marks[-1].end())
    if not footer:
        return None
    header=source[:marks[0].start()]
    sound=source[footer.start():]
    bodies=[source[m.end():marks[i+1].start() if i+1<len(marks) else footer.start()].strip()
            for i,m in enumerate(marks)]
    units=[u for s in seg for u in s.get("speaker_units",[])]
    lines = [DIALOGUE.findall(body) for body in bodies]
    if any(len(turns) != len(s.get("source_blocks", [])) for turns, s in zip(lines, seg)):
        return None
    # A scene transition remains a visual cut, but may carry an unfinished line.
    # Keep both sides in the same model invocation when either side marks the carry.
    blocked = {
        index for index, (before, after) in enumerate(zip(lines, lines[1:]), 1)
        if (before and CONTINUING_LINE.search(before[-1])) or (after and CONTINUED_LINE.match(after[0]))
    }
    authored_clock = bool(signed or any(ranges))
    full_budget = use_full_authored_budget and authored_clock and duration_mode == "自定义时长"
    if full_budget and bounds[-1] < MIN_AUTHORED_TAKE_FRAMES:
        return None
    action_blocked = {
        index for index, body in enumerate(bodies[:-1], 1)
        if full_budget and ACTION_CARRIES_TO_NEXT_SHOT.search(DIALOGUE.sub("", body))
    }
    cut_blocked = blocked | action_blocked
    ends = (full_authored_budget_blocks(bounds, cut_blocked) if full_budget
            else natural_blocks(bounds, blocked, authored_clock=authored_clock))
    if not ends:
        if diagnostics is not None and bounds[-1] > 480 and (signed or any(ranges)):
            # Distinguish a timing conflict from a cut that would split an utterance.
            possible = ()
            if cut_blocked:
                possible = (full_authored_budget_blocks(bounds, cut_blocked, explain_conflicts=True) if full_budget
                            else natural_blocks(bounds, blocked, authored_clock=True, explain_conflicts=True))
            conflicting = sorted(set(possible) & cut_blocked)
            action_conflict = bool(set(conflicting) & action_blocked)
            shifted_cuts = []
            for index, segment in enumerate(seg[1:], 1):
                planned = segment.get("output_start")
                authored = bounds[index]
                if type(planned) is int and planned != authored:
                    shifted_cuts.append({"shot": index + 1, "authored_frame": authored,
                                         "fallback_frame": planned, "delta_frames": planned - authored})
            diagnostics.update(
                fallback_cut_shifts=shifted_cuts, fps=24,
                reason=("action_crosses_cut" if action_conflict else
                        "dialogue_crosses_cut" if conflicting else "no_safe_duration_cut"),
                authored_frames=bounds[-1], cut_frames=bounds[1:-1],
                conflicting_cuts=[{"after_shot": i, "before_shot": i + 1, "frame": bounds[i]}
                                  for i in conflicting],
            )
            if conflicting:
                transitions = "、".join(f"第{cut}镜到第{cut + 1}镜" for cut in conflicting)
                if action_conflict:
                    diagnostics["message"] = (
                        f"{transitions}有跨镜动作或对白。请在动作完成或整句对白结束后安排生成段切点。")
                else:
                    diagnostics["message"] = (
                        f"{transitions}有跨镜对白。请把整句对白放在同一生成段内，再在句末安排切点。")
            elif (not full_budget and not any(lines) and not units and not BOUNDARY.search(source)
                  and not CLOCK.search(header + sound)):
                edit = silent_cut_edit(bounds)
                if edit:
                    diagnostics["suggested_cut"] = edit
                    diagnostics["message"] = (
                        f"可将第{edit['before_shot']}镜的开始时间从{edit['from_frame'] / 24:.3f}秒"
                        f"调至{edit['to_frame'] / 24:.3f}秒，同时调整上一镜结束时间。这样可按{len(edit['take_frames'])}个"
                        "10至20秒的生成段安排原稿，总时长不变。")
            if "message" not in diagnostics:
                diagnostics["message"] = (
                    "现有切点无法安全分段。请在完整动作或整句对白结束处安排切点，"
                    + ("优先使生成段为20至30秒。" if full_budget else "使每个生成段为10至20秒。"))
            if shifted_cuts:
                largest = max(shifted_cuts, key=lambda cut: abs(cut["delta_frames"]))
                diagnostics["message"] = (
                    f"当前回退方案中，第{largest['shot']}镜计划在第{largest['fallback_frame'] / 24:g}秒开始，"
                    f"原稿是第{largest['authored_frame'] / 24:g}秒。"
                    + diagnostics["message"])
        return None
    # Even with one render per shot, explicit silent ranges can correct a
    # delivery clock rounded to the native sampling grid.
    needs_authored_clock = any(ranges) and any(
        shot["keep_count"] != right - left for shot, left, right in zip(seg, bounds, bounds[1:])
    )
    if not has_reference_voices and len(ends) == len(seg) and not needs_authored_clock:
        return None
    voice_owners = {}
    if has_reference_voices:
        conflicts = []
        fits = True
        for shot_number, (left, right, segment) in enumerate(zip(bounds, bounds[1:], seg), 1):
            seconds = segment["measured_seconds"]
            if not math.isfinite(seconds) or seconds <= 0:
                return None
            available = right - left
            if seconds <= available / 24:
                continue
            fits = False
            # An inferred model-grid length is not a duration the author requested.
            authored_gap = any(ranges) or (signed and (shot_number < len(seg) or duration_mode == "自定义时长"))
            if diagnostics is not None and authored_gap and segment.get("speaker_units"):
                required = math.ceil(seconds * 24)
                conflicts.append(dict(shot=shot_number, available_frames=available,
                                      measured_seconds=seconds, minimum_frames=required,
                                      extra_frames=required - available))
        if not fits:
            if conflicts:
                details = [
                    f"第{row['shot']}镜现有{row['available_frames']}帧，按实测对白至少需要"
                    f"{row['minimum_frames']}帧，还差{row['extra_frames']}帧。"
                    f"按0.1秒填写，本镜时长可设为{math.ceil(row['minimum_frames'] * 10 / 24) / 10:g}秒。"
                    for row in conflicts
                ]
                message = ("按原切点合段时，以下镜头的对白超时（24帧/秒）。" + "".join(details)
                           + "请延长对应镜头并调整相邻切点，或精简台词后重新测长。")
                diagnostics.update(reason="speech_exceeds_authored_window", fps=24,
                                   shots=conflicts, message=message)
            return None
        try:
            voice_owners = verified_reference_voice_owners(env, seg, sound)
        except AssertionError:
            return None
        if not voice_owners:
            return None
    elif any(u.get("voice") for u in units) or len({u.get("subject") for u in units}) > 1:
        return None
    native_conflicts = None
    if protect_native_speech_clock and units and not has_reference_voices:
        native_conflicts = native_speech_clock_conflicts(plan, bounds)
    exact_native_speech = native_conflicts == []
    if not all(bodies) or not set(map(int, PIC.findall(source_prose))) <= set(pictures):
        return None
    for index,(body,s) in enumerate(zip(bodies,seg)):
        local_slots=s["original_slots"]
        if not set(map(int, PIC.findall(DIALOGUE.sub("", body)))) <= set(local_slots):
            return None
        chunks = DIALOGUE.split(body)
        for pos in range(0, len(chunks), 2):
            prose = PIC.sub(lambda m: f"<Picture {local_slots.index(int(m[1])) + 1}>", chunks[pos])
            if voice_owners:
                # The native per-shot compiler packs all uploaded audio slots
                # densely. The grouped output below packs just this take's voices.
                uploaded = env["inventory"]["audios"]
                prose = AUDIO.sub(lambda m: f"<Audio {uploaded.index(int(m[1])) + 1}>", prose)
            chunks[pos] = prose
        native_body = "".join(chunks)
        compiled = " ".join(s["prompt"].split())
        if " ".join(native_body.split()) not in compiled:
            if not exact_native_speech:
                return None
            hold = AUTHORED_SILENT_HOLD.match(native_body)
            if (hold and s.get("visual_only") is True and s.get("source_blocks") == []
                    and not s.get("speaker_units") and not s.get("text") and not DIALOGUE.search(native_body)
                    and s.get("authored_visual_delivery_frames") == bounds[index + 1] - bounds[index]
                    and frames(hold[1]) == bounds[index + 1] - bounds[index]):
                remaining = native_body[hold.end():]
                projected_hold = CONFIRMED_SILENT_HOLD_ACTION + remaining
                if remaining.strip() and " ".join(projected_hold.split()) in compiled:
                    continue
            # The native speech compiler consumes edge carry markers. The cut
            # planner already used them above to keep the utterance together.
            def native_line(match):
                line = match[0]
                if index in blocked:
                    line = CONTINUED_LINE.sub(lambda m: re.sub(SCENE_TRANSITION, "", m[0], flags=re.I), line)
                if index + 1 in blocked:
                    line = CONTINUING_LINE.sub("</d>", line)
                return line

            projected = DIALOGUE.sub(native_line, native_body)
            if projected == native_body or " ".join(projected.split()) not in compiled:
                return None
            bodies[index] = DIALOGUE.sub(native_line, body)
    inserts = {}
    if group_authored_inserts:
        from .shot_scene_conditions import insert_source, protected

        inserts = {i: slot for i, body in enumerate(bodies) if (slot := insert_source(body))}
        if inserts:
            from .authored_still_presentation import needs_labels, visual_text
            from .shot_scene_conditions import scoped
            if __package__ and "." in __package__:
                from ..ppc_workflow_nodes.parser import scope_picture_context
            else:
                from ppc_workflow_nodes.parser import scope_picture_context

            editorial = set(inserts.values())
            live = [body for i, body in enumerate(bodies) if i not in inserts]
            if (len(editorial) != 1 or not live
                    or any(protected(seg[i]) for i in inserts)
                    or editorial & set(map(int, PIC.findall("\n".join(live) + sound)))):
                return None
            allowed = [slot for slot in pictures if slot not in editorial]
            header = scope_picture_context(header, set(allowed))
            if editorial & set(map(int, PIC.findall(header))):
                return None
            for index, slot in inserts.items():
                underlay = scoped(source, bodies[index], allowed, overlay=True)
                if underlay is None:
                    return None
                underlay = underlay.partition("detailed_description:\n[Shot 1]\n")[2]
                ending = SOUND.search(underlay)
                if ending:
                    underlay = underlay[:ending.start()]
                tags = DIALOGUE.findall(bodies[index])
                if DIALOGUE.findall(underlay) != tags:
                    return None
                bodies[index] = underlay.strip()
    if protect_native_speech_clock and units and not (voice_owners or inserts or exact_native_speech):
        if diagnostics is not None and native_conflicts:
            shots = "、".join(str(conflict["shot"]) for conflict in native_conflicts)
            diagnostics.update(
                fps=24, reason="native_speech_clock_overrun", authored_frames=bounds[-1],
                overlong_shots=native_conflicts,
                message=f"第{shots}镜的台词超过原定时窗，已保留逐镜生成。"
                        "如需合段，请延长对应镜头的时窗或缩短台词，并在整句结束后安排切点。",
            )
        return None
    if BOUNDARY.search("\n".join([header, *bodies, sound]) if inserts else source):
        return None
    global_clock = CLOCK.search(header + sound)
    if len(ends) > 1 and global_clock:
        return None
    isolated = {}
    if isolate_silent_shot_references and exact_native_speech and not inserts and not global_clock:
        from .shot_scene_conditions import silent_scene_slot
        for i, segment in enumerate(seg):
            if (segment.get("visual_only") is True and segment.get("source_blocks") == []
                    and not segment.get("speaker_units") and not segment.get("text")
                    and segment.get("authored_visual_delivery_frames") == bounds[i+1]-bounds[i]
                    and not blocked.intersection((i, i+1))):
                if (slot := silent_scene_slot(bodies[i], pictures)) is not None:
                    isolated[i] = slot
        ends = tuple(sorted(set(ends) | {n for i in isolated for n in (i,i+1) if n > 0}))
    begin=0
    output=[]
    for end in ends:
        start,stop=bounds[begin],bounds[end]
        lines=[]
        for i in range(begin,end):
            def local(m):
                t=cue_frame(m[1],m[2])
                if not bounds[i]<=t<=bounds[i+1]:
                    raise ValueError("out-of-shot action clock")
                return stamp(t-start)
            action = bodies[i]
            if ranges[i] and not signed:
                heading = SHOT_RANGE.match(action)
                if heading and heading.groups() == ranges[i].groups():
                    action = action[heading.end():]
            if seg[i].get("visual_only") and not DIALOGUE.search(action):
                hold = AUTHORED_SILENT_HOLD.match(action)
                if hold:
                    # Reference-voice plans record the hold in seconds before padding the model grid.
                    confirmed = seg[i].get("authored_visual_delivery_frames") or (
                        has_reference_voices and seg[i].get("measured_seconds") == float(hold[1])
                    )
                    if confirmed:
                        action = CONFIRMED_SILENT_HOLD_ACTION + action[hold.end():]
            body="".join(piece if k%2 else CLOCK.sub(local,piece)
                         for k,piece in enumerate(DIALOGUE.split(action)))
            lines.append(f"[Shot {i-begin+1}] At {stamp(bounds[i]-start)},\n{body}")
        selected_units = [unit for shot in seg[begin:end] for unit in shot.get("speaker_units", [])]
        take_header = header
        take_body = "\n".join(lines) + "\n" + sound
        if len(ends) > 1 and not inserts:
            take_header = scoped_prop_lists(take_header, bodies[begin:end], sound)
        if voice_owners:
            if len(ends) > 1:
                take_header = scoped_cast_header(take_header, seg[begin:end], bodies[begin:end], sound)
            voice_slots = sorted({u["voice"] for u in selected_units})
            by_slot = {slot: local for local, slot in enumerate(voice_slots, 1)}
            if set(map(int, AUDIO.findall(DIALOGUE.sub("", take_body)))) - set(by_slot):
                return None

            def local_audio(match):
                slot = int(match[1])
                if slot in by_slot:
                    return f"<Audio {by_slot[slot]}>"
                return f"the voice of <Subject {voice_owners[slot]}> (no reference supplied for this segment)"

            take_header = AUDIO.sub(local_audio, take_header)
            chunks = DIALOGUE.split(take_body)
            for index in range(0, len(chunks), 2):
                chunks[index] = AUDIO.sub(local_audio, chunks[index])
            take_body = "".join(chunks)
        text=take_header+take_body
        used = set(map(int, PIC.findall(DIALOGUE.sub("", text))))
        slots=[x for x in pictures if x in used]
        if not slots: return None
        text="".join(piece if k%2 else PIC.sub(lambda m:f"<Picture {slots.index(int(m[1]))+1}>",piece)
                     for k,piece in enumerate(DIALOGUE.split(text)))
        padded=slots+[0]*(9-len(slots))
        count=stop-start
        s=deepcopy(seg[begin])
        s.update(shot=begin,segment_index=len(output),output_start=start,keep_start=0,keep_count=count,
                 measured_seconds=count/24,model_frames=5+17*((max(5,count)-5+16)//17),prompt=text,
                 submitted_authored_cut_group=True,raw_passthrough=True,native_audio=True,visual_only=False,original_slots=slots,slot_indices=padded,
                 bindings=[],crop_source=0,identity_subjects=[],declared_subjects=[],subject_roles={},
                 authored_shot_indices=list(range(begin,end)),local_cut_frames=[n-start for n in bounds[begin:end]])
        s.update({f"slot_{i}":v for i,v in enumerate(padded,1)})
        if full_budget:
            s["full_authored_budget"] = True
        if begin in isolated and end == begin + 1:
            s["isolated_silent_reference_slot"] = isolated[begin]
        if slots != pictures:
            s["reference_scope"] = {
                "reason": "explicit_authored_shot",
                "available_slots": list(pictures),
                "selected_slots": list(slots),
            }
        s["source_blocks"]=[v for b in seg[begin:end] for v in b.get("source_blocks",[])]
        s["speaker_units"] = selected_units
        if voice_owners:
            s["confirmed_group_voice_slots"] = voice_slots
        if exact_native_speech:
            s["native_speech_clock_verified"] = True
        s["text"]="".join(b.get("text","") for b in seg[begin:end])
        s["grouped_source_provenance"]=[{k:seg[i][k] for k in ("shot","source_metadata","action_provenance")
                                         if k in seg[i]} for i in range(begin,end)]
        if any(i in inserts for i in range(begin,end)):
            s["authored_insert_windows"] = [
                {"shot": i, "start": bounds[i] - start, "end": bounds[i + 1] - start,
                 "slot": inserts[i], "needs_labels": needs_labels(visual_text(source, seg[i]))}
                for i in range(begin, end) if i in inserts
            ]
        if voice_owners:
            # Validate the final local-slot header before selecting the grouped route.
            if __package__ and "." in __package__:
                from ..ppc_workflow_nodes.audio_route import grouped_voice_route
            else:
                from ppc_workflow_nodes.audio_route import grouped_voice_route
            try:
                grouped_voice_route({"prompt": s["prompt"]}, s, env["inventory"]["audios"])
            except ValueError:
                return None
        output.append(s)
        begin=end
    return dict(plan,count=len(output),segments=output,output_frames=bounds[-1],actual_seconds=bounds[-1]/24)



def add_delivery_windows(candidate,native):
    """Copy shot permissions and provenance onto the kept, segment-local frame clock."""
    for group in candidate["segments"]:
        if not group.get("submitted_authored_cut_group"):
            continue
        indices=group["authored_shot_indices"]
        cuts=group["local_cut_frames"]+[group["keep_count"]]
        if (len(cuts)!=len(indices)+1 or cuts[0]!=0
                or any(b<=a for a,b in zip(cuts,cuts[1:]))):
            raise ValueError("invalid authored delivery windows")
        group["authored_shot_windows"]=[
            {"start":cuts[i],"end":cuts[i+1],"metadata":deepcopy(native["segments"][index])}
            for i,index in enumerate(indices)]
