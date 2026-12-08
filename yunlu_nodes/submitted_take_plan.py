"""Coalesce compatible silent beats using the current request and its native plan."""
from copy import deepcopy
import json
import math
import re

SHOT = re.compile(r"(?im)^[ \t]*\[Shot[ \t]+(\d+)\](?:[ \t]+At[ \t]+(\d+):([0-5]\d(?:\.\d+)?)[ \t]*[,，])?[ \t]*")
SOUND = re.compile(r"(?im)^[ \t]*(?:overall_soundscape|non_diegetic_music):")
SAME = re.compile(r"\b(?:one|single|same)\s+(?:continuous|uninterrupted|unbroken)\s+(?:shot|take)\b|同一(?:个)?连续镜头|一镜到底", re.I)
PROTECTED = re.compile(r"<(?:d>|audio\s|video\s|subject\s)|首帧|尾帧|原图|插图|换场|转场|切镜|切换|蒙太奇|原样展示|无缝衔接|转场|first frame|last frame|keyframe|cut to|hard cut|cutaway|crossfade|dissolve|transition|montage|@PPC_|insert|show (?:the )?original|new (?:location|scene)|scene change",re.I)
# Framing ratios in prose can follow "at" too. Padded minutes or fractional
# seconds still identify a time, even when the digits resemble a common ratio.
CLOCK = re.compile(
    r"(?<![\d:])(?!(?:9:16|16:10)(?!\d|\.\d))"
    r"(\d+):([0-5]\d(?:\.\d+)?)(?!\d|[.:]\d)")
PIC = re.compile(r"<Picture\s+(\d+)>",re.I)
# Only fields that describe an individual beat can vary within a compatible take.
PER_BEAT = {"shot","segment_index","output_start","model_frames","keep_count","measured_seconds",
            "prompt","source_metadata","action_provenance"}
OWNED = ("first_frame_enabled","last_frame_enabled","raw_passthrough","continuation","guide_enabled",
         "carry_image","boundary_image_inherit","crop_source","internal_split_origin","speaker_units",
         "source_blocks","text","identity_subjects","declared_subjects","subject_roles",
         "c1_authored_cut_v1","scene_condition_contract","authored_still","reference_frame_guard",
         "duration_action_override","same_take_group","boundary_image_inherit","crop_used","crop_request")


def stamp(frames):
    ms=round(frames*1000/24)
    return f"{ms//60000:02}:{ms%60000//1000:02}.{ms%1000:03}"


def same_shot_voice_plan(plan, request, duration_mode):
    """Rejoin utterance splits of one authored shot without creating visual cuts."""
    from .submitted_cut_plan import verified_reference_voice_owners

    segments = plan["segments"]
    total = plan["output_frames"]
    if (plan.get("schema") != "rh-native-plan-v1" or plan.get("mode") != "with_voice"
            or not 1 < len(segments) == plan["count"] or not 0 < total <= 480
            or request["inventory"]["videos"] or duration_mode not in ("自动时长", "自定义时长")):
        return
    pad_to_four = duration_mode == "自定义时长" and request["selected_seconds"] == 4 and total < 96
    if duration_mode == "自定义时长" and not pad_to_four and round(request["selected_seconds"] * 24) != total:
        return
    source = json.loads(request["parser_input"])["prompt"]
    marks = list(SHOT.finditer(source))
    if (len(marks) != 1 or marks[0][1] != "1" or not source.startswith("subject_definitions:")
            or CLOCK.search(source) or source.count("detailed_description:") != 1 or source.count("overall_soundscape:") != 1):
        return
    first = segments[0]
    slots = first["original_slots"]
    if slots != request["inventory"]["images"] or slots != list(range(1, len(slots) + 1)):
        return
    changing = {"segment_index", "output_start", "model_frames", "keep_count", "measured_seconds",
                "text", "source_blocks", "speaker_units", "prompt", "action_provenance", "segment_opening_scope_v1"}
    stable = {k: v for k, v in first.items() if k not in changing}
    unsafe = ("raw_passthrough", "guide_enabled", "visual_only", "continuation", "crop_source",
              "first_frame_enabled", "last_frame_enabled", "carry_image", "boundary_image_inherit",
              "authored_insert_windows", "authored_shot_windows", "internal_split_origin", "voice_visual_scope")
    units, blocks, dialogues = [], [], []
    elapsed = 0
    for index, seg in enumerate(segments):
        if (seg["segment_index"] != index or seg["output_start"] != elapsed or seg["keep_count"] <= 0
                or seg["shot"] != 0 or seg["keep_start"] != 0 or not seg["native_audio"]
                or any(seg.get(k) for k in unsafe) or not seg["speaker_units"]
                or {k: v for k, v in seg.items() if k not in changing} != stable):
            return
        elapsed += seg["keep_count"]
        units.extend(seg["speaker_units"])
        blocks.extend(seg["source_blocks"])
        dialogues.extend(re.findall(r"<d>.*?</d>", seg["prompt"], re.S))
    if (elapsed != total or blocks != list(range(len(units)))
            or blocks != [u["source_block"] for u in units] or any(u.get("participants") for u in units)
            or len(dialogues) != len(units) or dialogues != re.findall(r"<d>.*?</d>", source, re.S)):
        return
    group = deepcopy(first)
    group.update(speaker_units=units, source_blocks=blocks)
    owners = verified_reference_voice_owners(request, [group], source.partition("overall_soundscape:")[2])
    if len(owners) < 2 or sorted(owners) != list(range(1, len(owners) + 1)):
        return
    group.update(prompt=source, text="".join(s["text"] for s in segments), keep_count=total,
                 model_frames=5+17*((max(5,total)-5+16)//17), raw_passthrough=True,
                 confirmed_group_voice_slots=sorted(owners),
                 measured_seconds=sum(s["measured_seconds"] for s in segments),
                 grouped_source_provenance=[{k: deepcopy(s[k]) for k in ("shot", "source_blocks", "action_provenance", "segment_opening_scope_v1") if k in s} for s in segments])
    candidate = dict(plan, count=1, segments=[group])
    if pad_to_four:
        from ppc_workflow_nodes.minimum_delivery import PPCTerminalMinimumDelivery

        # The native compiler reports measured dialogue time here, even on a four-second form.
        # Keep that time for the closing cue and use the normal delivery padding before sampling.
        group["delivered_frames"] = total
        padded, = PPCTerminalMinimumDelivery().run(json.dumps(candidate), minimum_seconds=4)
        return json.loads(padded)
    return candidate


def grouped_plan(plan, envelope, duration_mode):
    inventory=envelope["inventory"]
    source=envelope["source"]
    if (plan.get("schema")!="rh-native-plan-v1" or plan.get("mode")!="without_voice"
            or inventory["audios"] or inventory["videos"] or len(inventory["images"])!=1
            or not SAME.search(source) or PROTECTED.search(source)):
        return
    seg=plan["segments"]
    if not 2<=len(seg)<=120 or plan.get("count")!=len(seg):
        return
    marks=list(SHOT.finditer(source))
    if [int(m[1]) for m in marks]!=list(range(1,len(seg)+1)):
        return
    slot=inventory["images"][0]
    if any(int(v)!=slot for v in PIC.findall(source)):
        return
    starts=[0]
    native_bodies=[]
    shared_text=None
    contract={k:v for k,v in seg[0].items() if k not in PER_BEAT}
    for i,s in enumerate(seg):
        if (s.get("shot")!=i or s.get("segment_index")!=i or s.get("output_start")!=starts[-1]
                or s.get("keep_start")!=0 or type(s.get("keep_count")) is not int or s["keep_count"]<=0
                or s.get("visual_only") is not True or s.get("native_audio") is not True
                or s.get("original_slots")!=[slot] or any(s.get(k) for k in OWNED)
                or any(s.get(k) != v for k,v in contract.items())
                or {k for k in s if k not in PER_BEAT}!=set(contract)):
            return
        bindings=s.get("bindings",[])
        if (len(bindings)!=1 or bindings[0].get("role") not in ("declared_reference","scene")
                or bindings[0].get("original_slot")!=slot or bindings[0].get("local_picture")!=1
                or s.get("slot_1")!=slot or s.get("slot_indices")!=[slot]+[0]*8):
            return
        # Use the compiled native shell so negative reference-image, pacing and sound
        # instructions survive. Conflicting per-shot direction takes the original route.
        head,separator,description=s["prompt"].partition("detailed_description:")
        ending=SOUND.search(description)
        if not separator or not ending:
            return
        detail=description[:ending.start()]
        markers=list(SHOT.finditer(detail))
        if len(markers)!=1 or detail[:markers[0].start()].strip():
            return
        shell=(head+separator+"\n",description[ending.start():])
        if shared_text is not None and shared_text!=shell:
            return
        shared_text=shell
        native_bodies.append(detail[markers[0].end():].strip())
        # Never absorb an authored cut if the measured film clock disagrees with it.
        if marks[i][2] and abs((int(marks[i][2])*60+float(marks[i][3]))*24-starts[-1])>1:
            return
        starts.append(starts[-1]+s["keep_count"])
    if starts[-1]!=plan.get("output_frames"):
        return
    if duration_mode == "自定义时长":
        from .submitted_cut_plan import frames

        requested = envelope.get("selected_seconds")
        if type(requested) not in (int, float) or not math.isfinite(requested) or requested <= 0:
            return
        # Native per-beat sampling rounds each beat to its own model grid.
        # Keep the original interior cut points on the requested delivery clock.
        target = frames(requested)
        if target <= starts[-2]:
            return
        starts[-1] = target
    elif duration_mode != "自动时长":
        requested = envelope.get("selected_seconds")
        if type(requested) not in (int, float) or not 0 < requested <= 20:
            return
    # Automatic mode uses the compiled delivery clock. Never introduce an
    # independent render boundary into a continuous take.
    if starts[-1] > 480:
        return
    ends=(len(seg),)
    footer=SOUND.search(source,marks[-1].end())
    boundary=footer.start() if footer else len(source)
    bodies=[source[m.end():marks[i+1].start() if i+1<len(seg) else boundary].strip() for i,m in enumerate(marks)]
    # The native compiler may add policy text. Verify each submitted action survives
    # in its own current compiled beat before accepting a grouped plan.
    def compact(value):
        return " ".join(value.split())
    def mapped(body):
        return compact(PIC.sub("<Picture 1>",body))
    if not all(bodies) or not all(mapped(b) in compact(n) for b,n in zip(bodies,native_bodies)):
        return
    merged=[]
    begin=0
    for end in ends:
        offset=starts[begin]
        pieces=[]
        for i in range(begin,end):
            def rebase(m):
                n=round(24*(int(m[1])*60+float(m[2])))
                if not starts[i]<=n<=starts[i+1]:
                    raise ValueError("ambiguous authored clock")
                return stamp(n-offset)
            pieces.append(f"[Shot {i-begin+1}] At {stamp(starts[i]-offset)}, "+CLOCK.sub(rebase,native_bodies[i]))
        count=starts[end]-offset
        s=deepcopy(seg[begin])
        prompt=shared_text[0]+"\n".join(pieces)+"\n"+shared_text[1]
        s.update(prompt=prompt,segment_index=len(merged),model_frames=5+17*((max(5,count)-5+16)//17),
                 keep_count=count,output_start=offset,measured_seconds=count/24,
                 authored_shot_indices=list(range(begin,end)))
        # Provenance is consumed downstream. Preserve all beats instead of attributing a group to its first.
        s["grouped_source_provenance"]=[{k:seg[i][k] for k in ("shot","source_metadata","action_provenance") if k in seg[i]}
                                        for i in range(begin,end)]
        merged.append(s)
        begin=end
    result = dict(plan, count=len(merged), segments=merged)
    if duration_mode == "自定义时长":
        result.update(output_frames=starts[-1], actual_seconds=starts[-1] / 24)
    return result


class PPCSubmittedTakePlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"native_plan":("STRING",{"forceInput":True}),
                            "current_request":("STRING",{"forceInput":True})},
                "optional":{"enabled":("BOOLEAN",{"default":False}),"group_authored_cuts":("BOOLEAN",{"default":False}),"duration_mode":("STRING",{"forceInput":True}),"emit_authored_windows":("BOOLEAN",{"default":False}),"preserve_spoken_output":("BOOLEAN",{"default":False}),"unclamped_custom_seconds":("FLOAT",{"forceInput":True}),
                            "group_authored_inserts":("BOOLEAN",{"default":False}),
                            "group_reference_voices":("BOOLEAN",{"default":False}),
                            "protect_native_speech_clock":("BOOLEAN",{"default":False}),
                            "isolate_silent_shot_references":("BOOLEAN",{"default":False}),
                            "plan_text_only_authored_30":("BOOLEAN",{"default":False}),
                            "sampling_megapixels":("FLOAT",{"default":0.0,"min":0.0,"forceInput":True})}}
    RETURN_TYPES=("STRING","BOOLEAN")
    RETURN_NAMES=("plan","grouped")
    FUNCTION="apply"
    CATEGORY="PPC/Workflow"

    def apply(self,native_plan,current_request,enabled=False,group_authored_cuts=False,duration_mode="",emit_authored_windows=False,preserve_spoken_output=False,unclamped_custom_seconds=None,group_authored_inserts=False,group_reference_voices=False,protect_native_speech_clock=False,isolate_silent_shot_references=False,plan_text_only_authored_30=False,sampling_megapixels=0.0):
        if enabled:
            try:
                plan=json.loads(native_plan)
                request=json.loads(current_request)
                # Group the authored content clock before the delivery floor adds a quiet tail.
                # The scalar floor still applies to the original route if grouping falls back.
                short_custom = (
                    duration_mode == "自定义时长"
                    and type(unclamped_custom_seconds) in (int, float)
                    and request.get("selected_seconds") in (4, 5)
                    and 0 < unclamped_custom_seconds < request["selected_seconds"]
                )
                if short_custom:
                    request["selected_seconds"] = unclamped_custom_seconds
                diagnostics = {}
                if plan_text_only_authored_30:
                    from .text_only_authored_takes import plan_text_only_authored_takes
                    text_only = plan_text_only_authored_takes(
                        plan, request, duration_mode, diagnostics=diagnostics,
                        sampling_megapixels=sampling_megapixels)
                    if text_only is not None:
                        return json.dumps(text_only, ensure_ascii=False), True
                    if not group_authored_cuts or duration_mode != "自定义时长":
                        if diagnostics:
                            plan["submitted_cut_diagnostic"] = diagnostics
                            return json.dumps(plan, ensure_ascii=False), False
                        return native_plan, False
                candidate = None if plan_text_only_authored_30 else grouped_plan(plan,request,duration_mode)
                if candidate is None and group_authored_cuts:
                    from .submitted_cut_plan import authored_cut_plan
                    candidate=authored_cut_plan(
                        plan,request,duration_mode,
                        group_authored_inserts=group_authored_inserts and emit_authored_windows,
                        group_reference_voices=group_reference_voices and emit_authored_windows,
                        protect_native_speech_clock=protect_native_speech_clock and emit_authored_windows,
                        isolate_silent_shot_references=(isolate_silent_shot_references
                                                        and protect_native_speech_clock and emit_authored_windows),
                        use_full_authored_budget=plan_text_only_authored_30,
                        diagnostics=diagnostics)
                if (candidate is None and not plan_text_only_authored_30 and group_authored_cuts
                        and emit_authored_windows and group_reference_voices):
                    candidate = same_shot_voice_plan(plan, request, duration_mode)
                if candidate and emit_authored_windows:
                    from .submitted_cut_plan import add_delivery_windows
                    add_delivery_windows(candidate,plan)
                if candidate:
                    # Insert windows and verified reference voices keep the authored clock.
                    exact_clock = any(s.get("full_authored_budget") or s.get("authored_insert_windows")
                                      or s.get("confirmed_group_voice_slots")
                                      or s.get("native_speech_clock_verified")
                                      for s in candidate["segments"])
                    if (preserve_spoken_output and not exact_clock and duration_mode != "自动时长"
                            and any(s.get("speaker_units") or s.get("text", "").strip()
                                    for s in candidate["segments"])):
                        # The group-to-length shortcut cannot know which words occupy its tail.
                        # Keep the requested-length workflow's own timing path in this case.
                        return native_plan,False
                    # The native accounting node receives the cropped video and PCM.
                    # H3 still needs the padded 5+17k length at its sampling input.
                    for segment in candidate["segments"]:
                        segment["delivered_frames"]=segment["keep_count"]
                        if exact_clock:
                            segment["exact_group_delivery_clock"] = True
                            if ((segment["model_frames"] > segment["keep_count"]
                                 or segment.get("native_speech_clock_verified"))
                                    and (segment.get("speaker_units") or segment.get("text", "").strip())):
                                segment["protect_group_audio_crop"] = True
                        if (preserve_spoken_output and not exact_clock and duration_mode=="自动时长"
                                and segment.get("submitted_authored_cut_group")
                                and (segment.get("speaker_units") or segment.get("text","").strip())):
                            segment["preserve_native_spoken_output"]=True
                            segment["delivered_frames"]=segment["model_frames"]
                    return json.dumps(candidate,ensure_ascii=False),True
                if diagnostics:
                    plan["submitted_cut_diagnostic"] = diagnostics
                    return json.dumps(plan, ensure_ascii=False), False
                exact_four = (duration_mode == "自定义时长" and unclamped_custom_seconds == 4
                              and request.get("selected_seconds") == 4)
                if ((short_custom or exact_four) and request.get("raw_route") is True
                        and len(plan["segments"]) == 1 and plan["segments"][0].get("raw_passthrough")):
                    # The delivery floor sees the compiler's clamped seconds.
                    # Preserve the selected content time for its closing cue.
                    plan["requested_content_seconds"] = unclamped_custom_seconds
                    return json.dumps(plan, ensure_ascii=False), False
            except (KeyError,TypeError,ValueError,IndexError,OverflowError):
                pass
        return native_plan,False


NODE_CLASS_MAPPINGS={"PPCSubmittedTakePlan":PPCSubmittedTakePlan}
