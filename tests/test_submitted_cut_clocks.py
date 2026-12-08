import json,unittest
import re
from copy import deepcopy
import torch
from ppc_workflow_nodes.adapter import build_adapter_result
from ppc_workflow_nodes.audio_route import GROUPED_VOICE_CUE, route_single_speaker
from ppc_workflow_nodes.auto_duration_plan import build_without_voice_plan
from ppc_workflow_nodes.auto_duration_text import build_clip_timing, build_duration_projection
from ppc_workflow_nodes.fixed_text_nodes import (
    _fixed_409612, _fixed_414013, _fixed_500042, _fixed_500043, _fixed_500044, _fixed_500050, _fixed_500116,
    _fixed_762001,
)
from ppc_workflow_nodes.first_error import PPCRequireRunnerSuccess
from ppc_workflow_nodes.measured_clock import build_duration_plan
from ppc_workflow_nodes.parser import build_parser_result
from test_submitted_take_plan import request
from yunlu_nodes.submitted_take_plan import PPCSubmittedTakePlan
from yunlu_nodes.submitted_cut_plan import CLOCK, authored_cut_plan, natural_blocks
from yunlu_nodes.spoken_reference_guard import PPCSpokenReferenceFrameGuard


def compile_reference_speech(source, seconds, line_seconds, audio_flags="false,false,true"):
    env = build_adapter_result(
        source, "false,false,true,true,true,true,true,true,true|" + audio_flags + "|true,true,true|" + str(seconds))
    parsed = build_parser_result(env["parser_input"], scene_scope_contract=True)
    temporal, _, failed = _fixed_500043(json.dumps(parsed))
    assert not failed, temporal
    parsed = json.loads(temporal)
    measured = {"measured_windows": [
        {"shot": i, "source_blocks": [i], "seconds": span} for i, span in enumerate(line_seconds)
    ]}
    native = build_duration_plan(json.dumps(parsed), json.dumps(measured))
    for runner in (_fixed_500042, _fixed_500044):
        output, _, failed = runner(json.dumps(native), json.dumps(parsed))
        assert not failed, output
        native = json.loads(output)
    return native, env


class CutClock(unittest.TestCase):
    def test_full_budget_keeps_continuing_action_inside_one_reference_take(self):
        for cue in ("The action continues into the next shot.", "动作延续到下一镜。"):
            with self.subTest(cue=cue):
                actions = [
                    "From 00:00.000 to 00:09.000, Show the bowl.",
                    f"From 00:09.000 to 00:20.000, Begin pouring. {cue}",
                    "From 00:20.000 to 00:26.000, Show the end of the pour from above.",
                    "From 00:26.000 to 00:44.000, Show the filled bowl.",
                ]
                native, env = request(1, actions, 44, "Indoor room.", direction="Hard cuts.",
                                      planner=build_without_voice_plan)
                payload, active = PPCSubmittedTakePlan().apply(
                    json.dumps(native), json.dumps(env), enabled=True, group_authored_cuts=True,
                    duration_mode="自定义时长", emit_authored_windows=True, plan_text_only_authored_30=True)
                self.assertTrue(active)
                first, second = json.loads(payload)["segments"]
                self.assertEqual([first["delivered_frames"], second["delivered_frames"]], [624, 432])
                self.assertEqual(first["local_cut_frames"], [0, 216, 480])
                self.assertIn(cue, first["prompt"])
                self.assertNotIn(cue, second["prompt"])

    def test_shared_full_budget_keeps_picture_slots_and_exact_authored_cuts(self):
        for clocks, expected in (((0, 7, 15, 26), [624]), ((0, 9, 20, 29, 44), [480, 576])):
            with self.subTest(clocks=clocks):
                actions = [
                    f"From 00:{left:06.3f} to 00:{right:06.3f}, Show the table from angle {index}."
                    for index, (left, right) in enumerate(zip(clocks, clocks[1:]), 1)
                ]
                native, env = request(1, actions, clocks[-1], "Indoor room.", direction="Hard cuts.",
                                      planner=build_without_voice_plan)
                payload, active = PPCSubmittedTakePlan().apply(
                    json.dumps(native), json.dumps(env), enabled=True, group_authored_cuts=True,
                    duration_mode="自定义时长", emit_authored_windows=True, plan_text_only_authored_30=True)
                self.assertTrue(active)
                result = json.loads(payload)
                self.assertEqual([segment["delivered_frames"] for segment in result["segments"]], expected)
                for segment in result["segments"]:
                    self.assertEqual(segment["original_slots"], [1])
                    self.assertEqual(segment["slot_1"], 1)
                    self.assertLessEqual(segment["model_frames"], 719)
                    payload, _, failed = _fixed_762001(json.dumps(segment), "{}")
                    self.assertFalse(failed, payload)
                    crop = json.loads(payload)
                    self.assertEqual(crop["delivered_frames"], segment["delivered_frames"])
                    self.assertEqual(crop["render_frames"], segment["model_frames"])
                    self.assertEqual(crop["crop_enabled"], crop["render_frames"] != crop["delivered_frames"])
                    self.assertEqual(
                        segment["local_cut_frames"],
                        [24 * clocks[index] - segment["output_start"] for index in segment["authored_shot_indices"]],
                    )

    def test_full_budget_keeps_automatic_untimed_and_one_take_routes(self):
        cases = (
            (["Show the table.", "Show the door."], "Hard cuts.", "自定义时长"),
            (["At 00:00.000, Show the table.", "At 00:08.000, Show the door."], "Hard cuts.", "自动时长"),
            (["At 00:00.000, Show the table.", "At 00:08.000, Show the door."],
             "One continuous take.", "自定义时长"),
        )
        for actions, direction, mode in cases:
            with self.subTest(direction=direction, mode=mode):
                native, env = request(1, actions, 16, "Indoor room.", direction=direction)
                serialized = json.dumps(native)
                result = PPCSubmittedTakePlan().apply(
                    serialized, json.dumps(env), enabled=True, group_authored_cuts=True,
                    duration_mode=mode, emit_authored_windows=True, plan_text_only_authored_30=True)
                self.assertEqual(result, (serialized, False))

    def test_reference_voice_silent_tail_uses_measured_hold(self):
        source = """subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.
detailed_description:
[Shot 1] At 00:00.000, show the guest.
<Subject 1> (S1) says: <d>[Chinese]请坐。</d>
[Shot 2] At 00:04.000, show the host.
<Subject 2> (S2) says: <d>[Chinese]谢谢。</d>
[Shot 3] At 00:08.000, 本镜无对白，停留 2 秒。 Keep the room empty.
overall_soundscape:
Quiet room tone."""
        env = build_adapter_result(source, "false,false,true,true,true,true,true,true,true|false,false,true|true,true,true|10")
        parsed = build_parser_result(env["parser_input"], scene_scope_contract=True)
        text, _, failed = _fixed_500043(json.dumps(parsed))
        self.assertFalse(failed, text)
        windows = [{"shot": i, "source_blocks": [i] if i < 2 else [], "seconds": 2} for i in range(3)]
        native = build_duration_plan(text, json.dumps({"measured_windows": windows}))
        for fn in (_fixed_500042, _fixed_500044):
            raw, _, failed = fn(json.dumps(native), text)
            self.assertFalse(failed, raw)
            native = json.loads(raw)
        self.assertNotIn("authored_visual_delivery_frames", native["segments"][-1])
        raw, active = PPCSubmittedTakePlan().apply(json.dumps(native), json.dumps(env), True, True,
            "自定义时长", True, True, 10, group_reference_voices=True)
        self.assertTrue(active)
        take, = json.loads(raw)["segments"]
        self.assertNotIn("本镜无对白", take["prompt"])
        self.assertIn("Keep the room empty.", take["prompt"])

    def test_scoped_prop_lists_keep_roles_global_references_and_ambiguous_inputs(self):
        from yunlu_nodes.submitted_cut_plan import scoped_prop_lists
        header = ("<Picture 2>, <Picture 4>, and <Picture 9> are prop references as assigned in the shots: "
                  "<Picture 2> references the case; <Picture 4> and <Picture 9> reference the finish.\n"
                  "Declared uploaded references, with their original user roles: <Picture 2>, <Picture 4>, <Picture 9>.\n")
        actions = ["Use <Picture 2> for the case and <Picture 9> for the finish."]
        scoped = scoped_prop_lists(header, actions, "")
        self.assertNotIn("<Picture 4>", scoped)
        self.assertIn("<Picture 2> references the case", scoped)
        self.assertIn("<Picture 9> references the finish", scoped)
        for protected, shots in (
            (header + "Keep <Picture 4> as the lighting reference.", actions),
            (header + "Use all reference images.", actions),
            (header, actions + ["The child enters."]),
            (header, ["Use <Picture 9> for the finish."]),
        ):
            with self.subTest(protected=protected, shots=shots):
                self.assertEqual(scoped_prop_lists(protected, shots, ""), protected)

    def test_split_takes_keep_silent_listener_only_when_in_frame(self):
        for listener in ("", " and the silent guest from <Picture 1>"):
            source = f"""subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.
detailed_description:
[Shot 1] From 00:00.000 to 00:10.000, show the host from <Picture 2>{listener}.
<Subject 2> (S2) says: <d>[Chinese]请坐。</d>
[Shot 2] From 00:10.000 to 00:20.042, show the guest from <Picture 1>.
<Subject 1> (S1) says: <d>[Chinese]谢谢。</d>
overall_soundscape:
Quiet room tone."""
            native, env = compile_reference_speech(source, 20.042, [8.9, 8.9])
            for mode in ("自动时长", "自定义时长"):
                with self.subTest(listener=bool(listener), mode=mode):
                    result, active = PPCSubmittedTakePlan().apply(json.dumps(native), json.dumps(env),
                        True, True, mode, True, True, group_reference_voices=True)
                    self.assertTrue(active)
                    first, second = json.loads(result)["segments"]
                    self.assertEqual(first["original_slots"], [1, 2] if listener else [2])
                    self.assertEqual(second["original_slots"], [1])
                    self.assertEqual([first["keep_count"], second["keep_count"]], [240, 241])

    def test_reference_like_dialogue_keeps_the_clock_and_physical_slots(self):
        for ending, seconds, expected in (
            ("20.000", 20, [(480, [1, 2], [1, 2, 0])]),
            ("20.042", 20.042, [(240, [2], [2, 0, 0]), (241, [1], [1, 0, 0])]),
        ):
            source = f"""subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.
detailed_description:
[Shot 1] From 00:00.000 to 00:10.000, show the host from <Picture 2>.
<Subject 2> (S2) says: <d>[Chinese]请念 <Picture 1>、<Picture 9>、<Video 3>。</d>
[Shot 2] From 00:10.000 to 00:{ending}, show the guest from <Picture 1>.
<Subject 1> (S1) says: <d>[Chinese]好的。</d>
overall_soundscape:
Quiet room tone."""
            native, env = compile_reference_speech(source, seconds, [8.9, 8.9])
            for mode in ("自动时长", "自定义时长"):
                with self.subTest(seconds=seconds, mode=mode):
                    packed, active = PPCSubmittedTakePlan().apply(json.dumps(native), json.dumps(env),
                        True, True, mode, True, True, group_reference_voices=True)
                    self.assertTrue(active)
                    takes = json.loads(packed)["segments"]
                    self.assertEqual(len(takes), len(expected))
                    self.assertIn("<d>[Chinese]请念 <Picture 1>、<Picture 9>、<Video 3>。</d>", takes[0]["prompt"])
                    for take, (frames, pictures, audios) in zip(takes, expected):
                        self.assertEqual((take["keep_count"], take["original_slots"]), (frames, pictures))
                        ctx = json.dumps({"segment": take, "env": env})
                        routed, _, failed = route_single_speaker(json.dumps({"prompt": take["prompt"]}), ctx)
                        self.assertFalse(failed, routed)
                        data = json.loads(routed)
                        self.assertEqual([data[f"route_audio_slot_{i}"] for i in (1, 2, 3)], audios)

    def test_long_automatic_speech_regroups_only_within_native_budget(self):
        from yunlu_nodes.submitted_take_plan import stamp

        sections = ["subject_definitions:",
                    "<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.",
                    "<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.",
                    "detailed_description:"]
        for i in range(8):
            speaker = i % 2 + 1
            sections.extend([f"[Shot {i+1}] From {stamp(216*i)} to {stamp(216*(i+1))}, show the speaker.",
                             f"<Subject {speaker}> (S{speaker}) says: <d>[English]Line {i+1}.</d>"])
        source = "\n".join(sections + ["overall_soundscape:", "Retain quiet room ambience."])
        for measured, expected in ((8.9, True), (1.0, False)):
            with self.subTest(measured=measured):
                native, env = compile_reference_speech(source, 30, [measured] * 8)
                raw = json.dumps(native)
                result, active = PPCSubmittedTakePlan().apply(raw, json.dumps(env), True, True,
                    "自动时长", True, True, group_reference_voices=True)
                self.assertEqual(active, expected)
                if active:
                    takes = json.loads(result)["segments"]
                    self.assertEqual([s["keep_count"] for s in takes], [432] * 4)
                    self.assertEqual([u["voice"] for s in takes for u in s["speaker_units"]], [1, 2] * 4)
                else:
                    self.assertEqual(result, raw)

    def test_authored_ranges_with_reference_voices_at_twenty_second_boundary(self):
        source = """subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.
detailed_description:
[Shot 1] From 00:00.000 to 00:10.000, show the host.
<Subject 2> (S2) says: <d>[English]Would you like tea?</d>
[Shot 2] From 00:10.000 to 00:END, show the guest.
<Subject 1> (S1) says: <d>[English]Yes, please.</d>
overall_soundscape:
Retain quiet room ambience."""
        cases = [
            ("20.000", 2, "false,false,true", [480], [[1, 2, 0]]),
            ("20.042", 2, "false,false,true", [240, 241], [[2, 0, 0], [1, 0, 0]]),
            ("20.000", 3, "false,true,false", [480], [[1, 3, 0]]),
            ("20.042", 3, "false,true,false", [240, 241], [[3, 0, 0], [1, 0, 0]]),
        ]
        for end, host_slot, audio_flags, lengths, routes in cases:
            script = source.replace("END", end).replace("<Audio 2>", f"<Audio {host_slot}>")
            native, env = compile_reference_speech(script, float(end), (3, 3), audio_flags)
            for mode in ("自动时长", "自定义时长"):
                with self.subTest(end=end, mode=mode, host_slot=host_slot):
                    def compile_plan(plan):
                        return PPCSubmittedTakePlan().apply(json.dumps(plan), json.dumps(env),
                            enabled=True, group_authored_cuts=True, duration_mode=mode,
                            emit_authored_windows=True, preserve_spoken_output=True, group_reference_voices=True)
                    result, active = compile_plan(native)
                    self.assertTrue(active)
                    takes = json.loads(result)["segments"]
                    self.assertEqual([take["keep_count"] for take in takes], lengths)
                    self.assertEqual([u["voice"] for take in takes for u in take["speaker_units"]], [host_slot, 1])
                    for take, expected in zip(takes, routes):
                        self.assertEqual(take["original_slots"], [1, 2])
                        physical, _, failed = route_single_speaker(json.dumps({"prompt": take["prompt"]}),
                            json.dumps({"segment": take, "env": env}))
                        self.assertFalse(failed, physical)
                        self.assertEqual([json.loads(physical)[f"route_audio_slot_{i}"] for i in (1, 2, 3)], expected)
                    too_long = deepcopy(native)
                    too_long["segments"][0]["measured_seconds"] = 10.1
                    too_long["segments"][1]["measured_seconds"] = 11.0
                    fallback, grouped = compile_plan(too_long)
                    self.assertFalse(grouped)
                    decoded = json.loads(fallback)
                    diagnostic = decoded.pop("submitted_cut_diagnostic")
                    self.assertEqual(decoded, too_long)
                    self.assertEqual(diagnostic["reason"], "speech_exceeds_authored_window")
                    self.assertEqual([row["shot"] for row in diagnostic["shots"]], [1, 2])
                    self.assertEqual([row["minimum_frames"] for row in diagnostic["shots"]], [243, 264])
                    self.assertIn("本镜时长可设为10.2秒", diagnostic["message"])
                    self.assertIn("本镜时长可设为11秒", diagnostic["message"])

    def test_authored_pace_and_self_directed_speech_keep_group_voice_ownership(self):
        source = """subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.
detailed_description:
[Shot 1] From 00:00.000 to 00:10.000, show the host.
<Subject 2> (S2) speaks in a low voice, pace: natural, with clear articulation: <d>[English]Ready?</d>
[Shot 2] From 00:10.000 to 00:20.000, show the guest.
<Subject 1> (S1) murmurs to herself, pace: natural, with clear articulation: <d>[English]Yes.</d>
overall_soundscape:
Quiet room tone."""
        for ending, lengths in (("20.000", [480]), ("20.042", [240, 241])):
            script = source.replace("20.000", ending)
            native, env = compile_reference_speech(script, float(ending), (3, 3), "false,false,true")
            for mode in ("自动时长", "自定义时长"):
                with self.subTest(mode=mode, ending=ending):
                    result, active = PPCSubmittedTakePlan().apply(json.dumps(native), json.dumps(env),
                        True, True, mode, True, True, group_reference_voices=True)
                    self.assertTrue(active)
                    takes = json.loads(result)["segments"]
                    self.assertEqual([s["keep_count"] for s in takes], lengths)
                    for take in takes:
                        routed, _, error = route_single_speaker(json.dumps({"prompt": take["prompt"]}),
                            json.dumps({"segment": take, "env": env}))
                        self.assertFalse(error, routed)
                        payload = json.loads(routed)
                        units = take["speaker_units"]
                        slots = sorted({u["voice"] for u in units})
                        self.assertEqual([payload[f"route_audio_slot_{i}"] for i in (1, 2, 3)],
                                         slots + [0] * (3 - len(slots)))
                        if len(units) == 2:
                            for unit in units:
                                self.assertIn(GROUPED_VOICE_CUE.format(voice=unit["voice"],
                                              subject=unit["subject"]), payload["prompt"])

                    crossed = deepcopy(native)
                    crossed["segments"][1]["speaker_units"][0]["voice"] = 2
                    raw = json.dumps(crossed)
                    self.assertEqual(PPCSubmittedTakePlan().apply(raw, json.dumps(env), True, True,
                                     mode, True, True, group_reference_voices=True), (raw, False))

    def test_sparse_per_line_audio_matches_only_the_compiled_owner(self):
        source = """subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 3>.
detailed_description:
[Shot 1] From 00:00.000 to 00:10.000, show the host.
<Subject 2> (S2) says with the voice of <Audio 3>: <d>[English]Would you like tea?</d>
[Shot 2] From 00:10.000 to 00:20.000, show the guest.
<Subject 1> (S1) says with the voice of <Audio 1>: <d>[English]Yes, please.</d>
overall_soundscape:
Retain quiet room ambience."""
        plan, env = compile_reference_speech(source, 20, (3, 3), "false,true,false")
        cue = "(S2) says with the voice of <Audio 2>"
        for mode in ("自动时长", "自定义时长"):
            for changed in (False, True):
                native = deepcopy(plan)
                shot = native["segments"][0]
                self.assertIn(cue, shot["prompt"])
                if changed:
                    shot["prompt"] = shot["prompt"].replace(cue, "(S2) says with the voice of <Audio 1>")
                raw = json.dumps(native)
                out, active = PPCSubmittedTakePlan().apply(raw, json.dumps(env), True, True, mode,
                                                          True, True, group_reference_voices=True)
                self.assertEqual(active, not changed)
                if changed:
                    self.assertEqual(out, raw)
                else:
                    take, = json.loads(out)["segments"]
                    self.assertEqual(take["confirmed_group_voice_slots"], [1, 3])
                    self.assertIn(cue + ": <d>[English]Would you like tea?</d>", take["prompt"])

    def test_long_take_rebases_an_action_interval_inside_a_shot(self):
        actions = [
            f"At 00:{start:02}.000,\nThis shot covers 00:{start:02}.000–00:{start+6:02}.000. Show the table."
            for start in (0, 6, 12, 18)
        ]
        actions[2] += " From 00:13.000 to 00:14.000, lift the cup."
        native, env = request(1, actions, 24, "Restaurant.", direction="Hard cuts.")
        for mode in ("自动时长", "自定义时长"):
            packed, active = PPCSubmittedTakePlan().apply(
                json.dumps(native), json.dumps(env), True, True, mode, emit_authored_windows=True)
            self.assertTrue(active)
            first, second = json.loads(packed)["segments"]
            self.assertEqual([first["keep_count"], second["keep_count"]], [288, 288])
            self.assertIn("From 00:01.000 to 00:02.000, lift the cup.", second["prompt"])

    def test_cover_sentence_keeps_final_shot_end_under_automatic_duration(self):
        from ppc_workflow_nodes.auto_duration_timing import build_timing_hints

        actions = ["At 00:00.000,\nThis shot covers 00:00.000–00:03.000. Show the table.",
                   "At 00:03.000,\nThis shot covers 00:03.000–00:06.000. Show the window."]
        native, env = request(1, actions, 30, "Indoor room.", direction="Hard cuts.")
        parsed = build_parser_result(env["parser_input"])
        text, _, failed = _fixed_500050(json.dumps(parsed))
        self.assertFalse(failed, text)
        hints = build_timing_hints(text, json.dumps({"selected_seconds": 30, "duration_mode": "自动时长"}))
        self.assertEqual(hints["prompt_timing_hints"]["authored_total"], 6)
        self.assertEqual(hints["prompt_timing_hints"]["errors"], [])
        self.assertEqual(json.loads(text)["shots"][-1]["body"], parsed["shots"][-1]["body"])
        grouped = authored_cut_plan(native, env, "自动时长")
        self.assertEqual(grouped["output_frames"], 144)
        self.assertEqual(grouped["segments"][0]["local_cut_frames"], [0, 72])
        self.assertIn("Show the window.", grouped["segments"][0]["prompt"])
        self.assertIsNone(authored_cut_plan(native, env, "自定义时长"))
        shot = parsed["shots"][-1]
        shot["body"] = shot["body"].replace("covers 00:03.000", "covers 00:04.000")
        message, _, failed = _fixed_500050(json.dumps(parsed))
        self.assertTrue(failed)
        self.assertIn("conflicting_beat_start", message)

    def test_explicit_silent_ranges_override_native_frame_rounding(self):
        actions = ["From 00:00.000 to 00:03.000, Show the table.",
                   "From 00:03.000 to 00:06.000, Show the window.",
                   "From 00:06.000 to 00:09.000, Return to the table."]
        def plan_for(lines, seconds=9, mode="自动时长"):
            native, env = request(1, lines, seconds, "Indoor room.", direction="Hard cuts.")
            return authored_cut_plan(native, env, mode)
        result = plan_for(actions)
        self.assertEqual(result["segments"][0]["local_cut_frames"], [0, 72, 144])
        self.assertEqual(result["output_frames"], 216)
        multiline = plan_for(["\n" + action for action in actions])
        self.assertEqual(multiline["output_frames"], 216)
        self.assertEqual(multiline["segments"][0]["local_cut_frames"], [0, 72, 144])
        self.assertIsNone(plan_for(actions, 10, "自定义时长"))
        self.assertIsNone(plan_for([actions[0], actions[1].replace("03.000", "03.250"), actions[2]]))
        self.assertIsNone(plan_for([actions[0], "Show the window.", actions[2]]))

    def test_reference_voice_group_keeps_physical_audio_slots_and_authored_dialogue(self):
        source = """subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.
summary:
The host greets a guest.
retention_analysis:
Keep each identity.
detailed_description:
[Shot 1]
<Subject 1> (S1) says: <d>[English]Good morning.</d>
[Shot 2]
<Subject 2> (S2) says in an off-screen voiceover: <d>[English]Please come in.</d>
overall_soundscape:
Retain the ambient sound of the room.
non_diegetic_music:
None.
"""
        native, env = compile_reference_speech(source, 20, (4, 5))

        node = PPCSubmittedTakePlan()
        opts = dict(enabled=True, group_authored_cuts=True, duration_mode="自定义时长",
                    emit_authored_windows=True, preserve_spoken_output=True)
        payload = json.dumps(native)
        self.assertEqual(node.apply(payload, json.dumps(env), **opts), (payload, False))
        opts["group_reference_voices"] = True
        packed, active = node.apply(payload, json.dumps(env), **opts)
        self.assertTrue(active)
        group, = json.loads(packed)["segments"]
        self.assertEqual(group["confirmed_group_voice_slots"], [1, 2])
        self.assertEqual([(u["subject"], u["voice"]) for u in group["speaker_units"]], [("1", 1), ("2", 2)])
        self.assertEqual(group["delivered_frames"], 480)
        self.assertEqual(group["original_slots"], [1, 2])
        self.assertIn("<d>[English]Good morning.</d>", group["prompt"])
        self.assertIn("<d>[English]Please come in.</d>", group["prompt"])
        self.assertIn("Retain the ambient sound of the room.", group["prompt"])
        routed, _, failed = route_single_speaker(
            json.dumps({"prompt": group["prompt"]}), json.dumps({"segment": group, "env": env}))
        self.assertFalse(failed, routed)
        physical = json.loads(routed)
        self.assertEqual([physical[f"route_audio_slot_{i}"] for i in (1, 2, 3)], [1, 2, 0])
        first = GROUPED_VOICE_CUE.format(voice=1, subject="1") + "\n"
        second = GROUPED_VOICE_CUE.format(voice=2, subject="2") + "\n"
        self.assertIn(first + "<Subject 1> (S1) says", physical["prompt"])
        self.assertIn(second + "<Subject 2> (S2) says in an off-screen voiceover", physical["prompt"])
        self.assertEqual(physical["prompt"].replace(first, "").replace(second, ""), group["prompt"])
        replay, _, failed = route_single_speaker(routed, json.dumps({"segment": group, "env": env}))
        self.assertFalse(failed, replay)
        self.assertEqual(json.loads(replay)["prompt"], physical["prompt"])
        inline = group["prompt"].replace("<Subject 1> (S1) says:", "The guest nods. <Subject 1> (S1) says:")
        inline = inline.replace("[English]Good morning.", "[English]Good morning: <Subject 2> (S2).")
        routed_inline, _, failed = route_single_speaker(
            json.dumps({"prompt": inline}), json.dumps({"segment": group, "env": env}))
        self.assertFalse(failed, routed_inline)
        inline_prompt = json.loads(routed_inline)["prompt"]
        self.assertIn(first + "<Subject 1> (S1) says:", inline_prompt)
        self.assertIn(second + "<Subject 2> (S2) says", inline_prompt)
        self.assertEqual(inline_prompt.replace(first, "").replace(second, ""), inline)
        conflicting_turn = group["prompt"].replace("<Subject 1> (S1) says:", "<Subject 2> (S2) says:")
        error, _, failed = route_single_speaker(
            json.dumps({"prompt": conflicting_turn}), json.dumps({"segment": group, "env": env}))
        self.assertTrue(failed)
        self.assertIn("grouped_reference_voice_mismatch", error)
        self.assert_group_reference_guard_repair(source, packed)
        crossed = group["prompt"].replace("<Audio 1>", "<temporary>").replace(
            "<Audio 2>", "<Audio 1>").replace("<temporary>", "<Audio 2>")
        crossed_error, _, failed = route_single_speaker(
            json.dumps({"prompt": crossed}), json.dumps({"segment": group, "env": env}))
        self.assertTrue(failed)
        self.assertIn("grouped_reference_voice_mismatch", crossed_error)
        invalid = deepcopy(native)
        invalid["segments"][1]["speaker_units"][0]["voice"] = 1
        wrong_voice = json.dumps(invalid)
        self.assertEqual(node.apply(wrong_voice, json.dumps(env), **opts), (wrong_voice, False))
        compressed = dict(env, selected_seconds=8)
        self.assertEqual(node.apply(payload, json.dumps(compressed), **opts), (payload, False))
        oversized = dict(env, selected_seconds=20.05)
        self.assertEqual(node.apply(payload, json.dumps(oversized), **opts), (payload, False))

    def assert_group_reference_guard_repair(self, source, packed):
        metadata, _, failed = _fixed_409612("0", packed)
        self.assertFalse(failed, metadata)
        segment = json.loads(metadata)
        self.assertTrue(segment["raw_passthrough"])
        self.assertTrue(segment["protect_group_audio_crop"])
        _, cut = segment["local_cut_frames"]
        count = segment["keep_count"]
        reference = torch.zeros(1, 12, 8, 3)
        reference[:, :, :4] = 1
        images = torch.full((count, 12, 8, 3), .25)
        images[cut:cut + 3] = reference
        audio = {"waveform": torch.zeros(1, 2, count * 32000 // 24), "sample_rate": 32000}
        output, repaired = PPCSpokenReferenceFrameGuard().apply(
            images, metadata, source, 24, decoded_audio=audio,
            decoded_vad=f"{(cut + 10) / 24:.5f}-{(cut + 20) / 24:.5f}", ref_1=reference)
        self.assertEqual(repaired, 3)
        self.assertTrue(torch.equal(output[:cut], images[:cut]))
        self.assertTrue(torch.equal(output[cut + 3:], images[cut + 3:]))

    def test_long_group_remaps_reference_two_to_local_one_only_in_its_take(self):
        source = """subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.
detailed_description:
[Shot 1] At 00:00.000,
<Subject 2> (S2) says: <d>[English]Would you like tea?</d>
[Shot 2] At 00:06.000,
<Subject 2> (S2) says: <d>[English]There's a pot on the table.</d>
[Shot 3] At 00:12.000,
<Subject 1> (S1) says: <d>[English]Yes, please.</d>
[Shot 4] At 00:18.000,
<Subject 1> (S1) says: <d>[English]Thank you.</d>
overall_soundscape:
Retain quiet room ambience.
"""
        longer_source = source.replace("00:06.000", "00:09.000").replace(
            "00:12.000", "00:20.000").replace("00:18.000", "00:29.000")
        for script, seconds, expected in ((source, 26, [[1, 2]]), (longer_source, 44, [[2], [1]])):
            with self.subTest(seconds=seconds):
                authored, envelope = compile_reference_speech(script, seconds, (4, 4, 4, 4))
                packed, active = PPCSubmittedTakePlan().apply(
                    json.dumps(authored), json.dumps(envelope), enabled=True, group_authored_cuts=True,
                    duration_mode="自定义时长", emit_authored_windows=True, preserve_spoken_output=True,
                    group_reference_voices=True, plan_text_only_authored_30=True)
                self.assertTrue(active)
                takes = json.loads(packed)["segments"]
                self.assertEqual([take["delivered_frames"] for take in takes],
                                 [624] if seconds == 26 else [480, 576])
                self.assertEqual([take["confirmed_group_voice_slots"] for take in takes], expected)
                self.assertEqual([unit for take in takes for unit in take["speaker_units"]],
                                 [unit for shot in authored["segments"] for unit in shot["speaker_units"]])
                for take, slots in zip(takes, expected):
                    routed, _, error = route_single_speaker(
                        json.dumps({"prompt": take["prompt"]}), json.dumps({"segment": take, "env": envelope}))
                    self.assertFalse(error, routed)
                    self.assertEqual([json.loads(routed)[f"route_audio_slot_{i}"] for i in (1, 2, 3)],
                                     slots + [0] * (3 - len(slots)))
        native, env = compile_reference_speech(source, 24, (4, 4, 4, 4))
        node = PPCSubmittedTakePlan()
        packed, active = node.apply(json.dumps(native), json.dumps(env), enabled=True,
                                    group_authored_cuts=True, duration_mode="自定义时长",
                                    emit_authored_windows=True, preserve_spoken_output=True,
                                    group_reference_voices=True)
        self.assertTrue(active)
        groups = json.loads(packed)["segments"]
        self.assertEqual([(s["output_start"], s["delivered_frames"], s["local_cut_frames"]) for s in groups],
                         [(0, 288, [0, 144]), (288, 288, [0, 144])])
        for group, original_slot in zip(groups, (2, 1)):
            self.assertEqual(group["confirmed_group_voice_slots"], [original_slot])
            self.assertEqual([unit["voice"] for unit in group["speaker_units"]], [original_slot] * 2)
            self.assertIn("The voice timbre is from <Audio 1>.", group["prompt"])
            self.assertNotIn("<Audio 2>", group["prompt"])
            source_context = json.dumps({"segment": group, "env": env})
            routed, _, failed = route_single_speaker(json.dumps({"prompt": group["prompt"]}), source_context)
            self.assertFalse(failed, routed)
            physical = json.loads(routed)
            self.assertEqual([physical[f"route_audio_slot_{i}"] for i in (1, 2, 3)], [original_slot, 0, 0])
            broken = group["prompt"].replace("<Audio 1>", "<Audio 2>")
            error, _, failed = route_single_speaker(json.dumps({"prompt": broken}), source_context)
            self.assertTrue(failed)
            with self.assertRaisesRegex(ValueError, "台词与参考音频编号不一致"):
                PPCRequireRunnerSuccess().run(error, failed, "7801602")

    def test_long_original_insert_is_planned_as_a_picture_window_with_voice(self):
        bodies = [
            "The host appears in <Picture 4>.",
            "<Picture 3> is the sole image source. Show the original image.\n"
            "The off-screen voiceover says <d>[Chinese]看这里。</d>",
            "A guest arrives in <Picture 4>.",
            "The guest sits in <Picture 4>.",
        ]
        source = (
            "subject_definitions:\n<Picture 3> is the certificate insert source.\n"
            "<Picture 4> is the setting.\ndetailed_description:\n"
            + "\n".join(f"[Shot {i}]\n{body}" for i, body in enumerate(bodies, 1))
            + "\noverall_soundscape:\nQuiet room ambience.\n"
        )
        env = {"source": source, "selected_seconds": 24, "parser_input": json.dumps({"prompt": source}),
               "caption_policy": "",
               "inventory": {"images": [3, 4], "audios": [], "videos": []}}
        segments = [
            {"shot": i, "keep_count": 144, "original_slots": [3, 4],
             "prompt": body.replace("<Picture 3>", "<Picture 1>").replace("<Picture 4>", "<Picture 2>"),
             "source_blocks": [0] if i == 1 else [],
             "speaker_units": [{"subject": "1", "voice": None}] if i == 1 else []}
            for i, body in enumerate(bodies)
        ]
        native = {"schema": "rh-native-plan-v1", "mode": "without_voice", "count": 4,
                  "output_frames": 576, "segments": segments}
        self.assertIsNone(authored_cut_plan(native, env, "自动时长"))
        candidate = authored_cut_plan(native, env, "自动时长", group_authored_inserts=True)
        first, second = candidate["segments"]
        self.assertEqual([first["keep_count"], second["keep_count"]], [288, 288])
        self.assertEqual(first["original_slots"], [4])
        self.assertEqual(second["original_slots"], [4])
        self.assertEqual(first["authored_insert_windows"], [
            {"shot": 1, "start": 144, "end": 288, "slot": 3, "needs_labels": False}])
        self.assertNotIn("authored_insert_windows", second)
        self.assertIn("off-screen voiceover says <d>[Chinese]看这里。</d>", first["prompt"])
        self.assertIn("Quiet room ambience.", first["prompt"])
        self.assertNotIn("certificate", first["prompt"])

        for mode in ("自动时长", "自定义时长"):
            with self.subTest(mode=mode):
                options = dict(enabled=True, group_authored_cuts=True, duration_mode=mode,
                               preserve_spoken_output=True, group_authored_inserts=True)
                node = PPCSubmittedTakePlan()
                payload = json.dumps(native)
                self.assertEqual(node.apply(payload, json.dumps(env), **options), (payload, False))
                result, active = node.apply(
                    payload, json.dumps(env), emit_authored_windows=True, **options)
                self.assertTrue(active)
                groups = json.loads(result)["segments"]
                self.assertEqual([(s["output_start"], s["delivered_frames"]) for s in groups],
                                 [(0, 288), (288, 288)])
                self.assertTrue(all(s["model_frames"] >= s["delivered_frames"] for s in groups))
                self.assertFalse(any(s.get("preserve_native_spoken_output") for s in groups))
                spoken = groups[0]
                self.assertTrue(spoken["protect_group_audio_crop"])
                self.assertNotIn("protect_group_audio_crop", groups[1])
                self.assertFalse(_fixed_500116(json.dumps(
                    {"crop_none": True, "env": env, "segment": spoken}))[2])
                measure = json.dumps([288, 12, 32000])
                metadata = json.dumps(spoken)
                self.assertFalse(_fixed_414013(measure, metadata, "0.30-3.21,6.20-11.93")[2])
                tail_failure = _fixed_414013(measure, metadata, "6.20-12.03")
                self.assertTrue(tail_failure[2])
                with self.assertRaisesRegex(ValueError, "台词可能延续到裁切点"):
                    PPCRequireRunnerSuccess().run(tail_failure[0], True, "414013")
                self.assertTrue(_fixed_414013(measure, metadata, "")[2])
                self.assertTrue(_fixed_414013(json.dumps([287, 287 / 24, 32000]),
                                              metadata, "6.20-11.80")[2])

        shared_source = source.replace(bodies[0], "<Picture 3> is also held in the live scene.")
        shared_env = dict(env, source=shared_source, parser_input=json.dumps({"prompt": shared_source}))
        native["segments"][0]["prompt"] = "<Picture 1> is also held in the live scene."
        self.assertIsNone(authored_cut_plan(native, shared_env, "自动时长", group_authored_inserts=True))

    def test_spoken_auto_keeps_full_native_and_fixed_uses_existing_timing(self):
        plan,env=request(4,["She lifts the cup. <Subject 1> (S1) speaks: <d>[Chinese]茶已经泡好了。</d>",
                            "She nods. <Subject 1> (S1) speaks: <d>[Chinese]请慢慢喝。</d>"],12,"Park","A film.")
        src=json.dumps(plan)
        n=PPCSubmittedTakePlan()
        packed,on=n.apply(src,json.dumps(env),True,True,"自动时长",True,True)
        self.assertTrue(on)
        group=json.loads(packed)["segments"][0]
        self.assertTrue(group["preserve_native_spoken_output"])
        self.assertEqual(group["delivered_frames"],group["model_frames"])
        self.assertGreater(group["delivered_frames"],group["keep_count"])
        default_result, active = n.apply(src, json.dumps(env), True, True, "自动时长", True)
        self.assertTrue(active)
        default_group = json.loads(default_result)["segments"][0]
        self.assertNotIn("preserve_native_spoken_output", default_group)
        self.assertEqual(default_group["delivered_frames"], default_group["keep_count"])
        self.assertEqual(n.apply(src,json.dumps(env),True,True,"自定义时长",True,True),(src,False))

    def test_native_spoken_material_uses_authored_delivery_clock_with_proven_budget(self):
        actions = [
            "The host opens a bag. <Subject 1> (S1) speaks: <d>[Chinese]你看这边。</d>",
            "She turns the bag. <Subject 1> (S1) speaks: <d>[Chinese]这个也能用。</d>",
            "She raises an item. <Subject 1> (S1) speaks: <d>[Chinese]里面是这个。</d>",
            "She sets it down. <Subject 1> (S1) speaks: <d>[Chinese]谢谢你。</d>",
        ]
        for length, shot_actions in ((20, actions[:2]), (24, actions)):
            for mode in ("自动时长", "自定义时长"):
                with self.subTest(length=length, mode=mode):
                    native, env = request(4, shot_actions, length, "Studio", "A film.")
                    native["output_frames"] = length * 24
                    native["duration_estimate"] = {
                        "budget_sufficient": True,
                        "windows": [
                            {"shot": s["shot"], "source_blocks": s["source_blocks"],
                             "rows": [{"source_block": block, "start": 0.25, "speech_seconds": 2}
                                      for block in s["source_blocks"]]}
                            for s in native["segments"]
                        ],
                    }
                    options = dict(enabled=True, group_authored_cuts=True, duration_mode=mode,
                                   emit_authored_windows=True, preserve_spoken_output=True,
                                   protect_native_speech_clock=True)
                    out, active = PPCSubmittedTakePlan().apply(json.dumps(native), json.dumps(env), **options)
                    self.assertTrue(active)
                    groups = json.loads(out)["segments"]
                    self.assertEqual(len(groups), 1 if length == 20 else 2)
                    head = 0
                    for group in groups:
                        self.assertTrue(group["native_speech_clock_verified"])
                        self.assertEqual(group["output_start"], head)
                        self.assertEqual(group["delivered_frames"], group["keep_count"])
                        self.assertTrue(group["protect_group_audio_crop"])
                        head += group["delivered_frames"]
                    self.assertEqual(head, length * 24)

                    estimates = native["duration_estimate"]["windows"]
                    estimates[0]["rows"][0]["speech_seconds"] = 20
                    unverified = json.dumps(native)
                    fallback, grouped = PPCSubmittedTakePlan().apply(unverified, json.dumps(env), **options)
                    self.assertFalse(grouped)
                    result = json.loads(fallback)
                    diagnostic = result.pop("submitted_cut_diagnostic")
                    self.assertEqual(result, native)
                    self.assertEqual(diagnostic["reason"], "native_speech_clock_overrun")
                    self.assertEqual([row["shot"] for row in diagnostic["overlong_shots"]], [1])
                    self.assertIn("第1镜的台词超过原定时窗", diagnostic["message"])
                    estimates[0]["rows"][0]["start"] = None
                    unverified = json.dumps(native)
                    self.assertEqual(PPCSubmittedTakePlan().apply(unverified, json.dumps(env), **options),
                                     (unverified, False))

    def test_group_clock_and_voice_responsibility_follow_each_source_shot(self):
        actions = ["The on-camera presenter says <d>Start now.</d>",
                   "The off-screen narrator says <d>Keep going.</d>"]
        windows = []
        shots = []
        for index, (start, end) in enumerate(((0, 96), (96, 240))):
            source_block = 10 + index
            metadata = {"shot": 3 + index, "source_blocks": [source_block],
                        "action_provenance": [{"source_block": source_block,
                                               "original_action": actions[index]}]}
            windows.append({"start": start, "end": end, "metadata": metadata})
            shots.append({"shot": metadata["shot"], "source_blocks": [source_block], "planned_seconds": 2,
                          "rows": [{"source_block": source_block, "start": 0.5,
                                    "pause_before": 0.2, "action_start": 0.25}]})
        group = {"submitted_authored_cut_group": True, "authored_shot_windows": windows,
                 "keep_count": 240, "model_frames": 243, "local_cut_frames": [0, 96],
                 "prompt": "detailed_description:\n[Shot 1] At 00:00.000, " + actions[0]
                 + "\n[Shot 2] At 00:04.000, " + actions[1] + "\noverall_soundscape:\nQuiet."}
        document = json.dumps({"mode": "without_voice", "duration_estimate": {
            "budget_sufficient": True, "shots": shots}})
        self.assertEqual(build_duration_projection(json.dumps(group), document), group)
        resolved = build_clip_timing(json.dumps(group), document)
        event, = resolved["native_voice_entry"]["events"]
        second = windows[1]
        self.assertEqual(event["source_block"], shots[1]["source_blocks"][0])
        self.assertAlmostEqual(event["onset"], (second["start"] + (second["end"] - second["start"]) / 4) / 24)
        self.assertAlmostEqual(event["deadline"], second["end"] / 24)
        self.assertIn("<d>Start now.</d>", resolved["prompt"])
        self.assertIn("<d>Keep going.</d>", resolved["prompt"])
        self.assertEqual(resolved["model_frames"], group["model_frames"])
        unresolved = deepcopy(group)
        unresolved["authored_shot_windows"][1]["end"] -= 1
        self.assertEqual(build_clip_timing(json.dumps(unresolved), document), unresolved)

    def test_native_on_camera_orders_action_and_silence_even_when_auto_budget_is_unresolved(self):
        actions = [
            "She lifts the food, takes a bite and stops chewing. She holds up the cut surface.",
            "Silent hold for 10 seconds before speaking again.\nShe takes another small bite.",
        ]
        tags = ["<d>[Chinese]请看这里。</d>", "<d>[Chinese]这就做好了！</d>"]
        segment = {
            "shot": 0, "segment_index": 0, "source_blocks": [0, 1],
            "model_frames": 311, "keep_count": 300,
            "prompt": "detailed_description:\n" + "\n".join(
                action + "\n<Subject 1> (S1) speaks on camera: " + tag
                for action, tag in zip(actions, tags)
            ) + "\noverall_soundscape:\nRoom tone.",
            "action_provenance": [
                {"source_block": i, "original_action": action, "raw_dialogue": tag}
                for i, (action, tag) in enumerate(zip(actions, tags))
            ],
        }
        plan = {"mode": "without_voice", "duration_estimate": {"budget_sufficient": False}}
        self.assertEqual(build_clip_timing(json.dumps(segment), json.dumps(plan)), segment)
        from ppc_workflow_nodes.auto_duration_nodes import PPCClipTimingAssembly
        assembler = PPCClipTimingAssembly()
        text, _, failed = assembler.run(json.dumps(segment), json.dumps(plan), preserve_on_camera_order=True)
        self.assertFalse(failed, text)
        result = json.loads(text)
        self.assertEqual(re.findall(r"<d>.*?</d>", result["prompt"]), tags)
        self.assertIn("finish the actions that precede this line", result["prompt"])
        self.assertIn("10 seconds without speech after the preceding assigned line ends", result["prompt"])
        self.assertEqual(result["native_on_camera_order"], {
            "events": [{"source_block": 0, "silence_seconds": None}, {"source_block": 1, "silence_seconds": 10}],
            "frame_budget_unchanged": True,
        })
        self.assertEqual((result["model_frames"], result["keep_count"]), (311, 300))

    def test_native_on_camera_cue_does_not_reorder_concurrent_or_unmatched_dialogue(self):
        tag = "<d>[Chinese]开始。</d>"
        plan = json.dumps({"mode": "without_voice", "duration_estimate": {"budget_sufficient": False}})
        cases = [
            ("At the start of this line she finishes lifting her cup.", tag),
            ("She stops walking and then speaks.", "<d>[Chinese]不同的原句。</d>"),
            ("Do not pause for 10 seconds before speaking again.", tag),
            ("Do not stop walking before speaking.", tag),
        ]
        for action, authored_tag in cases:
            with self.subTest(action=action):
                segment = {
                    "source_blocks": [0], "prompt": f"detailed_description:\n{action} {tag}\noverall_soundscape:\nQuiet.",
                    "action_provenance": [{"source_block": 0, "original_action": action, "raw_dialogue": authored_tag}],
                }
                result = build_clip_timing(json.dumps(segment), plan, preserve_on_camera_order=True)
                self.assertEqual(result, segment)

    def test_ratio_and_clock(self):
        beat = "Beat 1 — 00:00.000–00:02.375: Keep the wrapper still."
        self.assertEqual([m[0] for m in CLOCK.finditer(beat)], ["00:00.000", "00:02.375"])
        self.assertIsNone(CLOCK.search("12:34:56.789"))
        self.assertEqual([m[0] for m in CLOCK.finditer("vertical 9:16; at 09:16–09:20; at 0:03.5")],
                         ["09:16","09:20","0:03.5"])
        self.assertEqual(CLOCK.findall("Render at 9:16. Also support 16:10. Fade by 0:03."),[("0","03")])

    def test_continuous_take_preserves_framing_and_rebases_action(self):
        p,e=request(4,["Keep vertical 9:16 framing. By 0:03 the kite rises.",
                       "Hold the kite in view."],10,"Park")
        result,active=PPCSubmittedTakePlan().apply(json.dumps(p),json.dumps(e),True)
        self.assertTrue(active)
        prompt=json.loads(result)["segments"][0]["prompt"]
        self.assertIn("vertical 9:16 framing",prompt)
        self.assertIn("By 00:03.000 the kite rises",prompt)

    def test_unmarked_cut_times_take_current_native_clock(self):
        p,e=request(4,["A kite lifts.","It passes the tree."],10,"Park","A film.")
        raw=json.dumps(p)
        node=PPCSubmittedTakePlan()
        out,active=node.apply(raw,json.dumps(e),True,True,"自定义时长")
        self.assertTrue(active)
        group=json.loads(out)["segments"][0]
        self.assertEqual(group["keep_count"],240)
        self.assertEqual(group["local_cut_frames"][1],round(240*p["segments"][0]["keep_count"]/p["output_frames"]))
        self.assertEqual(node.apply(raw,json.dumps(e),True),(raw,False))
        missing=dict(e,inventory=dict(e["inventory"],audios=[2]))
        self.assertEqual(node.apply(raw,json.dumps(missing),True,True,"自定义时长"),(raw,False))

    def test_delivery_windows_are_opt_in_and_preserve_native_metadata(self):
        plan, envelope = request(4, ["A kite lifts.", "It passes the tree."], 10, "Park", "A film.")
        args = json.dumps(plan), json.dumps(envelope), True, True, "自定义时长"
        node = PPCSubmittedTakePlan()
        legacy, active = node.apply(*args)
        self.assertTrue(active)
        self.assertNotIn("authored_shot_windows", json.loads(legacy)["segments"][0])
        extended, active = node.apply(*args, emit_authored_windows=True)
        self.assertTrue(active)
        group = json.loads(extended)["segments"][0]
        windows = group.pop("authored_shot_windows")
        self.assertEqual(group, json.loads(legacy)["segments"][0])
        self.assertEqual([window["metadata"] for window in windows], plan["segments"])
        edges = group["local_cut_frames"] + [group["keep_count"]]
        self.assertEqual([(w["start"], w["end"]) for w in windows], list(zip(edges, edges[1:])))

    def test_changed_compiled_body_cannot_match_current_submission(self):
        plan,env=request(4,["A kite lifts.","It passes the tree."],10,"Park","A film.")
        plan["segments"][1]["prompt"]=plan["segments"][1]["prompt"].replace("the tree","an unrelated gate")
        raw=json.dumps(plan)
        self.assertEqual(PPCSubmittedTakePlan().apply(raw,json.dumps(env),True,True,"自定义时长"),(raw,False))

    def test_silent_reference_isolation_keeps_global_timed_sound_in_one_take(self):
        actions = [
            "At 00:00.000, <Subject 1> (S1) says: <d>[Chinese]先看。</d>",
            "At 00:04.000, Use <Picture 1>. No person is visible. Hold for 2 seconds.",
            "At 00:06.000, <Subject 1> (S1) says: <d>[Chinese]继续。</d>",
        ]
        for direction, expected_shots in (
            ("Hard cuts.", [[0], [1], [2]]),
            ("Hard cuts. At 00:05.000 a chime plays.", [[0, 1, 2]]),
        ):
            with self.subTest(direction=direction):
                native, env = request(1, actions, 10, "Store", direction)
                native["segments"][1]["authored_visual_delivery_frames"] = 48
                native["duration_estimate"] = {"budget_sufficient": True, "windows": [
                    {"shot": s["shot"], "source_blocks": s["source_blocks"],
                     "rows": [{"source_block": b, "start": 0, "speech_seconds": 1}
                              for b in s["source_blocks"]]}
                    for s in native["segments"]
                ]}
                plan = authored_cut_plan(native, env, "自定义时长", protect_native_speech_clock=True,
                                         isolate_silent_shot_references=True)
                segments = plan["segments"]
                self.assertEqual([s["authored_shot_indices"] for s in segments], expected_shots)
                if len(segments) == 1:
                    self.assertNotIn("isolated_silent_reference_slot", segments[0])
                    self.assertIn("At 00:05.000 a chime plays.", segments[0]["prompt"])
                else:
                    self.assertEqual(segments[1]["isolated_silent_reference_slot"], 1)

    def test_consumed_silent_hold_requires_the_confirmed_frames_and_exact_scene(self):
        hold = "本镜无对白，停留 2 秒。"
        actions = [
            "The host opens a box. <Subject 1> (S1) says: <d>[Chinese]先看。</d>",
            hold + "\nUse <Picture 1>. No person is visible.",
            "She points inside. <Subject 1> (S1) says: <d>[Chinese]继续。</d>",
        ]
        native, env = request(1, actions, 14, "Room.", "Hard cuts.")
        segments = native["segments"]
        for segment, start, keep, sample in zip(segments, (0, 144, 192), (144, 48, 144), (158, 56, 158)):
            segment.update(output_start=start, keep_count=keep, model_frames=sample)
        native.update(output_frames=336, actual_seconds=14)
        native["duration_estimate"] = {"budget_sufficient": True, "windows": [
            {"shot": s["shot"], "source_blocks": s["source_blocks"],
             "rows": [{"source_block": b, "start": 0, "speech_seconds": 1} for b in s["source_blocks"]]}
            for s in segments
        ]}
        silent = segments[1]
        silent["authored_visual_delivery_frames"] = 48
        silent["prompt"] = silent["prompt"].replace(hold, "Hold the described action without speech.", 1)
        options = {"protect_native_speech_clock": True, "isolate_silent_shot_references": True}
        result = authored_cut_plan(native, env, "自动时长", **options)
        self.assertEqual([(s["authored_shot_indices"], s["keep_count"]) for s in result["segments"]],
                         [([0], 144), ([1], 48), ([2], 144)])
        self.assertEqual(result["segments"][1]["isolated_silent_reference_slot"], 1)

        incorrect_frames = deepcopy(native)
        incorrect_frames["segments"][1]["authored_visual_delivery_frames"] = 47
        self.assertIsNone(authored_cut_plan(incorrect_frames, env, "自动时长", **options))
        silent["prompt"] = silent["prompt"].replace("No person is visible.", "A person is visible.")
        self.assertIsNone(authored_cut_plan(native, env, "自动时长", **options))

    def test_consumed_native_carry_marker_still_requires_exact_spoken_text(self):
        actions = [
            "The host opens a box. <Subject 1> (S1) says: <d>[Chinese]先看，<scenetrans></d>",
            "She points inside. <Subject 1> (S1) says: <d>[Chinese]<scenetrans>这里。</d>",
        ]
        native, env = request(1, actions, 12, "Store", "A film.")
        native["duration_estimate"] = {"budget_sufficient": True, "windows": [
            {"shot": s["shot"], "source_blocks": s["source_blocks"],
             "rows": [{"source_block": b, "start": 0, "speech_seconds": 1} for b in s["source_blocks"]]}
            for s in native["segments"]
        ]}
        for s in native["segments"]:
            s["prompt"] = s["prompt"].replace("<scenetrans>", "")
        options = {"protect_native_speech_clock": True}
        grouped = authored_cut_plan(native, env, "自定义时长", **options)
        self.assertIsNotNone(grouped)
        prompt = grouped["segments"][0]["prompt"]
        self.assertNotIn("<scenetrans>", prompt)
        self.assertIn("<d>[Chinese]先看，</d>", prompt)
        self.assertIn("<d>[Chinese]这里。</d>", prompt)
        native["segments"][1]["prompt"] = native["segments"][1]["prompt"].replace("这里。", "那里。")
        self.assertIsNone(authored_cut_plan(native, env, "自定义时长", **options))

    def test_explicit_one_take_unchanged(self):
        p,e=request(4,["A kite lifts.","It passes the tree."],10,"Park")
        args=json.dumps(p),json.dumps(e); node=PPCSubmittedTakePlan()
        self.assertEqual(node.apply(*args, True, False, "自定义时长"),
                         node.apply(*args, True, True, "自定义时长"))

    def test_authored_continuous_dialogue_keeps_both_shots_inside_one_render(self):
        source = """subject_definitions:
<Subject 1> (S1): The guest from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The host from <Picture 2>. The voice timbre is from <Audio 2>.
detailed_description:
[Shot 1] At 00:00.000,
<Subject 1> (S1) says: <d>[Chinese]欢迎光临。</d>
[Shot 2] At 00:10.000,
<Subject 2> (S2) says: <d>[Chinese]白酒有四种香型，一两、二两都能现打，<scenetrans></d>
[Shot 3] At 00:12.000,
<Subject 2> (S2) says: <d>[Chinese]<scenetrans>不用整瓶开，想喝多少打多少。</d>
overall_soundscape:
Retain the ambient sound.
"""
        native, env = compile_reference_speech(source, 24, (3, 1, 3))
        cut_plan = authored_cut_plan(native, env, "自定义时长", group_reference_voices=True)
        self.assertIsNotNone(cut_plan)
        first, second = cut_plan["segments"]
        self.assertEqual((first["keep_count"], second["keep_count"]), (240, 336))
        self.assertEqual(second["local_cut_frames"], [0, 48])
        self.assertIn("都能现打，<scenetrans></d>", second["prompt"])
        self.assertIn("<scenetrans>不用整瓶开", second["prompt"])

        short = (source.replace("At 00:00.000,", "From 00:00.000 to 00:08.000,")
                 .replace("At 00:10.000,", "From 00:08.000 to 00:10.000,")
                 .replace("At 00:12.000,", "From 00:10.000 to 00:20.042,"))
        native, env = compile_reference_speech(short, 20.042, (7, 1, 9))
        for mode in ("自动时长", "自定义时长"):
            diagnostic = {}
            self.assertIsNone(authored_cut_plan(native, env, mode, group_reference_voices=True,
                                                diagnostics=diagnostic))
            self.assertEqual(diagnostic["reason"], "dialogue_crosses_cut")
            self.assertIn("第2镜到第3镜", diagnostic["message"])
            self.assertNotIn("suggested_cut", diagnostic)

    def test_late_infeasible_cut_and_twenty_second_boundary(self):
        self.assertEqual(natural_blocks([0,239,481], authored_clock=True), (1,2))
        self.assertFalse(natural_blocks([0,239,481], {1}, authored_clock=True))
        self.assertFalse(natural_blocks([0,239,481]))
        self.assertFalse(natural_blocks([0,238,481], authored_clock=True))
        self.assertEqual(natural_blocks([0,239,240,481], authored_clock=True), (2,3))
        self.assertEqual(natural_blocks([0,100,480]),(2,))
        self.assertFalse(natural_blocks([0,45,481]))
        self.assertEqual(natural_blocks([0,240,481]),(1,2))
        self.assertEqual(natural_blocks([0,240,288,576]),(2,3))
        self.assertEqual(natural_blocks([0,240,288,576], {2}),(1,3))
        self.assertFalse(natural_blocks([0,240,481], {1}))

    def test_cut_diagnostic_prefers_the_fewest_dialogue_conflicts(self):
        bounds = [0, 240, 270, 310, 410, 510, 550, 620, 720, 900]
        blocked = {1, 2, 3, 7}
        self.assertEqual(natural_blocks(bounds, authored_clock=True), (3, 7, 9))
        self.assertEqual(natural_blocks(bounds, blocked, authored_clock=True), ())
        repair = natural_blocks(bounds, blocked, authored_clock=True, explain_conflicts=True)
        required_edits = set(repair) & blocked
        self.assertEqual(len(required_edits), 1)
        self.assertEqual(natural_blocks(bounds, blocked - required_edits, authored_clock=True), repair)
