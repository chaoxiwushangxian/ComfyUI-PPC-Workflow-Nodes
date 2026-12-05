import json
import unittest

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS
from ppc_workflow_nodes.adapter import build_adapter_result
from ppc_workflow_nodes.fixed_text_nodes import _fixed_414013, _fixed_500045, _fixed_762001
from ppc_workflow_nodes.fixed_text_nodes import _fixed_762009, _fixed_7801685
from ppc_workflow_nodes.minimum_delivery import SPOKEN_DEFAULT_PACING
from yunlu_nodes.submitted_take_plan import PPCSubmittedTakePlan


class TerminalMinimumDeliveryTest(unittest.TestCase):
    def test_long_opening_keeps_full_shot_body_and_only_repeats_complete_sentence(self):
        first = "Both speakers remain in frame."
        long_pose = "Her right hand rests on the wooden desk beside the book. ".replace(".", ",") * 10
        for opening, expected in ((first + " " + long_pose, first),
                                  (long_pose, "the current authored shot.")):
            prompt = "detailed_description:\n[Shot 1] " + opening + "<d>Hello.</d>\noverall_soundscape:\nRoom tone."
            segment = dict(prompt=prompt, model_frames=243)
            timing = dict(enabled=False, head_trim=dict(enabled=True, prefix_frames=24, prefix_seconds=1.0,
                          delivered_frames=243, delivered_seconds=243/24, render_frames=277))
            setup, _, failed = _fixed_762009(json.dumps(segment), json.dumps(timing))
            self.assertFalse(failed, setup)
            compiled, _, failed = _fixed_7801685(setup)
            self.assertFalse(failed, compiled)
            result = json.loads(compiled)
            self.assertIn("as described here: " + expected + " No other view", result["head_trim"]["render_setup"])
            self.assertIn(opening + "<d>Hello.</d>", result["prompt"])

    def test_short_spoken_delivery_excludes_reference_preroll_and_grid(self):
        segment = dict(segment_index=0, model_frames=39, keep_count=39, keep_start=0,
                       prompt="detailed_description:\n[Shot 1] She says <d>Hello.</d>\noverall_soundscape:\nRoom tone.", original_slots=[1], text="Hello.",
                       speaker_units=[{"subject": "1", "voice": 1}])
        plan = dict(schema="rh-native-plan-v1", mode="with_voice", segments=[segment])
        segment["prompt"] = segment["prompt"].replace("\noverall_soundscape:", "\n" + SPOKEN_DEFAULT_PACING + "\noverall_soundscape:")
        pad = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        padded = json.loads(pad(json.dumps(plan), minimum_seconds=4)[0])["segments"][0]
        crop_text, _, failed = _fixed_762001(json.dumps(padded), "{}")
        self.assertFalse(failed, crop_text)
        crop = json.loads(crop_text)
        self.assertEqual(crop["crop_start_frames"], 24)
        self.assertEqual(crop["head_trim"]["render_frames"], 141)
        self.assertEqual(crop["delivered_frames"], 96)
        self.assertEqual(crop["head_trim"]["delivered_frames"], 96)
        setup, _, failed = _fixed_762009(json.dumps(padded), crop_text)
        self.assertFalse(failed, setup)
        compiled, _, failed = _fixed_7801685(setup)
        self.assertFalse(failed, compiled)
        prompt = json.loads(compiled)["prompt"]
        self.assertIn("dialogue ends by 00:02.625", prompt)
        self.assertIn("ending by 00:02.625", prompt)
        self.assertNotIn("numeric speaking deadlines are advisory", prompt)
        self.assertIn("preserving authored silent holds and emotional pauses.", prompt)
        self.assertNotIn("She says", json.loads(compiled)["head_trim"]["render_setup"])
        self.assertEqual(prompt.count("She says"), 1)
        self.assertIn("<d>Hello.</d>", prompt)

    def test_full_four_seconds_of_speech_keeps_actions_out_of_the_preroll(self):
        action = "She looks up, speaks, then closes her lips."
        segment = dict(segment_index=0, model_frames=107, keep_count=96, keep_start=0,
                       original_slots=[1], text="Hello.", speaker_units=[{"subject": "1", "voice": 1}],
                       terminal_padded_voice_frames=96, terminal_voice_content_end_frame=96,
                       prompt=f"detailed_description:\n[Shot 1] {action} <d>Hello.</d>\noverall_soundscape:\nRoom tone.")
        encoded = json.dumps(segment)
        crop, _, failed = _fixed_762001(encoded, "{}")
        self.assertFalse(failed, crop)
        setup, _, failed = _fixed_762009(encoded, crop)
        self.assertFalse(failed, setup)
        compiled, _, failed = _fixed_7801685(setup)
        self.assertFalse(failed, compiled)
        result = json.loads(compiled)
        self.assertEqual(result["prompt"].count(action), 1)
        self.assertEqual(result["prompt"].count("<d>Hello.</d>"), 1)
        self.assertNotIn(action, result["head_trim"]["render_setup"])
        self.assertIn("dialogue ends by 00:05.000", result["head_trim"]["render_setup"])
        self.assertNotIn("through the delivered tail", result["head_trim"]["render_setup"])
        segment["terminal_voice_content_end_frame"] = 26
        setup, _, failed = _fixed_762009(json.dumps(segment), crop)
        self.assertFalse(failed, setup)
        compiled, _, failed = _fixed_7801685(setup)
        self.assertFalse(failed, compiled)
        result = json.loads(compiled)
        self.assertIn("00:02.083 to 00:05.000", result["head_trim"]["render_setup"])
        self.assertEqual(result["prompt"].count("<d>Hello.</d>"), 1)

    def test_padded_voice_ends_after_measured_window_before_grid_surplus(self):
        shot = dict(segment_index=0, model_frames=56, keep_count=56, keep_start=0,
                    prompt="[Shot 1] <d>Hello.</d>\noverall_soundscape:\nRoom tone.",
                    original_slots=[1], text="Hello.", source_blocks=[0],
                    speaker_units=[{"subject": "1", "voice": 1}])
        pad = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        for seconds, expected in ((2.0, 48), (2.005, 49), (1.0, 56), (None, 56)):
            with self.subTest(seconds=seconds):
                plan = {"schema": "rh-native-plan-v1", "mode": "with_voice",
                        "segments": [dict(shot, measured_seconds=seconds)]}
                result = json.loads(pad(json.dumps(plan), minimum_seconds=4)[0])
                padded, = result["segments"]
                self.assertEqual(padded["terminal_voice_content_end_frame"], expected)
                self.assertEqual(padded["keep_count"], 96)
                self.assertIn("<d>Hello.</d>", padded["prompt"])

    def test_four_second_silent_custom_removes_only_model_grid_surplus(self):
        flags = "false,true,true,true,true,true,true,true,true|false,true,true|true,true,true|4"
        env = build_adapter_result("No speech.\nUse <Audio 1> as background music.", flags)
        native, _, failed = _fixed_500045(json.dumps(env))
        self.assertFalse(failed, native)
        planned, _ = PPCSubmittedTakePlan().apply(
            native, json.dumps(env), enabled=True, duration_mode="自定义时长", unclamped_custom_seconds=4)
        result, = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run(planned, minimum_seconds=4)
        segment, = json.loads(result)["segments"]
        self.assertEqual(segment["keep_count"], 96)
        crop, _, failed = _fixed_762001(json.dumps(segment), "{}")
        self.assertFalse(failed, crop)
        self.assertEqual(json.loads(crop)["delivered_seconds"], 4.0)

    def test_four_second_policy_through_custom_input_and_both_delivery_routes(self):
        clamp = NODE_CLASS_MAPPINGS["PPCTerminalCustomMinimumDuration"]().run
        pad = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        check = NODE_CLASS_MAPPINGS["PPCTerminalDeliveryFloorCheck"]().run
        for mode, selected in (("自动时长", 2.5), ("自定义时长", 4.0)):
            self.assertEqual(clamp(2.5, mode, minimum_seconds=4), (selected,))
            self.assertEqual(clamp(4, mode, minimum_seconds=4), (4,))
        for frames in (39, 95, 96, 97, 120):
            for mode, text in (("with_voice", "我不知道啊！"), ("without_voice", "")):
                segment = dict(keep_count=frames, model_frames=frames, keep_start=0,
                               prompt=text + "\noverall_soundscape:\nRoom tone.", text=text)
                request = json.dumps(dict(schema="rh-native-plan-v1", mode=mode, segments=[segment]))
                output, = pad(request, minimum_seconds=4)
                if frames >= 96:
                    self.assertEqual(output, request)
                    continue
                result = json.loads(output)
                self.assertEqual(result["output_frames"], 96)
                self.assertEqual(result["segments"][0]["text"], text)
                self.assertIn("closed. Add no speech.", result["segments"][0]["prompt"])
                self.assertEqual(check(96, minimum_seconds=4), (96,))
        with self.assertRaisesRegex(ValueError, "未达到 4 秒"):
            check(95, minimum_seconds=4)

    def test_only_short_custom_values_are_raised(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalCustomMinimumDuration"]().run
        self.assertEqual(run(4.0, "自定义时长"), (5.0,))
        self.assertEqual(run(4.0, "自动时长"), (4.0,))
        self.assertEqual(run(8.0, "自定义时长"), (8.0,))

    def test_only_the_last_shot_is_extended_in_both_routes(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        shot = {"keep_count": 38, "keep_start": 0, "model_frames": 39,
                "prompt": "<d>你好。</d>\noverall_soundscape:\nKeep the wind.",
                "output_start": 38, "text": "你好。"}
        first = dict(shot, output_start=0, prompt="First shot")
        for mode in ("with_voice", "without_voice"):
            with self.subTest(mode=mode):
                plan = {"schema": "rh-native-plan-v1", "mode": mode, "segments": [first, shot]}
                fixed = json.loads(run(json.dumps(plan))[0])
                self.assertEqual(fixed["segments"][0], first)
                self.assertEqual(fixed["output_frames"], 120)
                self.assertEqual(fixed["actual_seconds"], 5)
                last = fixed["segments"][1]
                self.assertEqual((last["output_start"], last["keep_count"], last["text"]), (38, 82, "你好。"))
                self.assertGreaterEqual(last["model_frames"], 82)
                self.assertEqual(last["model_frames"] % 17, 5)
                self.assertEqual(last["prompt"].count("<d>你好。</d>"), 1)
                self.assertIn("closed. Add no speech.", last["prompt"])
                self.assertTrue(last["prompt"].endswith("Keep the wind."))
                encoded = json.dumps(fixed)
                self.assertEqual(run(encoded), (encoded,))

    def test_four_second_padding_waits_for_the_last_spoken_syllable_across_segments(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        first = dict(keep_count=39, keep_start=0, model_frames=39, output_start=0,
                     prompt="<d>Is it raining?</d>", speaker_units=[{"subject": "1", "voice": 1}])
        last = dict(first, output_start=39, speaker_units=[{"subject": "2", "voice": 2}],
                    prompt="<d>It just stopped.</d>\noverall_soundscape:\nKeep the rain.")
        plan = dict(schema="rh-native-plan-v1", mode="with_voice", segments=[first, last])
        padded = json.loads(run(json.dumps(plan), minimum_seconds=4)[0])
        self.assertEqual(padded["segments"][0], first)
        self.assertEqual(padded["output_frames"], 96)
        closing = padded["segments"][1]
        self.assertEqual((closing["output_start"], closing["keep_count"]), (39, 57))
        self.assertEqual(closing["speaker_units"], last["speaker_units"])
        self.assertIn("After the final assigned syllable", closing["prompt"])
        self.assertEqual(closing["prompt"].count("<d>It just stopped.</d>"), 1)
        self.assertTrue(closing["prompt"].endswith("Keep the rain."))

        last["speaker_units"] = []
        silent = json.loads(run(json.dumps(plan), minimum_seconds=4)[0])["segments"][1]
        self.assertIn("From 1.625s", silent["prompt"])

    def test_short_delivery_is_blocked(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalDeliveryFloorCheck"]().run
        with self.assertRaisesRegex(ValueError, "未达到 5 秒"):
            run(119)
        self.assertEqual(run(120), (120,))

    def test_raw_single_shot_padding_uses_proven_content_clock(self):
        clamp = NODE_CLASS_MAPPINGS["PPCTerminalCustomMinimumDuration"]().run
        pad = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        body = "She opens a parcel. Use <Audio 1> only as background music."
        cases = (
            ("总时长：4秒。\n" + body, "4.000"),
            ("Total duration: 4 seconds.\n" + body, "4.000"),
            ("She opens a parcel during the first four seconds. She remains silent and holds the parcel "
             "after the action. Use <Audio 1> only as background music.", "4.000"),
            ("Total duration: 5 seconds.\n" + body, "5.000"),
            ("Total duration: 4 seconds.\n总时长：5秒。\n" + body, "4.458"),
            (body, "4.458"),
        )
        for mode in ("自动时长", "自定义时长"):
            selected, = clamp(4.0, mode)
            flags = f"false,true,true,true,true,true,true,true,true|false,true,true|true,true,true|{selected}"
            for prompt, start in cases:
                with self.subTest(mode=mode, prompt=prompt):
                    env = build_adapter_result(prompt, flags)
                    self.assertTrue(env["raw_route"])
                    native, _, failed = _fixed_500045(json.dumps(env))
                    self.assertFalse(failed, native)
                    prepared, grouped = PPCSubmittedTakePlan().apply(
                        native, json.dumps(env), enabled=True, group_authored_cuts=True,
                        duration_mode=mode, unclamped_custom_seconds=4.0)
                    self.assertFalse(grouped)
                    padded, = pad(prepared, compact_silent_sample=True)
                    segment, = json.loads(padded)["segments"]
                    self.assertEqual((segment["keep_count"], segment["model_frames"]), (120, 141))
                    expected_start = "4.000" if mode == "自定义时长" and prompt == body else start
                    self.assertIn(f"From {expected_start}s through 5.875s", segment["prompt"])
                    self.assertTrue(segment["prompt"].startswith(prompt))
                    self.assertEqual(segment["prompt"].count("<Audio 1>"), 1)

    def test_single_spoken_shot_only_discards_verified_sampler_surplus(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        heading = "[Shot 1] This shot covers 00:00.000–00:04.000. She speaks."
        base = {
            "keep_count": 107, "keep_start": 0, "model_frames": 107, "source_blocks": [0],
            "speaker_units": [{"source_block": 0}], "measured_seconds": 3.94,
            "action_provenance": [{"source_block": 0, "original_action": heading}],
            "prompt": heading + " <d>Hello!</d>",
        }
        for overrides, expected in (({}, 96), ({"measured_seconds": 4}, 96),
                                   ({"measured_seconds": 4.001}, 107), ({"guide_enabled": True}, 107),
                                   ({"action_provenance": []}, 107), ({"model_frames": 124}, 107),
                                   ({"action_provenance": [{"source_block": 0, "original_action":
                                       heading.replace("00:04", "00:06")}]}, 107)):
            with self.subTest(overrides=overrides):
                segment = dict(base, **overrides)
                raw = json.dumps({"schema": "rh-native-plan-v1", "mode": "with_voice", "segments": [segment]})
                result, = run(raw, minimum_seconds=4)
                output, = json.loads(result)["segments"]
                self.assertEqual(output["keep_count"], expected)
                if expected == 107:
                    self.assertEqual(result, raw)
                else:
                    self.assertEqual(output["model_frames"], 107)
                    self.assertEqual(output["prompt"].count("<d>Hello!</d>"), 1)

    def test_explicit_silent_raw_tail_uses_the_same_five_second_av_crop(self):
        plan = {"schema": "rh-native-plan-v1", "requested_content_seconds": 4, "segments": [{
            "segment_index": 0, "keep_count": 107, "keep_start": 0, "output_start": 0,
            "model_frames": 107, "native_audio": True, "raw_passthrough": True,
            "source_blocks": [], "original_slots": [1], "text": "",
            "prompt": "She opens a parcel.\nNo speech.\nUse <Audio 1> as background music."}]}
        node = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]()
        for suffix, expected in (("", True), ("\nShe whispers an apology.", False)):
            with self.subTest(suffix=suffix):
                original, = plan["segments"]
                short = dict(plan, segments=[dict(original, prompt=original["prompt"] + suffix)])
                padded, = node.run(json.dumps(short), compact_silent_sample=True)
                segment, = json.loads(padded)["segments"]
                crop_text, _, failed = _fixed_762001(json.dumps(segment), "{}")
                self.assertFalse(failed, crop_text)
                crop = json.loads(crop_text)
                self.assertIs(crop["crop_enabled"], expected)
                self.assertEqual(crop["render_frames"], 141)
                if expected:
                    self.assertEqual((crop["crop_start_frames"], crop["crop_start_seconds"]), (0, 0))
                    self.assertEqual((crop["delivered_frames"], crop["delivered_seconds"]), (120, 5))
                    receipt, _, failed = _fixed_414013(json.dumps([120, 5, 32000]), json.dumps(segment))
                    self.assertFalse(failed, receipt)
                    self.assertEqual(json.loads(receipt)["retained_count"], 120)
                else:
                    self.assertEqual(crop["delivered_frames"], 141)

    def test_compact_opt_in_keeps_five_seconds_for_an_authored_silent_group(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        group = {
            "keep_count": 100, "keep_start": 0, "model_frames": 107, "delivered_frames": 100,
            "submitted_authored_cut_group": True, "local_cut_frames": [0, 39, 78],
            "prompt": "A still scene.\noverall_soundscape:\nKeep the wind.",
            "authored_shot_windows": [
                {"start": start, "end": end, "metadata": {"visual_only": True}}
                for start, end in ((0, 39), (39, 78), (78, 100))
            ],
        }
        plan = {"schema": "rh-native-plan-v1", "mode": "without_voice", "segments": [group]}
        payload = json.dumps(plan)
        default, = json.loads(run(payload)[0])["segments"]
        compact, = json.loads(run(payload, compact_silent_sample=True)[0])["segments"]
        self.assertEqual(default["model_frames"], 141)
        self.assertEqual(compact["model_frames"], 124)
        self.assertEqual((compact["keep_count"], compact["delivered_frames"]), (120, 120))
        self.assertEqual(compact["local_cut_frames"], [0, 39, 78])
        self.assertIn("through 5.167s", compact["prompt"])
        for field, value in (("speaker_units", [{"subject": "1"}]), ("guide_enabled", True),
                             ("authored_insert_windows", [{"start": 39, "end": 78}]),
                             ("prompt", "Use <Audio 1> as the ambient bed."), ("model_frames", 141)):
            with self.subTest(field=field):
                protected = dict(plan, segments=[dict(group, **{field: value})])
                output, = json.loads(run(json.dumps(protected), compact_silent_sample=True)[0])["segments"]
                self.assertEqual(output["model_frames"], 141)

    def test_short_group_holds_its_final_authorized_still_until_delivery_floor(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        group = {
            "keep_count": 90, "keep_start": 0, "model_frames": 90, "delivered_frames": 90,
            "exact_group_delivery_clock": True, "text": "你好。",
            "local_cut_frames": [0, 30, 60],
            "prompt": "<d>你好。</d>\noverall_soundscape:\nKeep the wind.",
            "authored_shot_windows": [
                {"start": 0, "end": 30}, {"start": 30, "end": 60}, {"start": 60, "end": 90}],
            "authored_insert_windows": [{"start": 0, "end": 30}, {"start": 60, "end": 90}],
        }
        fixed, = run(json.dumps({"schema": "rh-native-plan-v1", "segments": [group]}))
        segment, = json.loads(fixed)["segments"]
        self.assertEqual(segment["authored_insert_windows"],
                         [{"start": 0, "end": 30}, {"start": 60, "end": 120}])
        self.assertEqual(segment["delivered_frames"], 120)
        self.assertTrue(segment["protect_group_audio_crop"])
        self.assertIn("closed. Add no speech.", segment["prompt"])

    def test_grouped_spoken_tail_preserves_native_audio_and_cuts(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalMinimumDelivery"]().run
        group = {
            "keep_count": 100, "keep_start": 0, "model_frames": 107,
            "delivered_frames": 107, "preserve_native_spoken_output": True,
            "prompt": "<d>你好。</d>\noverall_soundscape:\nKeep the wind.",
            "text": "你好。", "local_cut_frames": [0, 39, 78],
            "authored_shot_windows": [
                {"start": 0, "end": 39},
                {"start": 39, "end": 78},
                {"start": 78, "end": 100},
            ],
        }
        fixed, = run(json.dumps({"schema": "rh-native-plan-v1", "segments": [group]}))
        segment, = json.loads(fixed)["segments"]
        self.assertEqual(segment["keep_count"], 120)
        self.assertEqual(segment["delivered_frames"], segment["model_frames"])
        self.assertEqual(segment["authored_shot_windows"][:-1], group["authored_shot_windows"][:-1])
        self.assertEqual(segment["authored_shot_windows"][-1], {"start": 78, "end": 120})
        self.assertEqual(segment["local_cut_frames"], group["local_cut_frames"])
        self.assertEqual(segment["prompt"].count("<d>你好。</d>"), 1)
