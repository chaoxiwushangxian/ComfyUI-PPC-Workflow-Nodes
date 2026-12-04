import json
import unittest

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS


class TerminalMinimumDeliveryTest(unittest.TestCase):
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

    def test_short_delivery_is_blocked(self):
        run = NODE_CLASS_MAPPINGS["PPCTerminalDeliveryFloorCheck"]().run
        with self.assertRaisesRegex(ValueError, "未达到 5 秒"):
            run(119)
        self.assertEqual(run(120), (120,))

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
