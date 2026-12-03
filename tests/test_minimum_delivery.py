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
