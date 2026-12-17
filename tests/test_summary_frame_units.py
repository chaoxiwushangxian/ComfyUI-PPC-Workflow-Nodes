import json
import unittest

from ppc_workflow_nodes.auto_duration_nodes import PPCTimingHints
from ppc_workflow_nodes.auto_duration_timing import (
    _summary_frame_seconds,
    build_duration_estimate,
    build_timing_hints,
)


def plan(summary, line="示例", tail="She holds the object."):
    header = "summary:\n" + summary + "\nretention_analysis:\n"
    return {
        "mode": "without_voice", "header": header, "source": header, "tail": "",
        "shots": [{"shot": 0, "body": "", "tail": tail, "visual_only": False,
                   "parts": [{"source_block": 0, "action": "", "text": line}]}],
    }


class FrameDurationTests(unittest.TestCase):
    options = json.dumps({"selected_seconds": 30, "duration_mode": "自动时长"})

    def test_recognized(self):
        for text, value in [
            ("Duration: 240 frames.", 10), ("Total duration is 48 frames.", 2),
            ("A 240-frame video.", 10), ("Duration: 240 frames at 30 fps.", 8),
            ("总时长240帧。", 10), ("时长：240帧，30帧/秒。", 8),
            ("Duration: 240 frames @ 23.976 fps.", 240 / 23.976),
        ]:
            with self.subTest(text=text):
                self.assertAlmostEqual(_summary_frame_seconds(text), value)

    def test_ignore_unrelated_and_ambiguous(self):
        for text in ("Show frame 240.", "Duration: 4 seconds.", "24 fps.",
                     "Do not use a 240-frame video.", "Duration: 0 frames.",
                     "Duration: 240 frames at 0 fps.", "Duration: 240 frames. Duration: 3s.",
                     "Duration: 240 frames. 30 fps.", "<d>\nDuration: 240 frames.\n</d>",
                     "Duration: 24 frames per second.", "Duration: 1441 frames.",
                     "Duration: 48 frames.\n时长10秒。", "Duration: 240.5 frames."):
            self.assertIsNone(_summary_frame_seconds(text), text)

    def test_default_and_custom_unchanged(self):
        node = PPCTimingHints()
        self.assertFalse(node.INPUT_TYPES()["optional"]["summary_frames"][1]["default"])
        raw = json.dumps(plan("Duration: 48 frames."))
        old = node.run(raw, self.options)
        self.assertEqual(old, node.run(raw, self.options, False))
        self.assertEqual(json.loads(old[0])["prompt_timing_hints"]["summary_seconds"], 48)
        self.assertEqual(json.loads(node.run(raw, self.options, True)[0])["prompt_timing_hints"]["summary_seconds"], 2)
        custom = self.options.replace("30", "7")
        custom = json.dumps(dict(json.loads(custom), duration_mode="自定义时长"))
        self.assertEqual(node.run(raw, custom), node.run(raw, custom, True))

    def test_preserve_other_routes(self):
        base = plan("Duration: 240 frames.")
        for variant in (dict(base, mode="with_voice"), dict(base, shots=base["shots"] * 2),
                        dict(base, shots=[dict(base["shots"][0], authored_end=7)]),
                        plan("Duration: 10 seconds.")):
            raw = json.dumps(variant)
            self.assertEqual(build_timing_hints(raw, self.options),
                             build_timing_hints(raw, self.options, summary_frames=True))

    def test_no_shortening_below_speech_or_minimum(self):
        for count, chars in ((48, 4), (96, 16), (240, 9), (48, 42)):
            raw = json.dumps(plan(f"Duration: {count} frames.", "字" * chars))
            hints = build_timing_hints(raw, self.options, summary_frames=True)
            result = build_duration_estimate(raw, json.dumps(hints))
            self.assertGreaterEqual(result["selected_seconds"], max(chars / 5, 4, count / 24))
            self.assertLess(result["selected_seconds"], max(chars / 5, 4, count / 24) + 17 / 24)
