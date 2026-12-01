import json
import unittest

from yunlu_nodes.drama_exchange import NODE_CLASS_MAPPINGS
from yunlu_nodes.drama_exchange.terminal_speech_policy import (
    PPCTerminalSpeechPolicy,
    PPCNativeTailAllocation,
)


class TerminalSpeechPolicyTest(unittest.TestCase):
    def compile(
        self,
        action,
        index=1,
        count=2,
        fixed=False,
        previous=48,
        visual=False,
        text="雨停了",
    ):
        # An unrelated earlier shot intentionally contains a conflicting hold and a timecode.
        script = (
            "[Shot 1]\nAt 00:00.000 hold for 1.5 seconds.\n[Shot 2]\nA says <d>雨停了</d>. "
            + action
        )
        value = PPCTerminalSpeechPolicy().compile(
            script,
            json.dumps({"segment_index": index, "text": text, "visual_only": visual}),
            count,
            not fixed,
            144,
            previous,
            24.0,
        )
        return (*value[:3], json.loads(value[3])["action"])

    def test_default_and_explicit(self):
        for action, frames in (
            ("Close the lips.", 12),
            ("Hold for 0.2 seconds.", 5),
            ("Hold for 0.8 seconds.", 19),
            ("Hold for 1.5 seconds.", 36),
            ("Hold for half a second.", 12),
            ("末字后留零点八秒。", 19),
            ("保持250 milliseconds。", 6),
            ("Hold from 00:30.000 to 00:30.800.", 19),
        ):
            with self.subTest(action=action):
                self.assertEqual(self.compile(action), (True, frames, -1, "continue"))
        self.assertEqual(self.compile("说完就切。"), (True, 0, -1, "immediate"))
        self.assertEqual(self.compile("Cut immediately."), (True, 0, -1, "immediate"))

    def test_mixed_shots_and_fixed_total(self):
        self.assertEqual(
            self.compile("Hold for .8 seconds.", count=1, index=0),
            (True, 19, -1, "continue"),
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", fixed=True), (True, 19, 96, "continue")
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", fixed=True, previous=130),
            (False, 19, 14, "timing_conflict"),
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", index=0), (False, 0, -1, "original")
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", visual=True),
            (False, 0, -1, "original"),
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", text=""), (False, 0, -1, "original")
        )

    def test_preserve_unspecified_or_ambiguous_contracts(self):
        for action in (
            "Hold until 00:05.000.",
            "Hold for 2–3 seconds.",
            "Do not cut immediately.",
            "Hold for some seconds.",
            "Hold for 40 frames.",
            "Hold for .2 seconds; then hold for 1.5 seconds.",
        ):
            with self.subTest(action=action):
                self.assertEqual(
                    self.compile(action), (False, 0, -1, "authored_timing")
                )

    def test_global_end_before_shot_and_dialogue_literal(self):
        src = "summary:\nAfter the final word hold for 1.5 seconds.\ndetailed_description:\n[Shot 1]\nA says <d>hold for five seconds</d>.\noverall_soundscape:\nHold for 3 seconds."
        value = PPCTerminalSpeechPolicy().compile(
            src,
            '{"segment_index":0,"text":"hold for five seconds"}',
            1,
            True,
            0,
            0,
            24.0,
        )
        self.assertEqual(value[:3], (True, 36, -1))

    def test_registered_without_replacing_existing_nodes(self):
        for key in (
            "PPCVerifiedFinalCut",
            "PPCNativeHoldWindow",
            "PPCVerifyNativeExport",
            "PPCTerminalSpeechPolicy",
            "PPCNativeTailAllocation",
        ):
            self.assertEqual(NODE_CLASS_MAPPINGS[key].__name__, key)


class NativeTailAllocationTest(unittest.TestCase):
    line = "雨停了"

    def check(self, stamp=9985, frames=243, hold=12, fixed=-1, rec=None):
        if rec is None:
            rec = {"text": self.line, "timestamp": [[0, stamp]]}
        return PPCNativeTailAllocation().allocate(
            self.line,
            json.dumps(rec),
            frames,
            round(frames / 24 * 32000),
            32000,
            24.0,
            hold,
            fixed,
        )[:4]

    def test_native_and_shortfall(self):
        self.assertEqual(self.check(stamp=7000), (True, 180, 0, 0))
        self.assertEqual(self.check(), (True, 243, 9, 22))
        self.assertEqual(self.check(stamp=7000, hold=0), (True, 168, 0, 0))
        self.assertEqual(self.check(stamp=9985, hold=36), (True, 243, 33, 39))

    def test_fixed_duration(self):
        self.assertEqual(
            self.check(stamp=3000, frames=150, hold=19, fixed=96), (True, 96, 0, 0)
        )
        self.assertEqual(
            self.check(stamp=3950, frames=150, hold=19, fixed=96), (False, 150, 0, 0)
        )

    def test_no_trims_without_complete_content_and_monotone_clock(self):
        for rec in (
            {},
            {"text": "雨停", "timestamp": [[0, 9985]]},
            {"text": "雨停了好", "timestamp": [[0, 9985]]},
            {"text": self.line, "timestamp": [[12, 10]]},
            {"text": self.line, "timestamp": [[0, 100], [80, 200]]},
            {"text": self.line, "timestamp": [[0, False]]},
            {"text": self.line, "timestamp": [[0, float("nan")]]},
        ):
            with self.subTest(rec=rec):
                self.assertEqual(self.check(rec=rec), (False, 243, 0, 0))

    def test_full_asr_list(self):
        self.assertEqual(
            self.check(
                rec=[
                    {"text": "雨停", "timestamp": [[0, 6000]]},
                    {"text": "了", "timestamp": [[6000, 7000]]},
                ]
            ),
            (True, 180, 0, 0),
        )


if __name__ == "__main__":
    unittest.main()
