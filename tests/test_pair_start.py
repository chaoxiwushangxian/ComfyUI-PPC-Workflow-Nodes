"""Synthetic static pairs. Test scope and timing without external assets."""
import json
import unittest
from unittest.mock import patch

import torch

from yunlu_nodes.silent_boundary_portrait import PPCStaticPairInterruption


class PairStartTests(unittest.TestCase):
    def setUp(self):
        self.story = (
            "<Picture 1> depicts a glass jar.\nretention_analysis: No people or hands.\n"
            "[Shot 1] Medium view of <Picture 1>. Off-screen voiceover: <d>[Chinese]透明。</d>\n"
            "[Shot 2] Close-up of <Picture 1> from the same angle. No dialogue.\n"
            "overall_soundscape: room tone."
        )
        self.plan = json.dumps(dict(count=2, output_frames=96, segments=[
            dict(shot=i, segment_index=i, output_start=i * 48, keep_start=0, keep_count=48,
                 visual_only=bool(i), guide_enabled=False, continuation=False,
                 source_blocks=[] if i else [0], text="" if i else "透明。")
            for i in range(2)
        ]))
        self.node = PPCStaticPairInterruption()
        self.base = torch.rand(1, 96, 96, 3, generator=torch.Generator().manual_seed(8)) * .4
        self.clean = self.base.repeat(48, 1, 1, 1)
        self.bad = self.clean.clone()
        self.bad[:2] += .5
        self.match = "yunlu_nodes.silent_boundary_portrait._opening_portrait"

    def check(self, enabled=True, ref=None, story=None, plan=None):
        return self.node.apply(self.clean, self.bad, story or self.story, plan or self.plan,
                               24, True, enabled, ref)

    def test_optional_ports(self):
        fields = self.node.INPUT_TYPES()["optional"]
        self.assertEqual(tuple(fields), ("repair_pair_start", "product_reference"))
        self.assertIs(fields["repair_pair_start"][1]["default"], False)
        for flag in (False, None, 1, "true"):
            self.assertIs(self.check(flag, self.base)[0], self.bad)
        for ref in (None, self.clean, self.base[0], self.base[:, :50], self.base.int()):
            self.assertIs(self.check(ref=ref)[0], self.bad)

    def test_authored_protections(self):
        with patch(self.match, return_value=True) as check:
            for word in ("printed", "portrait", "zoom", "handheld", "flash", "first frame", "cartoon"):
                self.assertIs(self.check(ref=self.base, story=self.story + " " + word)[0], self.bad)
            for key in ("first_frame_enabled", "authored_insert_enabled", "continuation",
                        "authored_shot_windows", "carry_image", "locked_last_frame"):
                obj = json.loads(self.plan)
                obj["segments"][0][key] = True
                self.assertIs(self.check(ref=self.base, plan=json.dumps(obj))[0], self.bad)
            check.assert_not_called()

    def test_ambiguous_evidence(self):
        with patch(self.match, return_value=False):
            self.assertIs(self.check(ref=self.base)[0], self.bad)
        with patch(self.match, return_value=True) as check:
            self.bad[2:5] += .5
            self.assertIs(self.check(ref=self.base)[0], self.bad)
            self.bad[10:] += .3
            self.assertIs(self.check(ref=self.base)[0], self.bad)
            check.assert_not_called()

    def test_repair_after_confirmation(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV required")
        with patch(self.match, return_value=True), patch(
            "yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.clean.clone()
        ) as sm:
            a, b, n = self.check(ref=self.base)
            self.assertEqual(n, 2)
            self.assertTrue(torch.equal(a, self.clean))
            self.assertIs(b, self.clean)
            sm.assert_called_once()
            self.assertIs(sm.call_args.args[2], self.bad)
