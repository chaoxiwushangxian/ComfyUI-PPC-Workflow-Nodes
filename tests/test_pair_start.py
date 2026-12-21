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
        self.assertEqual(tuple(fields), ("repair_pair_start", "product_reference", "repair_second_flash", "repair_both_interiors", "repair_repeated_portraits", "repair_edge_portraits", "verify_close_portraits", "verify_tail_texture", "verify_short_runs", "verify_distant_runs", "align_pair_prefix"))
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

    def test_second_flash_scope(self):
        self.assertIs(self.node.INPUT_TYPES()["optional"]["repair_second_flash"][1]["default"], False)
        second = self.clean.clone()
        second[:1] += .5

        def run(flag=True, prior=self.clean, story=self.story, plan=self.plan, ref=self.base):
            return self.node.apply(second, prior, story, plan, 24, True, True, ref, flag)

        with patch(self.match, return_value=True) as face, patch(
            "yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.clean.clone()
        ) as smooth:
            for flag in (False, None, 1, "true"):
                self.assertIs(run(flag)[1], second)
            for key in ("locked_first_frame", "protected_frames", "authored_insert",
                        "authored_shot_windows", "locked_last_frame", "first_frame_enabled"):
                plan = json.loads(self.plan)
                plan["segments"][1][key] = True
                self.assertIs(run(plan=json.dumps(plan))[1], second)
            for word in ("printed", "illustration", "pan", "person", "reveal"):
                self.assertIs(run(story=self.story + " " + word)[1], second)
            self.assertIs(run(ref=None)[1], second)
            self.assertIs(run(prior=self.clean + .5)[1], second)
            face.assert_not_called()
            left, right, count = run()
            self.assertEqual(count, 1)
            self.assertIs(left, self.clean)
            self.assertIs(right, smooth.return_value)
            smooth.assert_called_once()
            self.assertIs(smooth.call_args.args[2], second)

    def test_second_ambiguous(self):
        second = self.clean.clone()
        second[:1] += .5
        def run():
            return self.node.apply(second, self.clean, self.story, self.plan, 24,
                                   True, True, self.base, True)
        with patch(self.match, return_value=False) as face:
            self.assertIs(run()[1], second)
            face.assert_called_once()
        with patch(self.match, return_value=True) as face:
            second[1] += .5
            self.assertIs(run()[1], second)
            face.assert_not_called()

    def test_anchored_short_prefix(self):
        self.assertIs(self.node.INPUT_TYPES()["optional"]["align_pair_prefix"][1]["default"], False)
        for n in (1, 2):
            bad = self.clean.clone()
            bad[:n] += .5
            bad[n+1:n+3, :32] += .007
            with patch(self.match, return_value=True):
                a, b, count = self.node.apply(self.clean, bad, self.story, self.plan, 24, True,
                                             True, self.base, align_pair_prefix=True)
            self.assertEqual(count, n)
            self.assertIs(b, self.clean)
            self.assertTrue(torch.equal(a[n:], bad[n:]))
            self.assertTrue((a[:n] < .45).all())
            self.assertTrue((a[:n+1].mul(255).round().diff(dim=0).abs().sum((1,2,3)) > 0).all())

    def test_align_strict_opt_in(self):
        with patch(self.match, return_value=True), patch("yunlu_nodes.silent_boundary_portrait._aligned_start") as fn:
            for flag in (False, 1, "true", None):
                self.node.apply(self.clean, self.bad, self.story, self.plan, 24,
                                True, True, self.base, align_pair_prefix=flag)
            fn.assert_not_called()

    def test_align_invalid_or_frozen(self):
        from yunlu_nodes.silent_boundary_portrait import _aligned_start
        for x in (self.clean, self.clean[:4], self.clean.int(), self.clean + float("nan"),
                  self.clean + 2, self.clean[:, :40]):
            self.assertIs(_aligned_start(x, 1), x)
        self.assertIs(_aligned_start(self.clean, 3), self.clean)

    def test_strong_drift_uses_motion_check(self):
        from yunlu_nodes.silent_boundary_portrait import _aligned_start
        sample = self.clean.clone()
        sample[2:4] += .007
        with patch("yunlu_nodes.prefix_motion.smooth_prefix", return_value=sample) as fn:
            self.assertIs(_aligned_start(sample, 1), sample)
            self.assertIs(fn.call_args.kwargs["speaking"], True)
