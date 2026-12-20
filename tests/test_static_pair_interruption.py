"""Synthetic static pairs. Test scope and timing without external assets."""
import json
import unittest
from unittest.mock import patch

import torch

from yunlu_nodes.silent_boundary_portrait import PPCStaticPairInterruption


class InterruptionTests(unittest.TestCase):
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
        self.shot = self.clean.clone()
        self.shot[17] += .5
        self.confirm = "yunlu_nodes.silent_boundary_portrait._isolated_face"

    def apply(self, a, b, enabled=True, story=None):
        return self.node.apply(b, a, story or self.story, self.plan, 24, enabled)

    def test_opt_in_only(self):
        self.assertIs(self.node.INPUT_TYPES()["required"]["enabled"][1]["default"], False)
        for flag in (1, 0, False, "true", None):
            self.assertIs(self.apply(self.shot, self.clean, flag)[0], self.shot)

    def test_each_shot(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV required")
        with patch(self.confirm, return_value=True):
            for slot in (0, 1):
                for count in (1, 2, 3):
                    pair = [self.clean, self.clean]
                    pair[slot] = self.clean.clone()
                    pair[slot][17:17+count] += .5
                    outcome = self.apply(*pair)
                    self.assertEqual(outcome[2], count)
                    self.assertTrue(torch.equal(outcome[slot], self.clean))
                    self.assertIs(outcome[1-slot], self.clean)
                    self.assertFalse(torch.equal(pair[slot], self.clean))

    def test_independent_interiors_require_explicit_opt_in(self):
        self.assertIs(self.node.INPUT_TYPES()["optional"]["repair_both_interiors"][1]["default"], False)

        def run(flag, story=self.story):
            return self.node.apply(other, self.shot, story, self.plan, 24,
                                   enabled=True, repair_both_interiors=flag)

        other = self.clean.clone()
        other[29:32] += .5
        with patch(self.confirm, return_value=True):
            for flag in (False, 1, "true", None):
                self.assertEqual(run(flag)[2], 0)
            first, second, count = run(True)
            self.assertEqual(count, 4)
            self.assertTrue(torch.equal(first, self.clean))
            self.assertTrue(torch.equal(second, self.clean))
            self.assertFalse(torch.equal(other, self.clean))
            self.assertFalse(torch.equal(self.shot, self.clean))
            for item in ("poster", "jump cut", "mirror", "fast pan", "title card"):
                self.assertEqual(run(True, self.story.replace("jar", item))[2], 0)
        with patch(self.confirm, return_value=False):
            self.assertEqual(run(True)[2], 0)

    def test_protected(self):
        with patch(self.confirm, return_value=True):
            for term in ("poster", "zoom", "photograph", "mirror", "push", "title card",
                         "fast pan", "jump cut", "picture in picture", "flashback", "first frame"):
                story = self.story.replace("jar", term)
                self.assertIs(self.apply(self.shot, self.clean, story=story)[0], self.shot)

    def test_no_confirmation_and_multiple(self):
        with patch(self.confirm, return_value=False):
            self.assertEqual(self.apply(self.shot, self.clean)[2], 0)
        with patch(self.confirm, return_value=True):
            for x in (self.shot, self.clean):
                self.assertEqual(self.apply(x, x)[2], 0)
            burst = self.shot.clone()
            burst[30] += .5
            self.assertIs(self.apply(burst, self.clean)[0], burst)

    def test_edges_and_motion(self):
        with patch(self.confirm, return_value=True):
            for a, b in ((0, 1), (46, 47), (12, 16), (22, 48)):
                x = self.clean.clone()
                x[a:b] += .5
                self.assertIs(self.apply(x, self.clean)[0], x)
            x = self.shot.clone()
            x[18:] += .1
            self.assertIs(self.apply(x, self.clean)[0], x)

    def test_two_interior_portraits_are_checked_independently(self):
        self.assertIs(self.node.INPUT_TYPES()["optional"]["repair_repeated_portraits"][1]["default"], False)
        pair = self.shot.clone()
        pair[32:34] += .5
        def run(x, flag=True, story=None, plan=None):
            return self.node.apply(self.clean, x, story or self.story, plan or self.plan, 24, enabled=True,
                                   repair_both_interiors=True, repair_repeated_portraits=flag,
                                   product_reference=self.base)
        with patch(self.confirm, return_value=True):
            for flag in (False, 1, None, "true"):
                self.assertIs(run(pair, flag)[0], pair)
            first, second, n = run(pair)
            self.assertEqual(n, 3)
            self.assertTrue(torch.equal(first, self.clean))
            self.assertIs(second, self.clean)
            self.assertFalse(torch.equal(first, pair))
            for word in ("tracking", "portrait", "flash", "printed", "zoom"):
                self.assertIs(run(pair, story=self.story + " " + word)[0], pair)
            for protect in ("locked_first_frame", "protected_ranges", "last_frame_enabled", "guide_video"):
                plan = json.loads(self.plan)
                plan["segments"][0][protect] = True
                self.assertIs(run(pair, plan=json.dumps(plan))[0], pair)
            near = self.shot.clone()
            near[23] += .5
            self.assertIs(run(near)[0], near)
            head = self.shot.clone()
            head[0] += .5
            self.assertIs(run(head)[0], head)
        with patch(self.confirm, side_effect=[True, False]):
            self.assertIs(run(pair)[0], pair)
