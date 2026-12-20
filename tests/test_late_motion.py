import json
import unittest
from unittest.mock import patch

import torch

from yunlu_nodes.late_motion import try_late_motion
from yunlu_nodes.prefix_motion import smooth_prefix
from yunlu_nodes.silent_boundary_portrait import PPCSilentBoundaryPortrait


class TestLateMotion(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(12)
        frame = torch.rand((96, 128, 3), generator=gen) * 0.45
        self.x = torch.stack([frame + i * 0.004 for i in range(26)])
        self.x[2:5, :, 32:96] += 0.35
        self.seg = dict(visual_only=True, prompt="[Shot 1] Rapid motion slows down.")
        self.old = self.x.clone()

    def run_case(self, **kwargs):
        return try_late_motion(self.x, 2, self.old, smooth_prefix, dict(self.seg, **kwargs))

    def test_keep_order(self):
        y = self.run_case()
        self.assertIsNot(y, self.old)
        self.assertEqual(y.shape, self.x.shape)
        self.assertTrue(torch.equal(y[-3:], self.x[-3:]))
        idx = 2
        for frame in y:
            if idx < len(y) and torch.equal(frame, self.x[idx]):
                idx += 1
        self.assertEqual(idx, len(y))
        self.assertFalse(any(torch.equal(a, b) for a, b in zip(y, y[1:])))

    def test_authored(self):
        for phrase in ("pause", "hold still", "wait", "freeze", "voice-over", "cut",
                       "sync", "at 3 seconds", "narration", "timed", "stop"):
            self.assertIs(self.run_case(prompt="[Shot 1] " + phrase), self.old)
        for key in ("text", "guide_enabled", "speaker_units", "source_blocks",
                    "authored_shot_windows", "last_frame_enabled", "continuation"):
            self.assertIs(self.run_case(**{key: True}), self.old)
        self.assertIs(self.run_case(visual_only=False), self.old)

    def test_no_cut_or_flat(self):
        x = self.x.clone()
        for i in range(4, 16):
            self.x = x.clone()
            self.x[i:] = 1 - self.x[i:]
            self.assertIs(self.run_case(), self.old)
        self.x.zero_()
        self.assertIs(self.run_case(), self.old)

    def test_switch(self):
        guard = PPCSilentBoundaryPortrait()
        opts = guard.INPUT_TYPES()["optional"]
        self.assertIs(opts["allow_late_motion"][1]["default"], False)
        with patch("yunlu_nodes.silent_boundary_portrait.find_prefix", return_value=2), patch(
            "yunlu_nodes.prefix_motion.smooth_prefix", side_effect=lambda x, k, old: old
        ), patch("yunlu_nodes.late_motion.try_late_motion", return_value=self.x) as late:
            for flag in (False, None, 1, "true"):
                guard.apply(self.x, None, json.dumps(self.seg), 24, True, True, flag)
                guard.apply(self.x, None, json.dumps(self.seg), 24, True, flag, True)
            late.assert_not_called()
            guard.apply(self.x, None, json.dumps(self.seg), 24, True, True, True)
            late.assert_called_once()

    def test_keep_success(self):
        with patch("yunlu_nodes.silent_boundary_portrait.find_prefix", return_value=2), patch(
            "yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.x
        ), patch("yunlu_nodes.late_motion.try_late_motion") as late:
            PPCSilentBoundaryPortrait().apply(
                self.x, None, json.dumps(self.seg), 24, True, True, True
            )
            late.assert_not_called()
