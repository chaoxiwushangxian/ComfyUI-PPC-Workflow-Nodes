"""Synthetic coverage for opt-in bounded edge cleanup."""

import json
import unittest

import torch
from yunlu_nodes import reference_fragment as rf


class Stage(rf.PPCFragmentStage):
    def block(self):
        return None


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.script = (
            "[Shot 1] Fixed macro camera. Only the stone surface is in frame; "
            "the original hand in <Picture 1> is cropped out. No hand action is staged in this insert. "
            "An off-screen voiceover says <d>Only a test.</d>"
        )
        self.row = {
            "segment_index": 0,
            "keep_count": 40,
            "output_start": 0,
            "visual_only": False,
            "shot": 0,
            "source_blocks": [0],
            "text": "Only a test.",
        }
        self.x = torch.full((40, 256, 144, 3), 0.85)
        for j, w in enumerate([7, 12, 17, 10], 10):
            self.x[j, 105:140, :w] = torch.tensor([0.67, 0.43, 0.39])
            self.x[j, 105:140, :w, 1] += torch.linspace(-0.1, 0.1, 35)[:, None]

    def run_stage(self, enabled=True, insert=False, suffix="", **extra):
        rec = dict(
            self.row,
            decoded_count=40,
            retained_count=40,
            ambience_context_plan={"current": {"scene": 1}},
        )
        opts = {} if enabled is None else {"unattended_edge": enabled}
        result = Stage().run(
            json.dumps({"records": [], "paths": []}),
            self.x,
            json.dumps(rec),
            json.dumps(dict(self.row, **extra)),
            self.script + suffix,
            insert,
            1,
            **opts,
        )
        return result[4], json.loads(result[3])

    def test_default(self):
        opts = Stage.INPUT_TYPES()["optional"]
        self.assertEqual(list(opts)[-2:], ["unattended_edge", "adaptive_motion"])
        self.assertFalse(opts["unattended_edge"][1]["default"])
        for enabled in (False, None):
            y, r = self.run_stage(enabled)
            self.assertTrue(torch.equal(y, self.x))
            self.assertNotIn("unattended_edge", r)

    def test_repair(self):
        before = self.x.clone()
        y, r = self.run_stage()
        self.assertEqual(r["unattended_edge"], ["candidate", [10, 11, 12, 13]])
        self.assertTrue(torch.equal(y, self.x[:1].expand_as(y)))
        self.assertTrue(torch.equal(self.x, before))

    def test_protected(self):
        for opts in [
            {"insert": True},
            {"source_blocks": [0, 1]},
            {"first_frame_enabled": True},
            {"last_frame_enabled": True},
            {"guide_enabled": True},
            {"continuation": True},
            {"text": ""},
        ]:
            self.assertTrue(torch.equal(self.run_stage(**opts)[0], self.x))

    def test_visual_intent(self):
        for text in (
            " Picture-in-picture.",
            " Zoom in.",
            " An arm enters.",
            " [Shot 2]",
            " Keep the label.",
            " A reflection appears.",
            " Preserve the first frame.",
        ):
            self.assertTrue(torch.equal(self.run_stage(suffix=text)[0], self.x))

    def test_no_transform_on_persistent_intrusion(self):
        self.x[14:25] = self.x[12].clone()
        self.assertTrue(torch.equal(self.run_stage()[0], self.x))

    def test_no_transform_on_flat_patch(self):
        self.x[10:14, 105:140, :15] = torch.tensor([0.56, 0.39, 0.39])
        self.x[10:14, 105:140, 15:] = 0.85
        self.assertTrue(torch.equal(self.run_stage()[0], self.x))

    def test_declared_color(self):
        for color in ("red", "rust", "crimson", "copper", "orange"):
            self.assertTrue(torch.equal(self.run_stage(suffix=f" A {color} detail.")[0], self.x))

    def test_saturated_object(self):
        for j, w in enumerate([7, 12, 17, 10], 10):
            self.x[j, 105:140, :w] = torch.tensor([0.69, 0.33, 0.33])
            self.x[j, 105:140, :w, 1] += torch.linspace(-0.06, 0.06, 35)[:, None]
        self.assertTrue(torch.equal(self.run_stage()[0], self.x))
