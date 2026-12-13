"""Synthetic checks for bounded scheduling, protection and clock handling."""

import json
import unittest
import torch
from yunlu_nodes import reference_fragment as rf


class Local(rf.PPCFragmentStage):
    def block(self):
        return None


class FragmentTests(unittest.TestCase):
    def setUp(self):
        self.empty = json.dumps(dict(records=[], paths=[]))
        self.frames = torch.zeros(24, 64, 48, 3)
        self.frames[-3:] = 1
        self.row = dict(
            segment_index=0, keep_count=24, output_start=0, visual_only=False, shot=0
        )
        self.rec = dict(
            self.row,
            decoded_count=24,
            retained_count=24,
            ambience_context_plan={"current": {"scene": 1}},
        )

    def stage(self, total=2, insert=False, **row):
        return Local().run(
            self.empty,
            self.frames,
            json.dumps(self.rec),
            json.dumps(dict(self.row, **row)),
            "[Shot 1] Subject stands.",
            insert,
            total,
        )

    def test_protected(self):
        for flag in (
            "first_frame_enabled",
            "last_frame_enabled",
            "visual_only",
            "raw_passthrough",
            "continuation",
            "guide_enabled",
            "boundary_image_inherit",
            "authored_shot_windows",
            "carry_image",
            "insert",
        ):
            with self.subTest(flag=flag):
                _, _, p, _, out = self.stage(**{flag: True})
                self.assertIsNone(p.images)
                self.assertIs(out, self.frames)

    def test_no_risk(self):
        self.frames.zero_()
        _, _, p, _, out = self.stage()
        self.assertIsNone(p.images)
        self.assertIs(out, self.frames)
        self.assertEqual(len(p.tail), 12)
        self.assertEqual(
            p.tail.untyped_storage().nbytes(), p.tail.numel() * p.tail.element_size()
        )

    def test_wait_and_clock(self):
        _, _, p, _, out = self.stage()
        self.assertIsNone(out)
        self.assertNotEqual(p.images.data_ptr(), self.frames.data_ptr())
        self.assertEqual(rf.PPCFragmentCommit().check_lazy_status(self.empty, p), [])
        state = rf.PPCFragmentCommit().run(self.empty, p)[0]
        committed, h = rf.history(state)
        self.assertEqual(committed, self.empty)
        self.assertEqual(json.loads(h)["records"][0]["output_start"], 0)
        self.assertEqual(json.loads(h)["ambience_previous"], {"scene": 1})
        self.assertEqual(rf.PPCPreviousState().check_lazy_status(state), ["committed"])
        with self.assertRaises(ValueError):
            rf.PPCFragmentFlush().run(state)

    def test_final_batch_never_waits(self):
        _, _, p, _, out = self.stage(total=1)
        self.assertIs(out, self.frames)
        self.assertIsNone(p.images)
        self.assertEqual(
            rf.PPCFragmentCommit().check_lazy_status(self.empty, p), ["committed"]
        )

    def test_clock_drift_keeps_frames(self):
        self.assertIs(self.stage(keep_count=23)[-1], self.frames)
        self.assertIs(self.stage(output_start=1)[-1], self.frames)
        self.rec["decoded_count"] = 23
        with self.assertRaises(ValueError):
            self.stage()

    def test_collision_rejected(self):
        report = {"conflicts": 0}
        self.assertEqual(rf.safe([(1, 4, 0, "a"), (4, 6, 3, "b")], report), [])
        self.assertEqual(report["conflicts"], 1)

class ExactStorage(unittest.TestCase):
    def test_exact_or_preserve(self):
        pixels = torch.arange(256).reshape(1, 16, 16, 1).expand(7, 16, 16, 3).float() / 255
        for original in (pixels, pixels.transpose(1, 2)):
            buffer, packed = rf.retain_exact(original)
            self.assertTrue(packed)
            batch = rf.Pending(buffer, None, {}, '', [], False, packed)
            restored = rf.render(batch, [], {})
            self.assertTrue(torch.equal(restored, original))
            restored.zero_()
            self.assertTrue(torch.equal(rf.render(batch, [], {}), original))
        for value in (0.12345, -0.0, float('nan')):
            original = pixels.clone()
            original[-1, -1, -1, 0] = value
            buffer, packed = rf.retain_exact(original)
            self.assertFalse(packed)
            self.assertNotEqual(buffer.data_ptr(), original.data_ptr())
            self.assertTrue(torch.equal(buffer.view(torch.int32), original.view(torch.int32)))
