"""Synthetic paired-shot boundaries. No user material."""
import json
import unittest
from unittest.mock import patch

import torch

from yunlu_nodes.silent_boundary_portrait import PPCSilentPairPortrait, _silent_pair


class PairPortraitTests(unittest.TestCase):
    def setUp(self):
        self.story = (
            "<Picture 1> depicts a blue spool.\nretention_analysis: No people or hands.\n"
            "[Shot 1] Medium view of <Picture 1>. Off-screen voiceover: <d>[Chinese]蓝色。</d>\n"
            "[Shot 2] Close-up of <Picture 1> from the same angle. No dialogue.\n"
            "overall_soundscape: room tone."
        )
        self.plan = dict(count=2, output_frames=96, segments=[
            dict(shot=i, segment_index=i, output_start=i*48, keep_start=0, keep_count=48,
                 visual_only=bool(i), guide_enabled=False, continuation=False,
                 source_blocks=[] if i else [0], text="" if i else "蓝色。")
            for i in range(2)
        ])
        self.node = PPCSilentPairPortrait()
        self.img = torch.zeros(48, 96, 96, 3)

    def check(self, story):
        return _silent_pair(story, self.plan, 48, 48)

    def test_protected_pair_edits(self):
        for i in range(2):
            for key, value in (
                ("locked_last_frame", True), ("authored_insert_enabled", True),
                ("same_take_group", "group"), ("internal_split_origin", "part"),
                ("local_cut_frames", [12]), ("check_cut_only", True),
                ("locked_speech_windows", [[0, 32]]), ("authored_start", 0),
                ("authored_end", 48),
            ):
                with self.subTest(index=i, field=key):
                    row = self.plan["segments"][i]
                    row[key] = value
                    self.assertFalse(self.check(self.story))
                    row[key] = None if key.startswith("authored_") else False
                    self.assertTrue(self.check(self.story))
                    del row[key]

    def test_intent(self):
        self.assertTrue(self.check(self.story))
        self.assertTrue(self.check(self.story.replace("spool", "jar")))
        for token in ("portrait", "photo", "title card", "poster", "first frame",
                      "woman", "reflection", "illustration", "selfie", "split screen",
                      "mirror", "flashback", "statue", "hands", "人像"):
            with self.subTest(token=token):
                self.assertFalse(self.check(self.story.replace("spool", token)))
        for token in ("No people or hands.", "No dialogue.", "same angle.", "Close-up", "[Shot 2]"):
            self.assertFalse(self.check(self.story.replace(token, "")))
        self.assertFalse(self.check(self.story+"[Shot 3]"))

    def test_conflict(self):
        for key, val in (("text", "hello"), ("visual_only", False), ("continuation", True),
                         ("source_blocks", [0]), ("protected_frames", [0]), ("carry_image", True),
                         ("first_frame_enabled", True), ("prompt", "other"), ("speaker_units", [1]),
                         ("keep_count", 47), ("guide_enabled", True), ("output_start", 45)):
            plan = json.loads(json.dumps(self.plan))
            plan["segments"][1][key] = val
            self.assertFalse(_silent_pair(self.story, plan, 48, 48), key)

    def test_default_and_invalid(self):
        self.assertIs(self.node.INPUT_TYPES()["required"]["enabled"][1]["default"], False)
        for value in (None, False, 1, "true"):
            self.assertIs(self.node.apply(self.img, self.img, self.story,
                                          json.dumps(self.plan), 24, value)[0], self.img)
        for plan in ("", "null", "{}", "[]", "{"):
            self.assertIs(self.node.apply(self.img, self.img, self.story, plan, 24, True)[0], self.img)
        self.assertIs(self.node.apply(self.img, self.img, self.story, json.dumps(self.plan),
                                      25, True)[0], self.img)

    def test_fallback_preserves_original(self):
        with patch("yunlu_nodes.silent_boundary_portrait._portrait_frames", return_value=2), \
                patch("yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.img):
            z, k = self.node.apply(self.img, self.img, self.story, json.dumps(self.plan), 24, True)
            self.assertIs(z, self.img)
            self.assertEqual(k, 0)

    def test_pair_wiring(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV required")
        fixed = self.img.clone()
        with patch("yunlu_nodes.silent_boundary_portrait._portrait_frames", return_value=2), \
                patch("yunlu_nodes.prefix_motion.smooth_prefix", return_value=fixed) as fn:
            z, k = self.node.apply(self.img, self.img, self.story, json.dumps(self.plan), 24, True)
            self.assertEqual(k, 2)
            self.assertIs(z, fixed)
            fn.assert_called_once()

    def test_second_prefix_opt_in(self):
        self.assertIs(self.node.INPUT_TYPES()["optional"]["align_pair_prefix"][1]["default"], False)
        with patch("yunlu_nodes.silent_boundary_portrait._portrait_frames", return_value=2), \
                patch("yunlu_nodes.silent_boundary_portrait._aligned_start", return_value=self.img.clone()) as fn, \
                patch("yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.img) as old:
            for flag in (False, None, 1, "true"):
                self.node.apply(self.img, self.img, self.story, json.dumps(self.plan), 24, True, flag)
            fn.assert_not_called()
            self.assertEqual(old.call_count, 4)
            _, k = self.node.apply(self.img, self.img, self.story, json.dumps(self.plan), 24, True, True)
            self.assertEqual(k, 2)
            fn.assert_called_once()
