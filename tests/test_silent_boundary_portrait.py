"""Synthetic arrays only. Mock detector isolates boundary and retiming decisions."""

import json
import unittest
from unittest.mock import patch
import torch
from yunlu_nodes.silent_boundary_portrait import PPCSilentBoundaryPortrait


class TestPortrait(unittest.TestCase):
    def setUp(self):
        self.node = PPCSilentBoundaryPortrait()
        self.meta = dict(
            prompt="[Shot 1] A vase rotates in macro close-up.",
            visual_only=True,
            original_slots=[1, 2],
            output_start=48,
            keep_count=48,
            speaker_units=[],
            text="",
            source_blocks=[],
            guide_enabled=False,
            continuation=False,
        )
        self.prev = torch.zeros(3, 48, 48, 3)
        self.x = torch.zeros(48, 96, 96, 3)
        self.x[:5, :48] = 0.9
        self.x[5:, 48:] = 0.8
        self.x[-1] = 0.3

    def invoke(self, **kwargs):
        return self.node.apply(
            self.x, self.prev, json.dumps(dict(self.meta, **kwargs)), 24, True
        )

    def test_disabled(self):
        y, tail, k = self.node.apply(self.x, self.prev, json.dumps(self.meta), 24)
        self.assertIs(y, self.x)
        self.assertEqual((len(tail), k), (1, 0))

    def test_missing_opencv(self):
        with patch.dict("sys.modules", {"cv2": None}):
            self.assertIs(self.invoke()[0], self.x)

    def test_malformed(self):
        for raw in ("null", "{", "{}", "[]", "true"):
            self.assertIs(self.node.apply(self.x, self.prev, raw, 24, True)[0], self.x)

    def test_guard(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("optional OpenCV not installed")
        with patch.object(cv2, "CascadeClassifier") as mock:
            detector = mock.return_value
            detector.empty.return_value = False
            detector.detectMultiScale.side_effect = lambda gray, *args, **kwargs: (
                [(20, 40, 110, 110)] if gray[0, 0] > 128 else []
            )
            y, tail, k = self.invoke()
            self.assertEqual(k, 5)
            self.assertEqual(y.shape, self.x.shape)
            self.assertTrue(torch.equal(y[0], self.x[5]))
            self.assertTrue(torch.equal(y[-1], self.x[-1]))
            self.assertEqual(tuple(tail.shape), (3, 48, 48, 3))
            for key in (
                "first_frame_enabled",
                "text",
                "speaker_units",
                "source_blocks",
                "guide_enabled",
                "continuation",
                "last_frame_enabled",
                "protected_frames",
                "carry_image",
                "authored_shot_windows",
                "transition",
                "raw_passthrough",
                "action_provenance",
            ):
                with self.subTest(key=key):
                    self.assertEqual(self.invoke(**{key: True})[2], 0)
            for phrase in (
                "Hard cut",
                "First frame",
                "Show a certificate",
                "Illustration",
                "A person appears",
                "Camera follows her",
                "Portrait",
                "Flashback",
                "A logo",
                "Freeze frame",
                "The actor walks",
                "A reflection",
                "A poster",
                "An insert",
                "A hand",
                "Face",
                "Screen",
                "A sculpture",
                "A child",
                "A photo",
                "A label",
                "A model",
                "Split screen",
                "A crowd",
                "A singer",
                "A farmer",
                "[Shot 2]",
            ):
                with self.subTest(phrase=phrase):
                    self.assertEqual(
                        self.invoke(prompt=self.meta["prompt"] + " " + phrase)[2], 0
                    )
            for overrides in (
                dict(output_start=0),
                dict(keep_count=47),
                dict(visual_only=False),
                dict(original_slots=[]),
            ):
                self.assertEqual(self.invoke(**overrides)[2], 0)
            detector.detectMultiScale.side_effect = lambda *a, **kw: [
                (20, 40, 110, 110)
            ]
            self.assertEqual(self.invoke()[2], 0)
            detector.detectMultiScale.side_effect = lambda gray, *a, **kw: (
                [(20, 40, 110, 110)] if gray[0, 0] > 128 else []
            )
            self.prev[:] = self.x[0, ::2, ::2]
            self.assertEqual(self.invoke()[2], 0)
            self.prev = self.prev[:1]
            self.assertEqual(self.invoke()[2], 0)
