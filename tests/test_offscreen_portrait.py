import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from yunlu_nodes import offscreen_portrait as guard
from yunlu_nodes.visual_opening_guard import PPCVisualOnlyOpeningGuard


class TestPortrait(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seg = dict(visual_only=False, first_frame_enabled=False, carry_image=False,
                       continuation=False, guide_enabled=False, c1_authored_cut_v1=True,
                       text="Narration", source_blocks=[1], keep_count=56, keep_start=0,
                       output_start=60, prompt="[Shot 1] Close-up. Off-screen voiceover. Face stays out of frame.")
        a, b = np.random.default_rng(123).integers(0, 256, (2, 12, 12, 3), dtype=np.uint8)
        cls.frames = np.repeat(np.stack([a]*4+[b]*52), 8, axis=1).repeat(8, axis=2)
        cls.images = torch.from_numpy(cls.frames).float()/255

    def test_opt_in(self):
        node = PPCVisualOnlyOpeningGuard()
        self.assertFalse(node.INPUT_TYPES()['optional']['repair_offscreen_portrait'][1]['default'])
        with patch.object(guard, '_face_sizes', return_value=[.6]*4+[0]*6) as detect:
            for flag in [False, 1, 'true', None]:
                out, k = node.apply(self.images, json.dumps(self.seg), 24, repair_offscreen_portrait=flag)
                self.assertIs(out, self.images)
                self.assertEqual(k, 0)
            detect.assert_not_called()
            out, k = node.apply(self.images, json.dumps(self.seg), 24, repair_offscreen_portrait=True)
            self.assertEqual(k, 4)
            self.assertEqual(out.shape, self.images.shape)
            self.assertTrue(torch.equal(out[0], self.images[4]))
            self.assertTrue(torch.equal(out[-1], self.images[-1]))
            self.assertEqual(guard.repair(out, self.seg, 24)[1], 0)

    def test_scope(self):
        for key in ('first_frame_enabled','guide_enabled','continuation','visual_only','carry_image',
                    'last_frame_enabled','boundary_image_inherit','authored_insert_windows',
                    'authored_shot_windows','raw_passthrough','internal_split_origin'):
            self.assertFalse(guard.eligible(dict(self.seg, **{key:True}), 24, 56))
        for key in self.seg:
            self.assertFalse(guard.eligible({k:v for k,v in self.seg.items() if k!=key},24,56))
        self.assertFalse(guard.eligible(self.seg,24,55))

    def test_authored(self):
        for phrase in ('certificate','portrait','first frame','illustration','reflection',
                       'picture-in-picture','[Shot 2]','定格','<d>'):
            self.assertFalse(guard.eligible(dict(self.seg,prompt=self.seg['prompt']+' '+phrase),24,56))

    def test_speech_not_instruction(self):
        text = '[Shot 1] <d>Close-up. Off-screen voiceover. Face remains out of frame.</d>'
        self.assertFalse(guard.eligible(dict(self.seg,prompt=text),24,56))

    def test_no_detection(self):
        for result in ([], [.2]*4+[0]*6, [.6]*10, [.6]*3+[0]*7):
            with patch.object(guard,'_face_sizes',return_value=result):
                self.assertEqual(guard.detect_prefix(self.frames,24),0)

    def test_missing_classifier(self):
        with patch.object(guard,'_face_sizes',side_effect=AttributeError):
            self.assertIs(guard.repair(self.images,self.seg,24)[0],self.images)

    def test_motion_and_long_or_single_frame(self):
        a, b = self.frames[0], self.frames[-1]
        with patch.object(guard,'_face_sizes') as detect:
            for frames in ([a]+[b]*55, [a]*6+[b]*50, [a,b]*28, [a]*56,
                           [a]*4+[b,a]+[b]*50, [a]*4+[(a/2+b/2).astype(np.uint8)]+[b]*51):
                self.assertEqual(guard.detect_prefix(np.stack(frames),24),0)
            detect.assert_not_called()

    def test_single_flash_requires_confirmation_and_opt_in(self):
        node = PPCVisualOnlyOpeningGuard()
        self.assertIs(node.INPUT_TYPES()["optional"]["repair_single_flash"][1]["default"], False)
        arr = self.images.clone()
        arr[1:] = self.images[-1]
        with patch.object(guard, "detect_prefix", return_value=0) as detect:
            for flag in (False, None, 1, "true", True):
                node.apply(arr, json.dumps(self.seg), 24, repair_offscreen_portrait=True,
                           smooth_confirmed_prefix=True, repair_single_flash=flag)
                self.assertIs(detect.call_args.kwargs["single"], flag is True)
            for key in ("locked_first_frame", "protected_frames", "authored_insert", "source_video",
                        "transition", "guide_image", "action_provenance"):
                guard.repair(arr, dict(self.seg, **{key: True}), 24, single=True)
                self.assertIs(detect.call_args.kwargs["single"], False)

    def test_action_provenance(self):
        valid = "Close-up. Off-screen voiceover."
        with patch.object(guard, "detect_prefix", return_value=0) as detect:
            for original, ok in [(valid, True), ("Close-up of a host.", False),
                                 (valid+" A portrait.", False), (None, False)]:
                row = dict(source_block=1, original_action=original, reference_mapped_action=valid)
                guard.repair(self.images, dict(self.seg, action_provenance=[row]), 24, single=True)
                self.assertEqual(bool(detect.call_args.kwargs["single"]), ok)

    def test_single_preserves_original_when_motion_rejected(self):
        node = PPCVisualOnlyOpeningGuard()
        with patch.object(guard, "detect_prefix", return_value=1), patch(
                "yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.images):
            result, n = node.apply(self.images, json.dumps(self.seg), 24, repair_offscreen_portrait=True,
                                   smooth_confirmed_prefix=True, repair_single_flash=True)
            self.assertIs(self.images, result)
            self.assertEqual(n, 0)

    def test_single_two_cascades(self):
        import cv2
        a = self.frames[0].copy()
        b = self.frames[-1].copy()
        frames = np.stack([a]+[b]*55)
        with patch.object(guard, "_face_sizes", return_value=[.6]+[0]*6), patch.object(
            cv2, "CascadeClassifier"
        ) as classifier:
            detect = classifier.return_value.detectMultiScale
            detect.side_effect = [[(1, 1, 56, 56)]] + [[]]*6
            self.assertEqual(guard.detect_prefix(frames, 24, single=True), 1)
            for hits in ([], [(1, 1, 29, 29)], [(1, 1, 56, 56)]*2):
                detect.side_effect = [hits]
                self.assertEqual(guard.detect_prefix(frames, 24, single=True), 0)
            detect.side_effect = [[(1, 1, 56, 56)]]*2
            self.assertEqual(guard.detect_prefix(frames, 24, single=True), 0)
