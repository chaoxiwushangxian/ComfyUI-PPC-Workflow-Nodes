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
