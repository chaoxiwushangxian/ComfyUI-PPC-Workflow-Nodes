"""No customer assets or optional vision runtime needed for logic tests."""
import unittest
from unittest.mock import patch
import torch
from yunlu_nodes import hand_opening as h
from yunlu_nodes.reference_fragment import PPCFragmentStage

class Opening(unittest.TestCase):
    def setUp(self):
        self.row = dict(shot=1, output_start=24, visual_only=False, text="line",
                        subject_roles={"A": "person"})
        self.s = "[Shot 1]\nRoom.\n[Shot 2]\nClose-up of both hands. Fixed camera."
        self.clip = torch.zeros(24,64,48,3)
        self.clip[:3] = 1.
        self.boxes = [[]]+[[(11,12,19)]]*3+[[]]*7

    def check(self, clip=None, text=None, boxes=None, **flags):
        if clip is None:
            clip = self.clip
        seam = torch.cat([torch.zeros_like(clip[:12]),clip[:12]])
        with patch.object(h,"boxes",return_value=self.boxes if boxes is None else boxes):
            return h.detect(clip,dict(self.row,**flags),text or self.s,seam)

    def test_opt_in(self):
        self.assertFalse(PPCFragmentStage.INPUT_TYPES()["optional"]["hand_opening"][1]["default"])
        self.assertEqual(self.check(),3)
        self.assertEqual(self.check(text="no transition effects; \n"+self.s),3)

    def test_protect_authored(self):
        for phrase in ("first frame","flashback","portrait","certificate","快闪","授权","插画","zoom","on camera","mirror"):
            self.assertFalse(self.check(text=self.s+" "+phrase),phrase)
        for key in ("first_frame_enabled","last_frame_enabled","visual_only","continuation","guide_enabled","authored_shot_windows","raw_passthrough"):
            self.assertFalse(self.check(**{key: True}),key)
        self.assertFalse(self.check(text=self.s.replace("both hands","a face")))
        self.assertFalse(self.check(subject_roles={"a":"person","b":"person"}))

    def test_uncertain(self):
        self.assertFalse(self.check(boxes=[]))
        for i in range(11):
            modified=self.boxes.copy()
            modified[i]=[] if modified[i] else [(12,12,18)]
            self.assertFalse(self.check(boxes=modified))
        self.assertFalse(self.check(clip=self.clip*0))
        moved=self.clip.clone()
        moved[1]*=.5
        self.assertFalse(self.check(clip=moved))
