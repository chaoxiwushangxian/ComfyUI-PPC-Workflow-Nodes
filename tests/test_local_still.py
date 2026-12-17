import unittest
import json
import torch
from yunlu_nodes.still_guard import PPCStillBoundaryGuard

SCRIPT = """Off-screen narrator with <Audio 1>. No people or hands.
[Shot 1] Medium shot. <d>Example</d>
[Shot 2] Hold for 2 seconds. Close-up from the same angle. No dialogue.
non_diegetic_music: None."""

class LocalStillTests(unittest.TestCase):
    def setUp(self):
        self.node = PPCStillBoundaryGuard()

    def clip(self, offset):
        frames = torch.full((104, 64, 36, 3), .18)
        frames[56+offset:] = .75
        frames[90:, 8:11, 4:7] = .57
        return frames

    def run_case(self, frames, script=SCRIPT, **kw):
        output, report = self.node.run(frames, 56, 48, script, True, True, **kw)
        return output, json.loads(report)['status']

    def test_opt_in(self):
        self.assertEqual(self.node.INPUT_TYPES()['optional']['local_retime'],
                         ('BOOLEAN', {'default': False}))
        frames = self.clip(3)
        for kw in ({}, {'local_retime': False}, {'local_retime': 1}):
            out, status = self.run_case(frames, **kw)
            self.assertEqual(status, 'review')
            self.assertIs(out, frames)

    def test_cut_without_crossfade(self):
        for offset in (-4, -3, -2, -1, 1, 2, 3, 4):
            frames = self.clip(offset)
            before = frames.clone()
            out, status = self.run_case(frames, local_retime=True)
            self.assertEqual(status, 'aligned')
            self.assertTrue(torch.equal(out, self.clip(0)))
            self.assertTrue(torch.equal(frames, before))

    def test_protected(self):
        for offset in (-5, 0, 5):
            frames = self.clip(offset)
            self.assertIs(self.run_case(frames, local_retime=True)[0], frames)
        frames = self.clip(2)
        for term in ('flashback', 'jump cut', 'camera moves', 'first frame', 'certificate'):
            self.assertIs(self.run_case(frames, term+' '+SCRIPT, local_retime=True)[0], frames)
        for location in (50, 60):
            frames = self.clip(-2)
            frames[location:location+2, 4:7, 7:10] = .98
            self.assertIs(self.run_case(frames, local_retime=True)[0], frames)
        frames = self.clip(-2)
        frames[80:] *= .8
        self.assertIs(self.run_case(frames, local_retime=True)[0], frames)
