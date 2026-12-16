import json
import unittest
import torch
from yunlu_nodes.visual_opening_guard import PPCVisualOnlyOpeningGuard


class DeviceMotion(unittest.TestCase):
    def setUp(self):
        self.node = PPCVisualOnlyOpeningGuard()
        self.segment = dict(visual_only=True, speaker_units=[], text="", source_blocks=[],
                            guide_enabled=False, continuation=False, original_slots=[1],
                            prompt="[Shot 1] Static view on a studio table.")
        v = torch.full((18, 320, 160, 3), .93)
        v[:, 80:210, 30:95] = .53
        v[:, 116:143, 59:87] = .35
        for i in range(5):
            v[i, 121:129, 63:78] += .008 * (i+1)
        v[:5, :11] = 0
        v[:5, -6:] = 0
        v[:5, 2:5, 3:8] = 1
        v[:5, 2:5, -8:-3] = 1
        for x in (15, 78, 140):
            v[:5, -4:-2, x:x+5] = 1
        v[:5, 275:304] = .19
        v[:5, 283:295] = .94
        self.v = v

    def apply(self, **kw):
        return self.node.apply(self.v, json.dumps(dict(self.segment, **kw)), 24,
                               repair_fading_device_prefix=True, preserve_device_motion=True)

    def test_bright_surface(self):
        src = self.v.clone()
        fixed, n = self.apply()
        self.assertEqual(n, 5)
        self.assertTrue(torch.equal(src, self.v))
        self.assertTrue(torch.equal(src[5:], fixed[5:]))
        self.assertTrue(torch.equal(src[:, 120:130, 60:80], fixed[:, 120:130, 60:80]))
        self.assertTrue(torch.equal(fixed[:5, :11], src[5:6, :11].expand(5,-1,-1,-1)))

    def test_authored(self):
        for s in ("Show the player controls", "title card", "flash frame",
                  "split screen", "certificate", "hard cut", "keep the progress bar"):
            self.assertIs(self.apply(prompt="[Shot 1] " + s)[0], self.v)
        for key in ("first_frame_enabled", "guide_enabled", "continuation",
                    "raw_passthrough", "last_frame_enabled", "carry_image"):
            self.assertIs(self.apply(**{key:True})[0], self.v)

    def test_discontinuity(self):
        self.v[2, 120:180, 48:112] = 0
        self.assertIs(self.apply()[0], self.v)

    def test_no_border(self):
        self.v[:5] = self.v[5:6].clone()
        self.assertIs(self.apply()[0], self.v)

    def test_default(self):
        args = self.v, json.dumps(self.segment), 24
        a, b = [self.node.apply(*args, repair_fading_device_prefix=True, **kw)
                for kw in ({}, {"preserve_device_motion":False})]
        self.assertEqual(a[1], b[1])
        self.assertTrue(torch.equal(a[0], b[0]))
