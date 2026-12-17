import unittest

import torch
from yunlu_nodes.voiceover_gap import PPCVoiceoverGap


def audio(start, stop, length=100):
    x = torch.zeros(1, 1, length * 640)
    x[:, :, start * 640:stop * 640] = 0.1
    return {"sample_rate": 32000, "waveform": x}


class TestVoiceoverGap(unittest.TestCase):
    def setUp(self):
        self.align = PPCVoiceoverGap().align
        self.a = audio(4, 45)
        self.b = audio(37, 64, 74)

    def test_preserves_samples(self):
        self.b["meta"] = "original"
        a = self.a["waveform"].clone()
        b = self.b["waveform"].clone()
        out, n = self.align(self.a, self.b, True, False, True)
        self.assertEqual(n, 12000)
        self.assertEqual(out["meta"], "original")
        self.assertEqual(out["waveform"][..., :n].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(out["waveform"][..., n:], b))
        self.assertTrue(torch.equal(self.a["waveform"], a))
        self.assertTrue(torch.equal(self.b["waveform"], b))
        self.assertIs(self.align(self.a, out, True, False, True)[0], out)

    def test_protection(self):
        for args in [(True, False), (True, True, True), (False, False, True),
                     (True, False, 1), (True, None, True)]:
            self.assertIs(self.align(self.a, self.b, *args)[0], self.b)

    def test_unchanged(self):
        for a, b in [
            (audio(0, 36), self.b), (audio(0, 37), self.b),
            (audio(0, 56), self.b), (self.a, audio(37, 61, 84)),
            (audio(0, 0), self.b), (self.a, audio(0, 0)),
            (self.a, dict(self.b, sample_rate=44100)),
            ({}, self.b), (self.a, None),
            (self.a, dict(self.b, waveform=torch.zeros(2, 1, 64000))),
            (self.a, dict(self.b, waveform=torch.ones(1, 1, 64000) * float("nan"))),
        ]:
            out, n = self.align(a, b, True, False, True)
            self.assertIs(out, b)
            self.assertEqual(n, 0)

    def test_late_noise(self):
        for i in (0.01, 0.1):
            self.a["waveform"][..., 80 * 640:81 * 640] = i
            self.assertIs(self.align(self.a, self.b, True, False, True)[0], self.b)

    def test_stereo(self):
        x = self.a["waveform"]
        self.a["waveform"] = torch.cat((x, -x), dim=1)
        self.assertEqual(self.align(self.a, self.b, True, False, True)[1], 12000)
