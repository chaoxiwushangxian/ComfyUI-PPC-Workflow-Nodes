import unittest
import torch
from yunlu_nodes.speech_clock import PPCSpeechAdaptiveClock


class AdaptiveClockTests(unittest.TestCase):
    def setUp(self):
        self.node = PPCSpeechAdaptiveClock()
        self.rate = 16000
        t = torch.arange(2 * self.rate) / self.rate
        x = torch.sin(2 * torch.pi * 230 * t) * 0.3
        x[10000:18000] = 0
        self.clip = dict(
            waveform=torch.stack([x, x * 0.5])[None], sample_rate=self.rate
        )

    def test_linked_channels_and_clock(self):
        original = self.clip["waveform"].clone()
        out, text = self.node.run(self.clip, 1.507, "⟦WX0|0.6⟧ a ⟦WX1.2|2⟧ b")
        self.assertEqual(out["waveform"].shape, (1, 2, round(1.507 * self.rate)))
        self.assertTrue(torch.equal(out["waveform"][0, 0] * 0.5, out["waveform"][0, 1]))
        self.assertTrue(torch.equal(original, self.clip["waveform"]))
        self.assertNotIn("⟦WX", text)
        self.assertTrue(text.endswith("1.51 秒 b"))
        self.assertTrue(
            torch.allclose(original[:, :, -1] * 0.92, out["waveform"][:, :, -1])
        )

    def test_no_slowdown(self):
        audio, text = self.node.run(self.clip, 3, "unchanged")
        self.assertTrue(torch.equal(audio["waveform"], self.clip["waveform"]))
        self.assertEqual(text, "unchanged")

    def test_invalid_inputs(self):
        for duration, marker in [
            (0.9, ""),
            (2, "⟦WX2|1⟧"),
            (2, "⟦WX0|4⟧"),
            (3, "⟦WX0|oops⟧"),
        ]:
            with self.assertRaises(ValueError):
                self.node.run(self.clip, duration, marker)
        for value in [0.0, float("nan")]:
            with self.assertRaises(ValueError):
                self.node.run(
                    dict(self.clip, waveform=torch.full((1, 1, 16000), value)), 2, ""
                )
