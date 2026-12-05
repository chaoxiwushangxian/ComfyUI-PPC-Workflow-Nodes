import unittest

import torch

from yunlu_nodes.ambient_speech_windows import PPCAmbientSpeechWindows


class AmbientWindowsTests(unittest.TestCase):
    def setUp(self):
        self.audio = {"waveform": torch.ones(1, 2, 1000), "sample_rate": 1000}
        self.apply = PPCAmbientSpeechWindows().apply

    def test_overlapping_windows_preserve_original_and_outside_samples(self):
        output, used = self.apply(self.audio, True, "0.00-0.10,0.09-0.20,0.88-1.00", 25)
        self.assertTrue(used)
        gain = output["waveform"][0, 0]
        self.assertEqual(gain[:200].count_nonzero().item(), 0)
        self.assertEqual(gain[880:].count_nonzero().item(), 0)
        self.assertAlmostEqual(gain[210].item(), 0.4)
        self.assertTrue(torch.all(gain[225:855] == 1))
        self.assertTrue(torch.equal(output["waveform"][0, 0], output["waveform"][0, 1]))
        self.assertTrue(torch.all(self.audio["waveform"] == 1))

    def test_bypass_is_exact_even_after_a_valid_prefix(self):
        for enabled, windows in [(False, "0-1"), (True, ""), (True, "0-.2"),
                                 (True, "0-0.3,0.2-1.1"), (True, "0.8-0.2")]:
            result, used = self.apply(self.audio, enabled, windows, 25)
            self.assertIs(result, self.audio)
            self.assertFalse(used)
