import unittest
import torch
from yunlu_nodes.audio_peak_limiter import PPCAudioPeakLimiter


class IsolatedBurstTests(unittest.TestCase):
    def test_opt_in_only_and_preserve_other_channels(self):
        node = PPCAudioPeakLimiter()
        self.assertFalse(node.INPUT_TYPES()['optional']['suppress_isolated_bursts'][1]['default'])
        for rate in (16000, 22050, 24000, 44100, 48000):
            x = torch.zeros(6, 2, rate)
            i = rate // 3
            n = rate // 30
            tone = lambda hz, size: .3 * torch.sin(torch.arange(size) * (6.283185 * hz / rate))
            x[:, :, i:i+n] = tone(5700, n)
            x[1, :, i:i+n] = tone(370, n)
            x[2, :, i:i+3*n] = tone(5700, 3*n)
            x[3, 0, i-2*n:i-n] = .12
            x[4, 1, i:i+n] = tone(800, n)
            x[5, :, i+2*n:i+3*n] = .002
            original = x.clone()
            audio = dict(sample_rate=rate, waveform=x, extra=42)
            self.assertIs(node.limit(audio)[0], audio)
            out = node.limit(audio, suppress_isolated_bursts=True)[0]
            self.assertEqual(out['extra'], 42)
            self.assertEqual(out['waveform'].shape, x.shape)
            self.assertTrue(torch.equal(original, x))
            self.assertFalse(out['waveform'][0].any())
            self.assertTrue(torch.equal(out['waveform'][1:], x[1:]))

    def test_short_inputs_and_low_rate_untouched(self):
        for rate, size in [(8000, 8000), (24000, 2), (48000, 0)]:
            audio = dict(sample_rate=rate, waveform=torch.zeros(1, 1, size))
            self.assertIs(PPCAudioPeakLimiter().limit(audio, suppress_isolated_bursts=True)[0], audio)
