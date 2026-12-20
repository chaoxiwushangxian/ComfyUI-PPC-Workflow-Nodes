import unittest

import torch

from yunlu_nodes.bounded_audio_repeat import PPCBoundedAudioRepeat


class TestBoundedAudioRepeat(unittest.TestCase):
    def setUp(self):
        self.run_node = PPCBoundedAudioRepeat().repeat

    def test_exact_samples(self):
        for channels in (1, 2, 4):
            for length in (0, 1, 21, 1024):
                w = torch.arange(4 * channels * length, dtype=torch.float32).reshape(2, channels, 2*length)[..., ::2]
                data = dict(waveform=w, sample_rate=32000)
                ref = w.repeat(1, 2 if channels == 1 else 1, 1)
                for _ in range(7):
                    ref = torch.cat([ref, ref], dim=2)
                for seconds in (1.5/32000, 2.5/32000, .125, .455, 5):
                    out, = self.run_node(data, seconds)
                    self.assertEqual(out['sample_rate'], 32000)
                    self.assertTrue(torch.equal(out['waveform'], ref[..., :round(32000*seconds)]))

    def test_invalid(self):
        data = dict(waveform=torch.ones(1, 2, 30), sample_rate=44100)
        for duration in (float('inf'), float('nan'), 0, -2, 1e-7):
            with self.assertRaises(ValueError):
                self.run_node(data, duration)
        for copies in (True, 1, 129, 2.0):
            with self.assertRaises(ValueError):
                self.run_node(data, .1, copies)

    def test_no_audio(self):
        self.assertEqual(self.run_node(None, .5), (None,))

    def test_finite_cap_and_independence(self):
        wav = torch.zeros(1, 1, 256)
        for duration, count in ((.001, 32), (1., 768)):
            result, = self.run_node(dict(waveform=wav, sample_rate=32000), duration, 3)
            self.assertEqual(result['waveform'].shape, (1, 2, count))
            result['waveform'][0, 0, 0] = 1
            self.assertEqual(result['waveform'][0, 1, 0], 0)
            self.assertEqual(wav.sum(), 0)
