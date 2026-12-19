import unittest

import numpy as np
import torch

from yunlu_nodes.single_speaker_pause import (
    PPCSingleSpeakerPauseContact,
    envelope,
    motion_levels,
    pairs,
)


class TestSingleSpeakerPause(unittest.TestCase):
    def test_pause(self):
        n, h, w = 24, 112, 112
        x = torch.zeros(n, h, w, 3)
        x[:8] = 0.7
        original = x.clone()
        a = torch.full((1, 1, 24000), 0.2)
        a[:, :, 8000:16000] = 0
        audio = {"waveform": a, "sample_rate": 24000}

        def face(opened):
            p = np.full((478, 2), 56, dtype=float)
            p[33] = [28, 30]
            p[263] = [84, 30]
            p[61] = [41, 56]
            p[291] = [71, 56]
            p[1] = [56, 40]
            p[0] = [56, 50]
            p[17] = [56, 62]
            p[14, 1] += 5 if opened else 0
            return {"landmarks_xy": p}

        def call(frames):
            return PPCSingleSpeakerPauseContact().apply(
                x, audio, {"frames": frames, "image_size": (h, w)}, 24.0
            )

        frames = [[face(i >= 8)] for i in range(n)]
        y, num = call(frames)
        # An abrupt cut between solid white and black must bypass all editing.
        assert num == 0 and torch.equal(y, original)
        x[:8] = 0
        x[:8, 52:60, 46:66] = 0.7
        original = x.clone()
        y, num = call(frames)
        assert num >= 8 and y[12, 56, 56, 0] > 0.35
        assert float(y[12, 56, 56, 0]) > float(y[9, 56, 56, 0])
        # Temporal interpolation can affect neighbours, but never the whole frame.
        assert (
            torch.equal(x, original)
            and torch.equal(y[:5], x[:5])
            and torch.equal(y[19:], x[19:])
        )
        assert torch.equal(y[:, :15], x[:, :15])
        for other in [
            frames[:12] + [[]] + frames[13:],
            frames[:7] + [[]] + frames[8:],
            frames[:9] + [[face(True), face(True)]] + frames[10:],
            [[face(True)]] * n,
            [[face(False)]] * n,
        ]:
            assert call(other)[1] == 0
        a.fill_(0.15)
        assert call(frames)[1] == 0
        a[:, :, 10000:12000] = 0
        assert call(frames)[1] == 0
        a.zero_()
        assert call(frames)[1] == 0

    def test_rates_and_shift(self):
        for sr in [16000, 24000, 48000]:
            for fps in [24, 25, 30, 50]:
                for start in [0.7, 1.5]:
                    wave = np.full((1, 2, 3 * sr), 0.1)
                    wave[:, :, round(sr * start) : round(sr * (start + 0.4))] = 0
                    y = envelope(wave, sr, fps, 3 * fps)
                    t = (np.flatnonzero(y) + 0.5) / fps
                    self.assertGreater(y.max(), 0.8)
                    self.assertTrue(t.min() >= start and t.max() <= start + 0.4)

    def test_rest_shape_and_gaps(self):
        def face(gap):
            p = np.full((478, 2), 56, dtype=float)
            p[33] = [28, 30]
            p[263] = [84, 30]
            p[61] = [41, 56]
            p[291] = [71, 56]
            p[1] = [56, 40]
            p[0] = [56, 50]
            p[17] = [56, 62]
            p[14, 1] += gap
            return p

        points = [face(10) for i in range(96)]
        levels = np.r_[np.zeros(20), np.ones(50), np.zeros(26)]
        y = motion_levels(points, levels, 24)
        self.assertTrue(np.allclose(y[30:60], 1))
        self.assertTrue(np.allclose(y[20:70], y[20:70][::-1]))
        self.assertFalse(pairs(points, y))
        points[3] = face(0)
        self.assertEqual(len(pairs(points, y)), 50)
        points[14] = None
        self.assertFalse(pairs(points, y))
        self.assertFalse(pairs([face(0)] * 96, y))

    def test_invalid_inputs(self):
        node = PPCSingleSpeakerPauseContact()
        x = torch.ones(24, 60, 60, 3)
        meta = {"frames": [[]] * 24, "image_size": (60, 60)}
        a = {"sample_rate": 16000, "waveform": torch.zeros(1, 1, 16000)}
        with self.assertRaises(ValueError):
            node.apply(x, a, dict(meta, frames=[]), 24.0)
        self.assertIs(node.apply(x, a, meta, 0)[0], x)
        self.assertIs(node.apply(x, a, meta, 30)[0], x)
        a["waveform"][0, 0, 0] = float("nan")
        self.assertIs(node.apply(x, a, meta, 24)[0], x)
