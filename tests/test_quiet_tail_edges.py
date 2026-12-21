import unittest
import numpy as np
from yunlu_nodes import quiet_tail as q


class BedEdgeTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.random.default_rng(9).normal(0, .009, (112000, 2)).astype(np.float32)

    def search(self, gap=2.29, prompt="", refine=True):
        return q.findbed(self.audio, [0, 3.5], [[(0, .624)], [(gap, 3.5)]],
                         [{"prompt": prompt}], edges_only=refine)

    def test_between_scan_points(self):
        self.assertIsNone(self.search(refine=False))
        self.assertTrue(.854 <= self.search() / q.rate <= .86)

    def test_insufficient_space(self):
        self.assertIsNone(self.search(2.28))

    def test_protected_action(self):
        self.assertIsNone(self.search(prompt="footsteps on gravel"))

    def test_empty_audio(self):
        self.audio.fill(0)
        self.assertIsNone(self.search())

    def test_both_detectors(self):
        for width in range(1, 49):
            t = .75 + width / 1000
            starts = list(q._bed_edges(0, 4, [[(0, .52)], [(t + 1.43, 4)]]))
            self.assertEqual(len(starts), 1)
            self.assertTrue(.75 <= starts[0] <= t)
