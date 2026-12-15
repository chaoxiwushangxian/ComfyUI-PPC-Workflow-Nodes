import unittest
import numpy as np
from yunlu_nodes.fragment_check import temporal_check, centered_view, temporal_descriptor, PixelMismatch

class TemporalIdentityTests(unittest.TestCase):
    def test_advance_and_replay_outside_previous_range(self):
        rng = np.random.default_rng(933)
        plain = np.full((120,80),128,np.uint8)
        other = (128+rng.choice([-5,5],(120,80))).astype('uint8')
        for distance in (1,36,37,72,141,361,719,1439):
            for start,source in ((0,distance),(distance,0)):
                images=[plain]*(distance+1)
                images[source]=other
                with self.assertRaisesRegex(PixelMismatch, 'frame '+str(start)+' .* '+str(distance)+'$'):
                    temporal_check(images,[(start,other,5)])
                temporal_check(images,[])
    def test_no_matching_source(self):
        rng=np.random.default_rng(37)
        a=rng.integers(0,256,(120,80),dtype=np.uint8)
        b=rng.integers(0,256,(120,80),dtype=np.uint8)
        temporal_check([a]*73,[(0,b,5)])
    def test_lower_bounds(self):
        rng=np.random.default_rng(3)
        for _ in range(50):
            a,b=[centered_view(rng.integers(0,256,(120,80),dtype=np.uint8)) for j in range(2)]
            lower=np.abs(temporal_descriptor(a)-temporal_descriptor(b)).mean(axis=1)
            self.assertLessEqual(float(lower.max()),float(np.abs(a-b).mean())+.001)
