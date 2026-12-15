import unittest
import numpy as np
from yunlu_nodes.fragment_check import color_check, PixelMismatch

class ColorOrderTests(unittest.TestCase):
    def test_colour_only_edges(self):
        gray = np.full((12,8,3),110,np.uint8)
        tint = np.full_like(gray,[120,105,110])
        for indices in ([0],[1,2,3,4],[13,14]):
            data=[(gray,gray)]*15
            data[8]=(tint,tint)
            for k in indices:data[k]=(gray,tint)
            with self.assertRaises(PixelMismatch):
                color_check(data)

    def test_bias_and_stable_change(self):
        gray = np.full((12,8,3),110,np.uint8)
        tint = np.full_like(gray,[120,105,110])
        color_check([(gray,tint)]*10+[(tint,tint)])
        color_check([(gray,gray)]*10+[(tint,tint)]*8)
        color_check([(gray,gray)]*10+[(gray,tint)])

    def test_matching_mean_is_not_spatial_evidence(self):
        a = np.full((12,8,3),110,np.uint8)
        b = np.full_like(a,[120,105,110])
        c = b.copy()
        c[:6]+=40
        c[6:]-=40
        color_check([(a,a)]*8+[(a,b),(a,a),(c,c)])
