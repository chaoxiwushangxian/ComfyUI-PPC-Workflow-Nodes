import unittest
import numpy as np
import cv2
from yunlu_nodes import motion

class MotionParity(unittest.TestCase):
    def test_pair_grid_and_pixels(self):
        rng = np.random.default_rng(816)
        for h, w in [(120,160), (177,129), (144,144), (304,168)]:
            grid = motion._grid(h,w)
            original = np.indices((h,w),dtype='f')[::-1].transpose(1,2,0).copy()
            a = rng.integers(0,256,(h,w,3),dtype=np.uint8)
            for b in (a, np.roll(a,3,axis=0), 255-a):
                sample = motion.pair(a,b,grid)
                x,y = [cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(w//2,h//2),
                                  interpolation=cv2.INTER_AREA) for im in (a,b)]
                flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
                p,q = [cv2.resize(f,(w,h))*2 for f in (flow.calc(x,y,None),flow.calc(y,x,None))]
                def warp(im,m):
                    return cv2.remap(im,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                def side(d,other):
                    return 1/(1+np.square(d+warp(other,original+d)).sum(2))
                c,e = side(p,q),side(q,p)
                for t in (0, .125, .25, 1/3, .5, .75, 1):
                    m = original-t*warp(p,original-t*p)
                    n = original-(1-t)*warp(q,original-(1-t)*q)
                    l,r = warp(c,m)*(1-t),warp(e,n)*t
                    weight = (l/(l+r+1e-10))[:,:,None]
                    expected = np.rint(warp(a,m)*weight+warp(b,n)*(1-weight)).astype(np.uint8)
                    np.testing.assert_array_equal(sample(t),expected)
                np.testing.assert_array_equal(grid,original)
