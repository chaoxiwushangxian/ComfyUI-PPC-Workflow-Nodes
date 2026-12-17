import unittest

import cv2
import numpy as np

from yunlu_nodes.bridge import _channel_peak


class BridgePeakParity(unittest.TestCase):
    def test_channel_max_and_blurred_peak(self):
        rng = np.random.default_rng(651)
        for h, w in ((256, 256), (257, 399), (480, 832), (1216, 672),
                     (672, 1216), (720, 1280)):
            for channels in (2, 3, 4):
                a = rng.integers(0, 256, (h, w, channels), dtype=np.uint8)
                for b in (a, 255 - a, np.roll(a, 1, axis=0), np.zeros_like(a)):
                    with self.subTest(shape=a.shape):
                        delta = cv2.absdiff(a, b)
                        expected = delta.max(axis=2).astype('f')
                        actual = _channel_peak(delta)
                        self.assertEqual(actual.dtype, expected.dtype)
                        np.testing.assert_array_equal(actual, expected)
                        size = max(16, round(min(h, w) * .05))
                        kernel = (size, size)
                        np.testing.assert_array_equal(cv2.blur(actual, kernel),
                                                      cv2.blur(expected, kernel))
