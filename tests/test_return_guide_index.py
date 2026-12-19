import unittest

from yunlu_nodes.return_guide_index import PPCReturnGuideIndex

try:
    import numpy as np
    import cv2
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "OpenCV unavailable")
class ReturnGuideTests(unittest.TestCase):
    def setUp(self):
        self.select = PPCReturnGuideIndex().choose
        self.frames = np.zeros((18, 480, 360, 3), np.float32)
        self.frames[:] = 0.17
        self.frames[:, 40:110, 150:210] = 0.52
        self.label = self.frames[-1].copy()
        cv2.putText(
            self.label,
            "ABCDEFG",
            (108, 365),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (1, 1, 1),
            2,
        )
        self.frames[9:] = self.label

    def pick(self, source="Locked camera", enabled=True):
        return self.select(self.frames, 17, source, enabled)[0]

    def test_clean_start(self):
        before = self.frames.copy()
        self.assertIn(self.pick(), range(2, 6))
        np.testing.assert_array_equal(before, self.frames)

    def test_explicit_text_and_scope(self):
        for source in (
            "",
            "keep captions",
            "on-screen text",
            "packaging",
            "logo",
            "原字幕",
            "标签",
            "证书",
            "原画文字",
            "first frame",
        ):
            self.assertEqual(self.pick(source), 17)
        self.assertEqual(self.pick(enabled=False), 17)

    def test_static_and_persistent_content(self):
        self.frames[:] = self.label
        self.assertEqual(self.pick(), 17)
        self.frames[:] = 0.2
        self.assertEqual(self.pick(), 17)

    def test_transient(self):
        self.frames[:16] = self.frames[0]
        self.assertEqual(self.pick(), 17)

    def test_object_change(self):
        self.frames[:8, 385:470, 130:230] = 0.7
        self.assertEqual(self.pick(), 17)

    def test_identity_change(self):
        self.frames[:8, 30:220, 100:235] = 0.9
        self.assertEqual(self.pick(), 17)

    def test_short_or_invalid(self):
        for end in (-1, 0, 9, 18):
            self.assertEqual(self.select(self.frames, end, "Static", True), (end,))
        self.frames[1, 1, 1] = np.nan
        self.assertEqual(self.pick(), 17)

    def test_off_center(self):
        self.frames[:] = np.roll(self.frames, 78, axis=2)
        self.assertEqual(self.pick(), 17)


if __name__ == "__main__":
    unittest.main()
