import unittest

from yunlu_nodes.h3_timed_shot_headers import PPCH3TimedShotHeaders


class H3TimedShotHeadersTest(unittest.TestCase):
    def setUp(self):
        self.node = PPCH3TimedShotHeaders()
        self.first = "镜头1（0–1.250秒）｜伞落下。"
        self.second = "镜头2（1.250–3秒）｜<d>快走。</d>"

    def test_changes_only_heading_spans_and_is_idempotent(self):
        prompt = f"说明 <Picture 1>\r\n{self.first}\r\n{self.second}\r\n环境声原样。"
        expected = ("说明 <Picture 1>\r\n[Shot 1] 伞落下。\r\n"
                    "[Shot 2] At 00:01.250, the camera cuts to <d>快走。</d>\r\n环境声原样。")
        self.assertEqual(self.node.compile(prompt, 3.0), (expected,))
        self.assertEqual(self.node.compile(expected, 3.0), (expected,))

    def test_non_contiguous_native_or_incomplete_scripts_pass_unchanged(self):
        both = f"{self.first}\n{self.second}"
        for text, duration in (
            (self.first, 1.25),
            (both, 3.01),
            (both, float("nan")),
            (both, float("inf")),
            (both.replace("1.250–3", "1.500–3"), 3),
            (both.replace("1.250–3", "1–3"), 3),
            (both.replace("0–1.250", "0.1–1.250"), 3),
            (both.replace("镜头2", "镜头3"), 3),
            (both.replace("镜头2", "镜头二"), 3),
            (both + "\n镜头3（未定）", 3),
            (both + "\n镜头三（未定）", 3),
            (both + "\n[Shot 3] Native.", 3),
            (both.replace("<d>快走。</d>", ""), 3),
        ):
            with self.subTest(text=text, duration=duration):
                self.assertEqual(self.node.compile(text, duration), (text,))
