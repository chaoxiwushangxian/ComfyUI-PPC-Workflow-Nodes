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

    def test_bracket_headers_keep_crlf_body_and_audio_labels(self):
        prompt = ("【镜头1｜0–4秒】\r\n  抬手。<d>A：等等！</d>\r\n"
                  "【镜头2｜4–8秒】\r\n\r\n  落座。<d>B：好的。</d>\r\n声音归属：B。")
        expected = ("[Shot 1]\r\n  抬手。<d>A：等等！</d>\r\n"
                    "[Shot 2] At 00:04.000, the camera cuts to\r\n\r\n"
                    "  落座。<d>B：好的。</d>\r\n声音归属：B。")
        self.assertEqual(self.node.compile(prompt, 8), (expected,))
        self.assertEqual(self.node.compile(expected, 8), (expected,))

    def test_colon_ingress_drops_one_separator_and_preserves_body_punctuation(self):
        prompt = ("镜头1（0-3秒）：动作：开门！\n"
                  "镜头2（3-6秒）:  B：<d>「请进！」</d>。")
        expected = ("[Shot 1] 动作：开门！\n"
                    "[Shot 2] At 00:03.000, the camera cuts to  B：<d>「请进！」</d>。")
        self.assertEqual(self.node.compile(prompt, 6), (expected,))

    def test_mixed_headers_can_compile_as_one_continuous_timeline(self):
        prompt = f"【镜头1｜0–1.250秒】\n风铃响。\n{self.second}"
        expected = ("[Shot 1]\n风铃响。\n"
                    "[Shot 2] At 00:01.250, the camera cuts to <d>快走。</d>")
        self.assertEqual(self.node.compile(prompt, 3), (expected,))

    def test_new_header_formats_leave_invalid_or_incomplete_scripts_intact(self):
        first = "【镜头1｜0–3秒】\n抬手。"
        second = "镜头2（3-6秒）：落座。"
        for source, duration in (
            (first, 3),
            (second.replace("镜头2（3-6", "镜头1（0-6"), 6),
            (f"{first}\n{second}", 7),
            (f"{first}\n{second.replace('镜头2', '镜头3')}", 6),
            (f"{first}\n{second.replace('3-6', '4-6')}", 6),
            (f"{first.replace('】', '')}\n{second}", 6),
            (f"{first}\n{second}\n【镜头3｜未定】", 6),
            (f"{first}\n{second.replace('落座。', '')}", 6),
            (f"{first.replace('】', '】同行正文')}\n{second}", 6),
            (f"{first}\n{second}\n[Shot 3] Native.", 6),
        ):
            with self.subTest(source=source, duration=duration):
                self.assertEqual(self.node.compile(source, duration), (source,))
