import json
import unittest

from ppc_workflow_nodes.caption_box import PPCClosingReferenceSlot, PPCReferenceCaptionBox


class ClosingSlotTest(unittest.TestCase):
    def pick(self, first, last, enabled=True):
        prompt = (f"summary: <Picture 7>\ndetailed_description:\n[Shot 1] {first}\n"
                  f"[Shot 2] {last}\noverall_soundscape:\nMusic only.")
        return PPCClosingReferenceSlot().select(enabled, prompt)[0]

    def test_final_only_and_quoted_text(self):
        self.assertEqual(self.pick("<Picture 1> <d>say <Picture 7></d>", "<Picture 7>"), 7)
        self.assertEqual(self.pick("<Picture 1>", "<Picture 8>", False), 0)

    def test_reuse_or_ambiguous_assignment(self):
        for first, last in [("<Picture 7>", "<Picture 7>"), ("no reference", "<Picture 7>"),
                            ("<Picture 1>", "<Picture 7> <Picture 2>"),
                            ("<Picture 1>", "<Picture 10>")]:
            self.assertEqual(self.pick(first, last), 0)


class CaptionBoxTest(unittest.TestCase):
    def setUp(self):
        self.rows = {
            "a": {"text": "Start here", "bbox": [30, 340, 192, 360]},
            "b": {"text": "then go", "bbox": [199, 341, 350, 359]},
        }

    def pick(self, enabled=True):
        return PPCReferenceCaptionBox().select(
            enabled, "Start here, then go", json.dumps(self.rows), 400, 400)

    def test_exact_separated_footer(self):
        self.assertEqual(self.pick(), (True, 30, 340, 320, 20))
        self.assertFalse(self.pick(False)[0])

    def test_extra_word_and_nearby_packaging(self):
        self.rows["b"]["text"] += " now"
        self.assertFalse(self.pick()[0])
        self.rows["b"]["text"] = "then go"
        self.rows["c"] = {"text": "brand", "bbox": [124, 289, 254, 338]}
        self.assertFalse(self.pick()[0])

    def test_malformed_and_distant_fragments(self):
        self.rows["a"]["bbox"][2] = 135
        self.assertFalse(self.pick()[0])
        self.rows["a"]["bbox"] = None
        self.assertFalse(self.pick()[0])
