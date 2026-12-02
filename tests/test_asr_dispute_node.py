import json
import unittest
from unittest.mock import patch

import torch

from yunlu_nodes.drama_exchange import NODE_CLASS_MAPPINGS
from yunlu_nodes.drama_exchange.asr_dispute_node import locate_dispute
from yunlu_nodes.drama_exchange.verified_tail import final_cut


MODULE = "yunlu_nodes.drama_exchange.asr_dispute_node"
SCRIPT = "请收伞。\n路还远。"
CHARS = "请收伞路还远"
PRIMARY = "请收伞路还圆"
TIMES = [[100, 250], [250, 400], [400, 600], [900, 1100], [1100, 1250], [1250, 1500]]


class SingleCharacterASRReviewTest(unittest.TestCase):
    def setUp(self):
        self.node = NODE_CLASS_MAPPINGS["PPCSingleCharacterASRReview"]()
        self.pcm = torch.linspace(-1, 1, 2000).reshape(1, 1, -1)
        self.audio = {"waveform": self.pcm, "sample_rate": 1000}

    def review(self, text=PRIMARY, times=TIMES, audio=None):
        record = {"text": text, "timestamp": times}
        output, = self.node.review(SCRIPT, json.dumps(record), self.audio if audio is None else audio)
        return json.loads(output)

    def test_only_original_pcm_window_is_sent_without_text_and_source_is_unchanged(self):
        original = self.pcm.clone()
        with patch(MODULE + ".transcribe_window", return_value="路还远。") as blind:
            result = self.review()
        self.assertEqual(result["state"], "supported_by_window")
        self.assertEqual((result["line"], result["character"]), (2, 3))
        self.assertEqual((result["start_sample"], result["stop_sample"]), (750, 1850))
        self.assertEqual(len(result["window_pcm_sha256"]), 64)
        blind.assert_called_once()
        args, kwargs = blind.call_args
        self.assertEqual(len(args), 2)
        self.assertEqual(args[1], 1000)
        self.assertFalse(kwargs)
        torch.testing.assert_close(torch.from_numpy(args[0]), original[0, 0, 750:1850])
        self.assertTrue(torch.equal(self.pcm, original))
        # A review report never changes the existing full-script delivery gate.
        self.assertFalse(final_cut(SCRIPT, PRIMARY, 1.5, 2, 48, 24).deliver)
        self.assertEqual(self.node.RETURN_TYPES, ("STRING",))

    def test_bad_clip_controls_and_extra_words_never_call_independent_asr(self):
        with patch(MODULE + ".transcribe_window") as blind:
            for text in ("请收伞路还", "请收伞路还远啊", "快收伞路还圆"):
                with self.subTest(text=text):
                    self.assertEqual(self.review(text)["state"], "review")
            self.assertEqual(self.review(CHARS)["state"], "no_dispute")
            for times in (
                TIMES[:-1],
                TIMES[:-1] + [[800, 1500]],
                TIMES[:-1] + [[1250, 2500]],
                TIMES[:-1] + [[True, 1500]],
            ):
                self.assertEqual(self.review(times=times)["state"], "review")
        blind.assert_not_called()

    def test_independent_mismatch_or_unavailable_model_stays_under_review(self):
        for value in ("路还圆。", "路还远啊。", "路还。", ""):
            with self.subTest(text=value), patch(MODULE + ".transcribe_window", return_value=value) as blind:
                self.assertEqual(self.review()["state"], "review")
                blind.assert_called_once()
        with patch(MODULE + ".transcribe_window", side_effect=FileNotFoundError):
            result = self.review()
        self.assertEqual((result["state"], result["error_type"]), ("review", "FileNotFoundError"))
        with patch(MODULE + ".transcribe_window") as blind:
            self.assertEqual(self.review(audio={"waveform": torch.zeros_like(self.pcm), "sample_rate": 1000})["state"],
                             "review")
        blind.assert_not_called()

    def test_script_variants_keep_original_character_clock_and_blind_comparison(self):
        script = "这阵风。\n小陶对我说再见上楼。"
        mixed = "這陣风小濤對我说再見上樓"
        stamps = [[index * 100, index * 100 + 60] for index in range(len(mixed))]
        primary = json.dumps({"text": mixed, "timestamp": stamps})
        located = locate_dispute(script, primary, 2000)
        self.assertEqual((located["line"], located["character"]), (2, 2))
        self.assertEqual((located["start_ms"], located["end_ms"]), (280, 1510))
        with patch(MODULE + ".transcribe_window", return_value="小陶對我说再見上樓。") as blind:
            result = json.loads(self.node.review(script, primary, self.audio)[0])
            self.assertEqual(result["state"], "supported_by_window")
            self.assertEqual((result["start_sample"], result["stop_sample"]), (280, 1510))
            blind.assert_called_once()
        with patch(MODULE + ".transcribe_window", return_value="小濤對我说再見上樓。"):
            result = json.loads(self.node.review(script, primary, self.audio)[0])
            self.assertEqual(result["state"], "review")

    def test_equivalence_does_not_merge_real_substitutions_or_hide_extra_words(self):
        script = "这阵风很紧。对。"
        matching = "這陣风很緊對"
        stamps = [[index * 100, index * 100 + 60] for index in range(len(matching))]
        with patch(MODULE + ".transcribe_window") as blind:
            primary = {"text": matching, "timestamp": stamps}
            self.assertEqual(json.loads(self.node.review(script, json.dumps(primary), self.audio)[0])["state"],
                             "no_dispute")
            for heard in (matching[:-1], matching + "啊", "這陣雨很暖對"):
                primary["text"] = heard
                self.assertEqual(json.loads(self.node.review(script, json.dumps(primary), self.audio)[0])["state"],
                                 "review")
        dispute = locate_dispute(script, json.dumps({"text": "這陣风很暖對", "timestamp": stamps}), 2000)
        self.assertEqual((dispute["state"], dispute["character"]), ("localized", 5))
        blind.assert_not_called()
