import builtins
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from yunlu_nodes.drama_exchange.export_check_node import PPCVerifyNativeExport


class NativeExportTest(unittest.TestCase):
    rate = 16000
    fps = 24

    def setUp(self):
        self.source_words = "look here"
        self.film_words = "opening look here"
        self.source_asr = {"text": self.source_words, "timestamp": [[0, 500], [500, 1000]]}
        rng = np.random.default_rng(8)
        self.source = rng.uniform(-0.2, 0.2, self.rate).astype(np.float32)
        self.lead = rng.uniform(-0.2, 0.2, self.rate // 4).astype(np.float32)
        self.silence = np.zeros(self.rate, dtype=np.float32)

    def check(self, film=None, *, frames=54, hold=0.5, source_asr=None, recognized=None):
        if film is None:
            film = np.concatenate((self.lead, self.source, self.silence))

        def batch(samples):
            return {"waveform": torch.from_numpy(samples)[None, None], "sample_rate": self.rate}

        ready, evidence = PPCVerifyNativeExport().verify(
            self.source_words,
            json.dumps(self.source_asr if source_asr is None else source_asr),
            self.film_words,
            json.dumps({"text": self.film_words if recognized is None else recognized}),
            batch(self.source),
            batch(film),
            torch.empty(frames, 1, 1, 3),
            self.fps,
            hold,
        )
        return ready, json.loads(evidence)

    def test_maps_source_word_end_onto_export(self):
        ready, evidence = self.check()
        self.assertTrue(ready)
        self.assertAlmostEqual(evidence["word_end"], 1.25)
        self.assertAlmostEqual(evidence["hold"], 1.0)

    def test_explicit_one_second_requires_full_audio_and_video_hold(self):
        self.assertTrue(self.check(hold=1.0)[0])
        self.assertFalse(self.check(hold=1.0, frames=53)[0])
        short_audio = np.concatenate((self.lead, self.source, self.silence[:-1]))
        self.assertFalse(self.check(short_audio, hold=1.0)[0])
        self.assertTrue(self.check(hold=0.5, frames=53)[0])

    def test_rejects_clipped_final_word_even_when_asr_text_is_complete(self):
        clipped = np.concatenate((self.lead, self.source[:12000], self.silence))
        self.assertFalse(self.check(clipped)[0])

    def test_rejects_repeated_source_match(self):
        repeat = np.concatenate((self.lead, self.source, self.lead, self.source, self.silence))
        ready, evidence = self.check(repeat, frames=84)
        self.assertFalse(ready)
        self.assertEqual(evidence["reason"], "utterance match ambiguous")

    def test_rejects_invalid_source_timestamps(self):
        for stamps in (
            [[0, 500], [499, 1000]],
            [[0, 500], [500, 500]],
            [[0, 500], [500, float("nan")]],
            [[0, 500], [500, 1500]],
            [[0, 500], [500, 1e308]],
            [[0, 1000]] * 3,
        ):
            with self.subTest(stamps=stamps):
                self.assertFalse(self.check(source_asr={**self.source_asr, "timestamp": stamps})[0])

    def test_rejects_missing_or_extra_asr_words(self):
        self.assertFalse(self.check(recognized="opening look")[0])
        self.assertFalse(self.check(recognized="opening look here again")[0])
        self.assertFalse(self.check(source_asr={**self.source_asr, "text": "look"})[0])

    def test_missing_scipy_blocks_verification(self):
        real_import = builtins.__import__

        def without_scipy(name, *args, **kwargs):
            if name.startswith("scipy"):
                raise ModuleNotFoundError(name)
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_scipy):
            ready, evidence = self.check()
        self.assertFalse(ready)
        self.assertIn("SciPy unavailable", evidence["reason"])


if __name__ == "__main__":
    unittest.main()
