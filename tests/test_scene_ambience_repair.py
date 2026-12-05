import json
import unittest

import torch

from yunlu_nodes.scene_ambience_repair import PPCSceneAmbienceRepair


class SceneAmbienceRepairTests(unittest.TestCase):
    def setUp(self):
        self.audio = {"waveform": torch.rand(1, 2, 2000), "sample_rate": 1000}
        self.plan = {"mode": "without_voice", "segments": [
            {"shot": i, "output_start": i*24, "keep_count": 24, "visual_only": True}
            for i in range(2)
        ]}
        self.source = ("detailed_description:\n[Shot 1] <Picture 1>\n"
                       "[Shot 2] <Picture 1> Room tone continues from Shot 1.\n"
                       "overall_soundscape:\nRoom tone.")
        self.call = PPCSceneAmbienceRepair().repair

    def test_repeat_scene_supplies_short_window_and_preserves_tail(self):
        result, used = self.call(self.audio, True, self.source, json.dumps(self.plan), "0.0-0.8")
        self.assertTrue(used)
        before, after = self.audio["waveform"], result["waveform"]
        self.assertEqual(before.shape, after.shape)
        self.assertTrue(torch.equal(before[..., 1100:], after[..., 1100:]))
        self.assertFalse(torch.equal(before[..., :700], after[..., :700]))

    def test_no_clean_donor_or_no_speech_is_exact_bypass(self):
        separate = self.source.replace("Room tone continues from Shot 1.", "")
        for enabled, source, window in [(True, separate, "0.0-1.0"),
                                        (True, self.source, ""),
                                        (False, self.source, "0.0-0.2"),
                                        (True, self.source, "bad")]:
            result, used = self.call(self.audio, enabled, source, json.dumps(self.plan), window)
            self.assertFalse(used)
            self.assertIs(result, self.audio)
