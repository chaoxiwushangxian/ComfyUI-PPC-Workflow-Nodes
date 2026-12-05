import json
import unittest

from ppc_workflow_nodes.parser import build_parser_result


class OffscreenNarratorTest(unittest.TestCase):
    def parse(self, recap, enabled=True):
        prompt = ("subject_definitions:\n<Subject 1>: a pair of hands.\n"
                  "The off-screen narrator (S2), voice identity referenced by <Audio 1>.\n"
                  "retention_analysis:\n" + recap + "\ndetailed_description:\n"
                  "[Shot 1]\nThe narrator (S2) says: <d>[Chinese]你好</d>")
        return build_parser_result(json.dumps({"prompt": prompt, "audios": [1, 2]}),
                                   scene_scope_contract=True, bind_offscreen_narrator=enabled)

    def test_visual_background_and_separate_music(self):
        recap = ("Keep the background from the photograph, music from <Audio 2>, "
                 "and the off-screen narrator voice identity from <Audio 1>.")
        self.assertEqual(self.parse(recap)["rows"][0]["voice"], 1)
        self.assertEqual(self.parse(recap, False)["mode"], "without_voice")

    def test_repeated_slot_as_background_is_not_silently_promoted(self):
        recap = ("Background music from <Audio 1> and <Audio 2>, "
                 "and the off-screen narrator voice identity from <Audio 1>.")
        self.assertEqual(self.parse(recap)["mode"], "without_voice")
