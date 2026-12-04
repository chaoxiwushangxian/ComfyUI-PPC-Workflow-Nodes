import unittest

from ppc_workflow_nodes.audio_route import authored_single_voice, grouped_voice_route


class AuthoredSingleVoiceTest(unittest.TestCase):
    def test_voice_and_picture_definition_with_murmured_line(self):
        prompt = (
            "<Subject 2> is the mother. Her voice identity is referenced by <Audio 2>. "
            "<Picture 1> is her identity and wardrobe reference.\nsummary:\n"
            "<Subject 2> (S2) murmurs to herself, pace: natural: <d>原句</d>"
        )
        segment = {"native_audio": True, "speaker_units": [{"voice": 2, "subject": 2}]}
        routed = authored_single_voice({"prompt": prompt}, segment, [1, 2])
        self.assertEqual(routed["voice"], 2)
        self.assertEqual(routed["prompt"], prompt.replace("<Audio 2>", "<Audio 1>"))
        for revised in (
            prompt.replace("is referenced", "is not referenced"),
            prompt.replace("<Subject 2> is", "<Subject 1> is"),
            prompt.replace("(S2)", "(S1)"),
            prompt + "\nBackground from <Audio 1>.",
        ):
            with self.subTest(prompt=revised):
                self.assertIsNone(authored_single_voice({"prompt": revised}, segment, [1, 2]))

    def test_repeated_role_summary_must_agree_with_both_subjects(self):
        roles = ("<Subject 1> is the young daughter: her voice is <Audio 2>.\n"
                 "<Subject 2> is the mother: her voice is <Audio 1>.\n")
        summary = "<Audio 1> is the mother's main voice timbre. <Audio 2> is the daughter's main voice timbre."
        segment = {"confirmed_group_voice_slots": [1, 2],
                   "speaker_units": [{"subject": "1", "voice": 2}, {"subject": "2", "voice": 1}]}
        prompt = roles + summary + "\ndetailed_description:\n"
        routed = grouped_voice_route({"prompt": prompt}, segment, [1, 2])
        self.assertEqual(routed["route_audio_slot_2"], 2)
        for bad in (prompt.replace("mother's", "daughter's"), prompt.replace("young daughter:", "mother:"),
                    prompt.replace("main voice timbre.", "background audio.")):
            with self.subTest(prompt=bad), self.assertRaises(ValueError):
                grouped_voice_route({"prompt": bad}, segment, [1, 2])
