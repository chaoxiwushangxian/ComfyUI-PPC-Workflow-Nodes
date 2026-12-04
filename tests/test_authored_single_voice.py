import unittest

from ppc_workflow_nodes.audio_route import authored_single_voice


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
