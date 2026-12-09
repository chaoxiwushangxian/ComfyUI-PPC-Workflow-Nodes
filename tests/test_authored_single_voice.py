import json
import unittest

from ppc_workflow_nodes.audio_route import (
    PPCFixed7801602,
    VISUAL_ONLY_CUE,
    authored_single_voice,
    grouped_voice_route,
)
from ppc_workflow_nodes.minimum_delivery import SPOKEN_DEFAULT_PACING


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
        for prefix in ("  ", "\t", "- ", "  - "):
            with self.subTest(prefix=prefix):
                formatted = prefix + prompt
                routed = authored_single_voice({"prompt": formatted}, segment, [1, 2])
                self.assertEqual(routed["voice"], 2)
                self.assertEqual(routed["prompt"], formatted.replace("<Audio 2>", "<Audio 1>"))
        for revised in (
            prompt.replace("is referenced", "is not referenced"),
            prompt.replace("<Subject 2> is", "<Subject 1> is"),
            prompt.replace("(S2)", "(S1)"),
            prompt + "\nBackground from <Audio 1>.",
            "- " + prompt.replace("<Subject 2> is", "<Subject 1> is"),
            "  - " + prompt + "\nBackground from <Audio 1>.",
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

    def test_plain_heading_voice_clause_requires_matching_alias_and_unique_assignment(self):
        from ppc_workflow_nodes.parser import plain_voice_declaration
        line = ("Subject 1 — the woman from <Picture 1> wears charcoal, never purple; "
                "she is (S1), voice identity referenced by <Audio 1>. Her hair is tied back.")
        self.assertEqual(plain_voice_declaration(line), ("1", 1))
        for changed in (line.replace("(S1)", "(S2)"), line.replace("referenced", "not referenced"),
                        line + " Never use this voice.", line + " Play <Audio 2>."):
            with self.subTest(changed=changed):
                self.assertIsNone(plain_voice_declaration(changed))

class VisualVoiceReferenceTest(unittest.TestCase):
    source = (
        "subject_definitions:\n"
        "<Subject 1> is a woman; her fixed speaking source is (S1), with voice identity referenced by <Audio 1>.\n"
        "<Subject 2> is a second woman; her fixed speaking source is (S2), with voice identity referenced by <Audio 2>.\n"
        "summary:\n"
        "Two people sit in a room.\n"
        "detailed_description:\n[Shot 1] Both sit with their mouths closed.\n"
        "overall_soundscape:\nKeep the room tone and coat rustle.\nnon_diegetic_music:\nNone."
    )
    prompt = (
        "detailed_description:\nBoth sit with their mouths closed.\n"
        + SPOKEN_DEFAULT_PACING + "\n"
        "overall_soundscape:\n" + VISUAL_ONLY_CUE + "\n"
        "Quiet, clean indoor room tone throughout, with clear foreground dialogue and no commercial background music.\n"
        "Keep coat rustle.\nnon_diegetic_music:\nNone."
    )

    def route(self, prompt=None, source=None, enabled=True, **details):
        segment = {"visual_only": True, "native_audio": True, "speaker_units": [], "text": "", **details}
        env = {"inventory": {"audios": [1, 2]}, "source": self.source if source is None else source}
        payload = {"prompt": self.prompt if prompt is None else prompt, "route_slot_1": 9}
        result, _, error = PPCFixed7801602().run(
            json.dumps(payload), json.dumps({"segment": segment, "env": env}),
            isolate_visual_voice_references=enabled,
        )
        self.assertFalse(error, result)
        result = json.loads(result)
        self.assertEqual(result["route_slot_1"], 9)
        slots = [result[f"route_audio_slot_{i}"] for i in (1, 2, 3)]
        return result["prompt"], slots

    def test_explicit_silent_interval_clears_both_dedicated_voices(self):
        revised, slots = self.route()
        self.assertEqual(slots, [0, 0, 0])
        self.assertNotIn("foreground dialogue", revised)
        self.assertNotIn(SPOKEN_DEFAULT_PACING, revised)
        self.assertIn(VISUAL_ONLY_CUE, revised)
        self.assertIn("room tone throughout", revised)
        self.assertIn("Keep coat rustle.", revised)
        self.assertIn("non_diegetic_music:\nNone.", revised)

    def test_timbre_only_subject_declaration_in_a_silent_interval(self):
        actual_style = (
            "Subject 1 is the on-screen woman and speaker. She is (S1), with voice identity "
            "referenced by <Audio 1>, used only as her voice-timbre reference and not as source dialogue. "
            "<Picture 1> is a room reference."
        )
        source = self.source.replace(self.source.splitlines()[1], actual_style, 1)
        revised, slots = self.route(source=source)
        self.assertEqual(slots, [0, 0, 0])
        self.assertIn("Keep coat rustle.", revised)
        for alternate in (
            source.replace("She is (S1)", "She is (S2)"),
            source.replace("used only", "also used"),
            source.replace("not as source dialogue", "as source dialogue"),
            source + "\nPlay the uploaded audio.",
            source + "\nUse <Audio 1> for ambience.",
        ):
            with self.subTest(alternate=alternate):
                self.assertEqual(self.route(source=alternate), (self.prompt, [1, 2, 0]))
        for segment in ({"visual_only": False}, {"text": "旁白"}, {"guide_enabled": True}):
            with self.subTest(segment=segment):
                self.assertEqual(self.route(source=source, **segment), (self.prompt, [1, 2, 0]))

    def test_default_and_speech_intervals_retain_references(self):
        for options in ({"enabled": False}, {"visual_only": False}, {"text": "原句"},
                        {"speaker_units": [{"subject": 1, "voice": 1}]}, {"guide_enabled": True},
                        {"prompt": self.prompt + "\n<d>原句</d>"}, {"continuation": True},
                        {"prompt": self.prompt.replace(VISUAL_ONLY_CUE, "Quiet.")}):
            with self.subTest(options=options):
                self.assertEqual(self.route(**options), (options.get("prompt", self.prompt), [1, 2, 0]))

    def test_non_voice_or_ambiguous_audio_uses_keep_their_existing_route(self):
        for source in (
            self.source + "\nUse <Audio 2> as music.",
            self.source.replace("source is (S2)", "source is (S1)"),
            self.source.replace("identity referenced by <Audio 2>", "identity referenced by <Audio 1>"),
            self.source + "\nLoop the uploaded recording.",
            self.source.replace("with voice identity referenced by <Audio 2>.", "with no reference."),
        ):
            with self.subTest(source=source):
                self.assertEqual(self.route(source=source), (self.prompt, [1, 2, 0]))
        prompt = self.prompt + "\nKeep <Audio 1> playing."
        self.assertEqual(self.route(prompt=prompt), (prompt, [1, 2, 0]))
