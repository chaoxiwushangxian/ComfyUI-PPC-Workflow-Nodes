import json
import unittest

from ppc_workflow_nodes.parser import PPCStoryboardParser, build_parser_result
from ppc_workflow_nodes.refmod_consumer import (
    PPCRefModMultiWindow,
    PPCRefModSingle,
    _vip_single_authored_prompt,
)


class RefModWardrobeScopeTest(unittest.TestCase):
    def test_wardrobe_slot_is_not_a_face_reference_in_character_asset_mode(self):
        prompt = (
            "subject_definitions:\n"
            "<Subject 1>: The presenter shown in <Picture 1>. <Picture 4> as wardrobe only.\n"
            "summary:\nA presenter at a counter.\n"
            "detailed_description:\n[Shot 1] <Subject 1> wears the jacket from <Picture 4>."
        )
        inputs = json.dumps({"prompt": prompt, "images": [1, 4], "audios": [], "videos": []})
        ordinary = build_parser_result(inputs)
        character_asset = build_parser_result(inputs, external_character_asset=True)
        self.assertEqual(ordinary["identity_banks"]["1"], [1, 4])
        self.assertEqual(character_asset["identity_banks"]["1"], [1])
        self.assertEqual(character_asset["inventory"], ordinary["inventory"])

    def test_compact_slots_keep_wardrobe_scope_without_removing_authored_cut(self):
        authored = "detailed_description:\n[Shot 1] Hard cut. Use <Picture 4> as wardrobe only."
        routes = json.dumps({"route_slot_1": 1, "route_slot_2": 4, "crop_2": False})
        prompt, wardrobe = _vip_single_authored_prompt(
            "retention_analysis:\nKeep the authored cut.", authored, 3, [1, 2], routes
        )
        self.assertTrue(wardrobe)
        self.assertIn("<Picture 2> supplies clothing only", prompt)
        self.assertNotIn("<Picture 1> supplies clothing only", prompt)
        self.assertNotIn("No editorial cutaway", prompt)

    def test_original_output_slot_stays_at_zero(self):
        self.assertIn("external_character_asset", PPCStoryboardParser.INPUT_TYPES()["optional"])
        self.assertEqual(PPCRefModSingle.RETURN_NAMES, ("result",))
        self.assertEqual(PPCRefModMultiWindow.RETURN_NAMES, ("result", "continuity"))
