import json
import unittest

from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


HEADER = '''<Picture 1> is the actor identity.
<Picture 2> is the courtyard location.
<Picture 3> is the studio location.
<Picture 4> is an editorial photo.
detailed_description:
'''
FLAGS = "false,false,false,false,true,true,true,true,true"


class ShotLocationMemoryTest(unittest.TestCase):
    def apply(self, source, index, slots, *, silent=False):
        meta = {
            "shot": index,
            "segment_index": index,
            "visual_only": silent,
            "source_blocks": [] if silent else [index],
            "bindings": [{"original_slot": 1, "role": "person_identity"}],
        }
        plan = {
            "prompt": "detailed_description:\n[Shot 1] <Picture 1> moves. <d>Line.</d>",
            "route_audio_slot_1": 2,
            **{f"route_slot_{i}": v for i, v in enumerate(slots, 1)},
        }
        return json.loads(PPCShotReferenceSceneRoute().apply(
            json.dumps(plan), HEADER + source, json.dumps(meta), FLAGS, True
        )[0])

    def test_silent_shot_inherits_last_explicit_location(self):
        result = self.apply(
            "[Shot 1] The actor from <Picture 1> is at <Picture 2>.\n"
            "[Shot 2] The actor from <Picture 1> looks up.",
            1, [1], silent=True,
        )
        self.assertEqual(result["scene_condition_slot"], 2)
        self.assertTrue(result["compose_scene_1"])
        self.assertEqual(result["route_slot_1"], 1)
        self.assertEqual(result["route_audio_slot_1"], 2)
        self.assertIn("<d>Line.</d>", result["prompt"])

    def test_explicit_move_resets_then_replaces_prior_location(self):
        source = (
            "[Shot 1] The actor from <Picture 1> is at <Picture 2>.\n"
            "[Shot 2] The actor from <Picture 1> moves to a new room.\n"
            "[Shot 3] The actor from <Picture 1> is at <Picture 3>.\n"
            "[Shot 4] The actor from <Picture 1> looks up."
        )
        self.assertEqual(self.apply(source, 1, [1])["scene_condition_slot"], 0)
        self.assertEqual(self.apply(source, 3, [1])["scene_condition_slot"], 3)

    def test_protected_silent_still_keeps_original_reference_route(self):
        result = self.apply(
            "[Shot 1] Display <Picture 4> as the sole image source. Show the original image.",
            0, [4], silent=True,
        )
        self.assertFalse(result["authored_insert_enabled"])
        self.assertEqual(result["route_slot_1"], 4)
