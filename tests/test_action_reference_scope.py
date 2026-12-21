import json
import unittest
from yunlu_nodes.spoken_hand_scope import isolate


class ActionScopeTest(unittest.TestCase):
    def reading(self, desc, body, more="", slot=4, lock=False):
        header = ("subject_definitions:\n<Picture 3>: identity reference for Subject 1's face, hair only.\n"
                  "<Picture 2>: hand details for Subject 1.\n"
                  f"<Picture {slot}>: composition reference for the two-handed {desc} only.\n")
        text = (header + more + "\nsummary:\nDemo.\n[Shot 1]\nA person speaking.\n[Shot 2]\n"
                "Close-up of both hands folding <Picture 1>. Fixed camera. Hands per <Picture 2>. " + body)
        row = dict(shot=1, output_start=48, visual_only=False, text="Example.",
                   subject_roles={"1": "person"}, c1_authored_cut_v1=True, locked_first_frame=lock)
        prompt = ("<Picture 1>: hand details for Subject 1.\nsummary:\nDemo.\n"
                  "[Shot 1]\nFold <Picture 2>. " + body)
        route = dict(prompt=prompt, route_audio_slot_1=2)
        for i, v in enumerate([2, 1, 3, slot, 5, 0, 0, 0, 0], 1):
            route.update({"route_slot_"+str(i): v, "crop_"+str(i): False, "compose_scene_"+str(i): False})
        result = json.loads(isolate(text, json.dumps(row), json.dumps(route)))
        self.assertEqual(result["route_audio_slot_1"], 2)
        self.assertEqual(result["prompt"].split("[Shot 1]")[1], prompt.split("[Shot 1]")[1])
        return result

    def test_local_scope_does_not_become_global(self):
        for restriction in (
            "Composition references apply to Shot 1 only.",
            "Use the composition reference only in Shot 1.",
            "动作图只限第1镜。", "仅第一镜使用构图参考。", "动作图仅用于镜头一。",
            "Use the motion reference for the opening shot.",
            "Reference for shots 1-3 only.", "Use this image for scene two.",
            "Only the first shot uses the composition reference.",
        ):
            with self.subTest(restriction=restriction):
                result = self.reading("outward pull", "Both hands pull the ribbon apart.", restriction)
                self.assertEqual(result["route_slot_3"], 0)
        result = self.reading("outward pull", "Both hands pull the ribbon apart.",
                              "<d>Use the reference only in shot 1.</d>")
        self.assertEqual(result["route_slot_3"], 4)

    def test_action_binding(self):
        for label, shot in [
            ("outward pull", "Both hands pull the ribbon apart."),
            ("upward lift", "Two hands raise the basket higher."),
            ("downward weight drop", "Both hands sink as the parcel drops under its weight."),
        ]:
            for slot in (4, 6, 7, 8, 9):
                x = self.reading(label, shot, slot=slot)
                self.assertEqual([x[f"route_slot_{j}"] for j in range(1, 6)], [2, 1, slot, 0, 0])
                self.assertIn("<Picture 3>: composition reference", x["prompt"])

    def test_exclusions(self):
        label = "outward pull"
        shot = "Both hands pull the ribbon apart."
        for body in ("Both hands do not pull the ribbon apart.", "<d>"+shot+"</d>",
                     "Both hands lift a basket.", "One hand pulls the ribbon apart.",
                     "Both hands never pull the ribbon apart.", "Both hands pull the ribbon closer."):
            self.assertEqual(self.reading(label, body)["route_slot_3"], 0)
        for more in ("Use <Picture 4> for shot one.", "Ignore composition references.",
                     "<Picture 5>: composition reference for the two-handed outward pull only."):
            self.assertEqual(self.reading(label, shot, more)["route_slot_3"], 0)
        self.assertEqual(self.reading(label, shot, lock=True)["route_slot_3"], 3)


    def test_override_and_ownership(self):
        label = "outward pull"
        valid = "Both hands pull the ribbon apart."
        for exclusion in (
            '不使用动作参考图。',
            '不要参考构图图。',
            '全程忽略动作图。',
            '排除图4。',
            'Never use the composition reference.',
            'Do not follow the motion reference.',
            'Omit the composition reference.',
            'Do not use Picture 4.',
            'Ignore the fourth reference.',
            'Exclude the action image.',
            'Use only the directly named inputs.',
            'No action references.',
            'The motion reference is excluded.',
            'Do not use action references.',
            'Use no composition references.',
            'Exclude motion references throughout.',
        ):
            with self.subTest(exclusion=exclusion):
                self.assertEqual(self.reading(label, valid, exclusion)["route_slot_3"], 0)
        for wrong in (
            "Both hands pull back and the handles move apart.",
            "Both hands pull a thread while clips are apart.",
            'Both hands pull the ribbon apart. Ignore the motion reference.',
            'Both hands pull back and two objects are far apart.',
            'Both hands rest apart while a machine pulls the ribbon.',
            'Both hands pull nothing apart.',
            'Both hands pull the ribbon apart?',
            'Both hands are apart. She pulls a thread.',
            'Both hands should not pull the ribbon apart.',
            '<d>Both hands pull the ribbon apart.</d>',
            'Both hands pull the ribbon apart from the seam.',
            'If both hands pull the ribbon apart, stop.',
            'Both hands pull the ribbon apart. Both hands pull another piece apart.',
        ):
            with self.subTest(wrong=wrong):
                from yunlu_nodes.spoken_hand_scope import _action_reference
                raw = ("subject_definitions:\n<Picture 4>: composition reference for the two-handed "
                       "outward pull only.\nsummary:\n[Shot 1]\n" + wrong)
                self.assertIsNone(_action_reference(raw, wrong, raw, [4]))
                result = self.reading(label, wrong)
                if "pull back" in wrong:
                    # Existing ambiguity protection keeps the original layout intact.
                    self.assertEqual(result["route_slot_3"], 3)
                    self.assertEqual(result["route_slot_4"], 4)
                else:
                    self.assertEqual(result["route_slot_3"], 0)
                self.assertNotIn("Use only the indicated motion", result["prompt"])
