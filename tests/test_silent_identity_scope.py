import json
import unittest
from yunlu_nodes.silent_identity_scope import isolate


class SilentSheetTests(unittest.TestCase):
    def setUp(self):
        self.sheet = "<Picture 5> is one person's multi-angle reference sheet, used for their identity only."
        self.source = (
            "subject_definitions:\n<Subject 7>, the only visible person.\n"
            + self.sheet
            + "\nsummary:\nA studio."
        )
        self.inventory = "True,False,True,True,False,True,True,True,True"
        self.prompt = (
            "subject_definitions:\n<Subject 7>, the only visible person.\nDeclared visual reference: "
            + self.sheet.replace("5>", "1>")
            + "\nsummary:\nThe presenter appears throughout.\n"
            "Declared uploaded references, with their original user roles: <Picture 1>, <Picture 2>.\n"
            "detailed_description:\n[Shot 1]\nThis shot has no dialogue, hold for 3 seconds.\n"
            "Frontal detail of <Picture 2>. <Subject 7> is not visible.\nFollow the chosen total duration, as planned."
        )
        self.meta = dict(
            visual_only=True,
            identity_subjects=["7"],
            declared_subjects=["7"],
            subject_roles={"7": "person"},
            original_slots=[5, 2],
            slot_indices=[5, 2] + [0] * 7,
            bindings=[
                dict(roles=["declared_reference"], original_slot=v, local_picture=i)
                for i, v in enumerate([5, 2], 1)
            ],
        )
        self.route = dict(route_audio_slot_1=2)
        self.route.update(
            {f"route_slot_{i}": v for i, v in enumerate(self.meta["slot_indices"], 1)}
        )

    def run_case(self, prompt=None, **extra):
        p = prompt or self.prompt
        raw = json.dumps(dict(self.route, prompt=p))
        return raw, isolate(
            self.source,
            json.dumps(dict(self.meta, prompt=p, **extra)),
            self.inventory,
            raw,
        )

    def test_scope(self):
        for phrase in (
            "is not visible",
            "provides narration only",
            "不入画",
            "never appears",
            "仅旁白",
        ):
            raw, value = self.run_case(self.prompt.replace("is not visible", phrase))
            data = json.loads(value)
            self.assertEqual(data["route_slot_1"], 2)
            self.assertEqual(data["route_slot_2"], 0)
            self.assertEqual(data["route_audio_slot_1"], 2)
            self.assertNotIn("appears throughout", data["prompt"])
            self.assertNotIn("reference sheet", data["prompt"])
            self.assertIn("detail of <Picture 1>", data["prompt"])
            self.assertIn(phrase, data["prompt"])

    def test_duplicate_role(self):
        role = "<Picture 1> fixes that one person's identity and appearance and is never treated as several people.\n"
        raw, value = self.run_case(
            self.prompt.replace(
                "summary:", "Declared visual reference: " + role + role + "summary:"
            )
        )
        self.assertNotEqual(raw, value)
        self.assertNotIn("identity and appearance", value)

    def test_protected(self):
        for patch in (
            dict(visual_only=False),
            dict(continuation=True),
            dict(carry_image=True),
            dict(guide_enabled=True),
            dict(first_frame_enabled=True),
            dict(last_frame_enabled=True),
            dict(authored_shot_indices=[0, 1]),
            dict(speaker_units=[1]),
            dict(text="spoken"),
            dict(identity_subjects=["7", "8"]),
            dict(original_slots=[2, 5]),
        ):
            self.assertEqual(*self.run_case(**patch))
        for phrase in (
            "is visible",
            "shows both hands",
            "is not visible. Then she enters.",
            "speaks <d>Hi</d>",
        ):
            self.assertEqual(
                *self.run_case(self.prompt.replace("is not visible", phrase))
            )
        for insert in (
            "a reflection of ",
            "his face in ",
            "<Picture 1> and ",
            "<Subject 8> and ",
        ):
            self.assertEqual(
                *self.run_case(self.prompt.replace("detail of ", "detail of " + insert))
            )
        self.assertEqual(
            *self.run_case(
                self.prompt.replace(
                    "summary:", "<Picture 1> is also the product.\nsummary:"
                )
            )
        )
        self.route["compose_scene_1"] = True
        self.assertEqual(*self.run_case())
