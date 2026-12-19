import json
import unittest

from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute
from yunlu_nodes.visible_identity import restore


class VisibleIdentity(unittest.TestCase):
    def setUp(self):
        self.source = ("subject_definitions:\n<Subject 2>, the only on-screen person in a jacket.\n"
                       "<Picture 4> is one person's multi-angle reference sheet, used for their identity only.\n"
                       "summary:\nPortrait by the fountain.")
        self.meta = dict(identity_subjects=["2"], declared_subjects=["2"], subject_roles={"2": "person"},
                         original_slots=[3, 4], slot_indices=[3, 4] + [0]*7)
        self.prompt = ("subject_definitions:\n<Subject 2>, a speaker.\nsummary:\nA park.\n"
                       "detailed_description:\n[Shot 1]\nFrontal shot. <Subject 2> beside <Picture 1>. "
                       "<d>Look in the mirror.</d>")
        self.plan = dict(prompt=self.prompt, route_audio_slot_1=1)
        self.plan.update({f"route_slot_{n}": 3 if n == 1 else 0 for n in range(1, 10)})
        self.inv = "True,True,False,False,True,True,True,True,True"

    def apply(self, **patch):
        return restore(self.source, json.dumps(dict(self.meta, **patch)), self.inv, json.dumps(self.plan))

    def test_only_add_the_missing_reference(self):
        actual = json.loads(self.apply())
        self.assertEqual(actual.pop("route_slot_2"), 4)
        prompt = actual.pop("prompt")
        self.assertIn("<Picture 2> supplies only the identity of <Subject 2>", prompt)
        self.assertEqual(prompt.split("summary:")[1], self.prompt.split("summary:")[1])
        self.assertEqual(actual, {k:v for k,v in self.plan.items() if k not in ("prompt", "route_slot_2")})
        self.assertEqual(restore(self.source, json.dumps(self.meta), self.inv, self.apply()), self.apply())

    def test_do_not_override_reference_policy(self):
        for patch in [dict(authored_shot_indices=[0,1]), dict(last_frame_enabled=True),
                      dict(first_frame_enabled=True), dict(identity_subjects=["2","3"]),
                      dict(declared_subjects=["2","3"]), dict(raw_passthrough=True),
                      dict(continuation=True), dict(guide_enabled=True), dict(crop_source=2),
                      dict(original_slots=[3]), dict(slot_indices=[])]:
            with self.subTest(patch=patch):
                self.assertEqual(self.apply(**patch), json.dumps(self.plan))

    def test_ineligible_views(self):
        for term in ["hands only", "back-view", "face hidden", "off-screen", "no face", "from behind",
                     "voice-over", "out of frame", "mirror", "无人", "<Subject 3>", "only hands"]:
            self.plan["prompt"] = self.prompt.replace("Frontal", term+" frontal")
            self.assertEqual(self.apply(), json.dumps(self.plan))

    def test_missing_or_invalid_slot(self):
        for inv in ("", "True,"*8+"True", "False,"*8+"unknown"):
            self.assertEqual(restore(self.source, json.dumps(self.meta), inv, json.dumps(self.plan)),
                             json.dumps(self.plan))
        for patch in [dict(route_slot_2=4), dict(route_slot_3=3), dict(crop_used=True),
                      dict(compose_scene_1=True), dict(authored_insert_enabled=True)]:
            plan = json.dumps(dict(self.plan, **patch))
            self.assertEqual(restore(self.source, json.dumps(self.meta), self.inv, plan), plan)

    def test_visible_actor_alias_and_look_back(self):
        self.source = self.source.replace(", the only on-screen person", " is the only visible woman")
        self.plan["prompt"] = self.prompt.replace("Frontal shot.", "Her face turns back to the camera.")
        self.assertEqual(json.loads(self.apply())["route_slot_2"], 4)
        self.source = self.source.replace(" is the only visible woman", ", the single on-screen presenter")
        self.assertEqual(json.loads(self.apply())["route_slot_2"], 4)

    def test_explicit_owner_and_picture_indices(self):
        for owner in ("Subject 2", "<Subject 2>"):
            for ref in (1, 2, 4, 5, 6, 7, 8, 9):
                with self.subTest(owner=owner, ref=ref):
                    source = self.source.split("<Picture 4>")[0] + (
                        f"<Picture {ref}>: identity reference for {owner} only.\r\nsummary:\r\nA park.")
                    inv = ",".join(str(i not in (3, ref)) for i in range(1, 10))
                    meta = json.dumps(dict(self.meta, original_slots=[3, ref], slot_indices=[3, ref]+[0]*7))
                    actual = restore(source, meta, inv, json.dumps(self.plan))
                    value = json.loads(actual)
                    self.assertEqual(value["route_slot_2"], ref)
                    self.assertEqual(value["route_slot_1"], 3)
                    self.assertEqual(value["route_audio_slot_1"], 1)
                    self.assertEqual(restore(source, meta, inv, actual), actual)

    def test_explicit_conflict_is_unchanged(self):
        prefix = self.source.split("<Picture 4>")[0]
        valid = "<Picture 4> is the identity reference for Subject 2 only."
        for line in (valid.replace("Subject 2", "Subject 3"), valid.replace(" only", ""),
                     valid + "\n<Picture 1> supplies facial features.",
                     valid + "\n<Picture 1> is the identity reference for Subject 2 only.",
                     valid + "\n<Picture 4> is also the backdrop."):
            self.source = prefix + line + "\nsummary:\nA park."
            self.assertEqual(self.apply(), json.dumps(self.plan))

    def test_blocked_framing_and_spoken_exclusions(self):
        for term in ("her back to the camera", "face is fully occluded", "head is cropped",
                     "product-only", "two speakers", "empty scene", "背对镜头", "不入镜"):
            self.plan["prompt"] = self.prompt.replace("Frontal", term + " frontal")
            self.assertEqual(self.apply(), json.dumps(self.plan))
            self.plan["prompt"] = self.prompt.replace("Look in the mirror.", term)
            self.assertEqual(json.loads(self.apply())["route_slot_2"], 4)

    def test_default_off(self):
        cls = PPCShotReferenceSceneRoute
        self.assertIs(cls.INPUT_TYPES()["optional"]["restore_visible_identity"][1]["default"], False)
        args = (json.dumps(self.plan), self.source, json.dumps(self.meta), self.inv)
        self.assertEqual(cls().apply(*args), cls().apply(*args, restore_visible_identity=True))
