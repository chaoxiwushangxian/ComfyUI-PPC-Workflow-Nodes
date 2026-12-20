import json
import unittest

from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute
from yunlu_nodes.speaker_scene import PROTECTED


class SeparateDetail(unittest.TestCase):
    def setUp(self):
        self.source = ("subject_definitions:\n<Picture 1> is the actor identity.\n"
                       "<Picture 2> is the default scene for all shots.\nsummary:\nStudio.\n"
                       "[Shot 1]\nThe actor stands in the setting from <Picture 2>.\n"
                       "<Subject 1> speaks: <d>[English]Good morning.</d>")
        self.meta = dict(shot=0, source_blocks=[0], identity_subjects=["1"],
                         crop_source=1, original_slots=[1, 2], crop_is_suggestion_only=True,
                         subject_roles={"1": "person"}, speaker_units=[dict(subject="1", source_block=0)],
                         bindings=[dict(original_slot=i, local_picture=i, subject_ids=ids, role=r, roles=[r])
                                   for i, ids, r in [(1, ["1"], "speaker_identity"), (2, [], "declared_reference")]])
        self.plan = dict(crop_used=True, route_audio_slot_1=2, prompt=(
            "Additional <Picture 3> is a literal face-detail crop of the same <Subject 1>."
            " Compare it with the original identity images only to preserve facial features."
            " It is not a shot, keyframe, scene, costume or camera target."
            " Never display the reference still or face card in the video.\n"
            "detailed_description:\n[Shot 1]\nUse actor from <Picture 1>. "
            "Render this shot in the setting shown in <Picture 2>.\n"
            "<d>[English]Good morning.</d>"))
        for i in range(1, 10):
            self.plan[f"route_slot_{i}"] = i if i <= 2 else 0
            self.plan[f"crop_{i}"] = i == 3

    def apply(self, meta=None, plan=None, **options):
        values = dict(scene_condition_contract=True, separate_speaker_scene=True)
        values.update(options)
        return PPCShotReferenceSceneRoute().apply(
            json.dumps(plan or self.plan), self.source, json.dumps(meta or self.meta),
            ",".join(["false"] * 9), **values)[0]

    def test_switch(self):
        self.assertFalse(PPCShotReferenceSceneRoute.INPUT_TYPES()["optional"]["preserve_separate_detail"][1]["default"])
        for value in (False, None, 1, "True"):
            self.assertEqual(self.apply(), self.apply(preserve_separate_detail=value))
        for key in ("separate_speaker_scene", "scene_condition_contract"):
            self.assertEqual(self.apply(**{key: False}), self.apply(preserve_separate_detail=True, **{key: False}))

    def test_delivery(self):
        old = json.loads(self.apply())
        self.assertTrue(old["compose_scene_1"])
        new = json.loads(self.apply(preserve_separate_detail=True))
        self.assertFalse(new["compose_scene_1"])
        self.assertEqual([new[f"route_slot_{i}"] for i in range(1, 4)], [1, 2, 0])
        self.assertTrue(new["crop_3"] and new["crop_used"])
        self.assertEqual(new["route_audio_slot_1"], 2)
        self.assertIn("Additional <Picture 3>", new["prompt"])
        self.assertNotIn("an unbound reference", new["prompt"])
        self.assertIn("<d>[English]Good morning.</d>", new["prompt"])

    def test_protections(self):
        for k, v in ([(key, True) for key in PROTECTED] +
                     [("crop_is_suggestion_only", False), ("crop_source", 2), ("identity_subjects", ["1", "2"])]):
            with self.subTest(key=k):
                meta = dict(self.meta, **{k: v})
                self.assertEqual(self.apply(meta), self.apply(meta, preserve_separate_detail=True))
        for plan in (dict(self.plan, crop_2=True), dict(self.plan, crop_3=False),
                     dict(self.plan, prompt=self.plan["prompt"].replace("literal", "other"))):
            self.assertEqual(self.apply(plan=plan), self.apply(plan=plan, preserve_separate_detail=True))

    def test_different_source_slots_and_actor(self):
        self.source = self.source.replace("Picture 1", "Picture 7").replace("Picture 2", "Picture 4").replace("Subject 1", "Subject 3")
        self.meta.update(identity_subjects=["3"], subject_roles={"3": "person"}, crop_source=7,
                         original_slots=[7, 4], speaker_units=[dict(subject="3", source_block=0)])
        self.meta["bindings"][0].update(original_slot=7, subject_ids=["3"])
        self.meta["bindings"][1].update(original_slot=4)
        self.plan.update(route_slot_1=7, route_slot_2=4, prompt=self.plan["prompt"].replace("Subject 1", "Subject 3"))
        new = json.loads(self.apply(preserve_separate_detail=True))
        self.assertEqual([new[f"route_slot_{i}"] for i in range(1, 4)], [7, 4, 0])
        self.assertTrue(new["crop_3"])
        self.assertIn("Additional <Picture 3>", new["prompt"])
        self.assertFalse(new["compose_scene_1"])
