import json
import unittest

from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute
from yunlu_nodes.scene_detail import restore_detail


class SceneDetail(unittest.TestCase):
    def setUp(self):
        self.source = ("subject_definitions:\n<Picture 1> is the actor identity.\n"
                       "<Picture 2> is the default scene for all shots.\n"
                       "<Picture 3> is another location.\nsummary:\nStudio.\n"
                       "[Shot 1]\nThe actor stands still in the setting from <Picture 2>.\n"
                       "<Subject 1> speaks: <d>[English]Good morning.</d>\n"
                       "[Shot 2]\nShow the other location.")
        self.inventory = "False,False,False,True,True,True,True,True,True"
        self.meta = dict(shot=0, segment_index=0, source_blocks=[0], identity_subjects=["1"],
                         crop_source=1, original_slots=[1, 2, 3], subject_roles={"1": "person"},
                         speaker_units=[dict(subject="1", source_block=0, voice=2)],
                         bindings=[dict(role="speaker_identity", original_slot=1,
                                        subject_ids=["1"], local_picture=1)])
        self.plan = dict(route_audio_slot_1=2, crop_used=True, prompt=(
            "<Picture 1> is the performer.\n"
            "Additional <Picture 4> is a literal face-detail crop of the same <Subject 1>."
            " Compare it with the original identity images only to preserve facial features."
            " It is not a shot, keyframe, scene, costume or camera target."
            " Never display the reference still or face card in the video.\n"
            "detailed_description:\n[Shot 1]\n<Subject 1> speaks: <d>[English]Good morning.</d>"))
        for i in range(1, 10):
            self.plan[f"route_slot_{i}"] = i if i <= 3 else 0
            self.plan[f"crop_{i}"] = i == 4
        self.node = PPCShotReferenceSceneRoute()

    def invoke(self, **kw):
        return self.node.apply(json.dumps(self.plan), self.source, json.dumps(self.meta),
                               self.inventory, scene_condition_contract=True, **kw)[0]

    def test_disabled_and_positive(self):
        self.assertFalse(self.node.INPUT_TYPES()["optional"]["preserve_scene_detail"][1]["default"])
        self.assertEqual(self.invoke(), self.invoke(preserve_scene_detail=False))
        before = json.loads(self.invoke())
        out = json.loads(self.invoke(preserve_scene_detail=True))
        self.assertTrue(out["crop_2"])
        self.assertEqual(sum(out[f"crop_{i}"] for i in range(1, 10)), 1)
        self.assertIn("Additional <Picture 2>", out["prompt"])
        self.assertEqual(out["prompt"].count("<d>[English]Good morning.</d>"), 1)
        self.assertTrue(out["compose_scene_1"])
        self.assertFalse(out["compose_scene_2"])
        self.assertEqual((out["route_slot_1"], out["scene_condition_slot"]), (1, 2))
        for k in set(before) | set(out):
            if k not in ("crop_2", "prompt"):
                self.assertEqual(before[k], out[k])

    def test_trailing_detail_after_two_retained_slots(self):
        routed = dict(self.plan, scene_condition_slot=2, route_slot_2=3, route_slot_3=0,
                      compose_scene_1=True)
        for i in range(2,10):
            routed[f"compose_scene_{i}"]=False
        def apply(obj):
            return json.loads(restore_detail(json.dumps(self.plan), json.dumps(obj),
                                             json.dumps(self.meta), self.inventory))
        updated = apply(routed)
        self.assertTrue(updated["crop_3"])
        self.assertFalse(updated["crop_4"])
        self.assertEqual(updated["route_slot_2"],3)
        self.assertEqual(updated["prompt"],routed["prompt"].replace("Additional <Picture 4>","Additional <Picture 3>"))
        self.assertEqual(apply(updated),updated)
        for patch in [dict(route_slot_2=1),dict(crop_3=True),dict(compose_scene_2=True),
                      dict(prompt=routed["prompt"]+"<Picture 3>"),
                      dict(prompt=routed["prompt"].replace("Good morning.", "Changed."))]:
            item = {**routed,**patch}
            self.assertEqual(apply(item),item)

    def test_exclusions(self):
        old = self.invoke()
        for name in ("first_frame_enabled", "last_frame_enabled", "visual_only",
                     "carry_image", "raw_passthrough", "continuation", "guide_enabled"):
            self.assertEqual(restore_detail(json.dumps(self.plan), old,
                             json.dumps(dict(self.meta, **{name: True})), self.inventory), old)
        for change in (dict(crop_source=2), dict(source_blocks=[0, 1]),
                       dict(identity_subjects=["1","2"]), dict(bindings=[])):
            self.assertEqual(restore_detail(json.dumps(self.plan), old,
                             json.dumps(dict(self.meta, **change)), self.inventory), old)
        for change in (dict(route_slot_2=3), dict(crop_1=True), dict(route_audio_slot_1=1),
                       dict(compose_scene_2=True), dict(scene_condition_slot=1),
                       dict(prompt="Replacement"), dict(crop_used=False)):
            bad = json.dumps(dict(json.loads(old), **change))
            self.assertEqual(restore_detail(json.dumps(self.plan), bad,
                             json.dumps(self.meta), self.inventory), bad)
        self.assertEqual(restore_detail("bad", old, "bad", ""), old)
