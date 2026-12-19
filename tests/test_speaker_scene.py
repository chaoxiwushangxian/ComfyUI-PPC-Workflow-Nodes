import json
import unittest

from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute
from yunlu_nodes.speaker_scene import keep_separate, PROTECTED


class SpeakerScene(unittest.TestCase):
    def setUp(self):
        self.source = ("subject_definitions:\n<Picture 1> is the actor identity.\n\n"
                       "<Picture 2> is the default scene for all shots.\nsummary:\n"
                       "An example.\n[Shot 1]\nA performer gestures.\n"
                       "<Subject 1> speaks: <d>[Chinese]早上好。</d>")
        self.plan = dict(prompt="detailed_description:\n[Shot 1]\nUse actor from <Picture 1>. "
                              "Render this shot in the setting shown in <Picture 2>.\n"
                              "<d>[Chinese]早上好。</d>", route_audio_slot_1=1)
        for i in range(1, 10):
            self.plan[f"route_slot_{i}"] = i if i <= 2 else 0
            self.plan[f"crop_{i}"] = False
        self.meta = dict(shot=0, source_blocks=[0], identity_subjects=["1"],
                         subject_roles={"1": "person"}, speaker_units=[{"subject": "1"}],
                         bindings=[dict(original_slot=i, local_picture=i, subject_ids=ids,
                                        role=r, roles=[r]) for i, ids, r in
                                   [(1, ["1"], "speaker_identity"), (2, [], "declared_reference")]])

    def run_route(self, **options):
        inputs = json.dumps(self.plan), self.source, json.dumps(self.meta), "false,false," + "true," * 6 + "true"
        return json.loads(PPCShotReferenceSceneRoute().apply(
            *inputs, scene_condition_contract=True, **options)[0])

    def test_default_legacy_and_opt_in(self):
        original = self.run_route()
        self.assertEqual(original, self.run_route(separate_speaker_scene=False))
        self.assertTrue(original["compose_scene_1"])
        actual = self.run_route(separate_speaker_scene=True)
        self.assertFalse(actual["compose_scene_1"])
        self.assertEqual(actual["route_slot_2"], 2)
        self.assertEqual(actual["route_audio_slot_1"], 1)
        self.assertEqual(actual["prompt"], self.run_without_contract()["prompt"])

    def run_without_contract(self):
        return json.loads(PPCShotReferenceSceneRoute().apply(
            json.dumps(self.plan), self.source, json.dumps(self.meta),
            "false,false," + "true," * 6 + "true")[0])

    def test_protected(self):
        def ok(meta, plan, source=""):
            return keep_separate(source, meta, plan, (2, [1], {}))
        self.assertTrue(ok(self.meta, self.plan))
        for k in PROTECTED:
            self.assertFalse(ok(dict(self.meta, **{k: True}), self.plan), k)
        for changes in (dict(subject_roles={"1": "product"}), dict(speaker_units=[]),
                        dict(speaker_units=[None]), dict(identity_subjects=["1", "2"]),
                        dict(bindings=[]), dict(bindings=self.meta["bindings"] * 2),
                        dict(speaker_units=[{"subject": "3"}])):
            self.assertFalse(ok(dict(self.meta, **changes), self.plan))
        for changes in (dict(route_slot_1=True), dict(route_slot_3=3), dict(crop_1=True),
                        dict(prompt=self.plan["prompt"]+" <Picture 3>"), dict(prompt=None)):
            self.assertFalse(ok(self.meta, dict(self.plan, **changes)))
        for term in ("composite", "overlay", "voice-over", "offscreen", "画中画", "旁白", "<Video 1>"):
            self.assertFalse(ok(self.meta, self.plan, term))
