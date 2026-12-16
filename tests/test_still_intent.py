import json
import unittest

from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class StillIntent(unittest.TestCase):
    def route(self, body, enabled=None, slot=1, **kwargs):
        source = "[Shot 1]\n" + body
        meta = dict(shot=0, source_blocks=[0], bindings=[
            dict(original_slot=slot, role="person_identity", roles=["person_identity"])])
        meta.update(kwargs)
        args = {} if enabled is None else dict(scope_still_intent=enabled)
        plan = dict(prompt=source, route_slot_1=slot)
        value, = PPCShotReferenceSceneRoute().apply(
            json.dumps(plan), source, json.dumps(meta), ",".join(["false"] * 9),
            scene_condition_contract=True, **args)
        return json.loads(value)

    def test_opt_in_preserves_all_identity_slots(self):
        options = PPCShotReferenceSceneRoute.INPUT_TYPES()["optional"]
        self.assertIs(options["scope_still_intent"][1]["default"], False)
        for slot in range(1, 10):
            body = f"图{slot}是人物身份唯一图片来源，保留原图五官，人物走进房间。"
            legacy = self.route(body, slot=slot)
            self.assertEqual(legacy, self.route(body, False, slot))
            self.assertEqual(legacy["authored_insert_slot"], slot)
            fixed = self.route(body, True, slot)
            self.assertFalse(fixed["authored_insert_enabled"])
            self.assertEqual(fixed["route_slot_1"], slot)

    def test_identity_and_prohibitions(self):
        for body in (
            "<Picture 1> is the sole source for face identity only. Match the original photo.",
            "<Picture 1> is the sole image source. The original image must not be shown.",
            "图1是唯一图片来源，原图禁止直接展示。",
        ):
            self.assertFalse(self.route(body, True)["authored_insert_enabled"])

    def test_explicit_display_kept(self):
        for body in (
            "图1是唯一画面来源，原样展示证书。",
            "<Picture 1> is the sole image source. Show the original image.",
            "<Picture 1> remains the sole source, shown as a same-source local enlargement only, without redrawing.",
        ):
            self.assertEqual(self.route(body, True), self.route(body))
            self.assertEqual(self.route(body, True)["authored_insert_slot"], 1)

    def test_inline_narration(self):
        visual = "<Picture 1> is the sole image source. Show the original image. "
        voice = "Off-screen <Audio 2>: <D>原图不要展示。</D>"
        result = self.route(visual + voice, True)
        self.assertEqual(result["authored_insert_slot"], 1)
        self.assertIn(voice, result["prompt"])
        self.assertFalse(self.route("<Audio 1> " + visual + voice, True)["authored_insert_enabled"])
        self.assertFalse(self.route(visual + voice, True, first_frame_enabled=True)["authored_insert_enabled"])
