import json
import unittest
from yunlu_nodes.shot_reference_scene_route import route


class LocalSceneOverride(unittest.TestCase):
    def run_scene(self, body, header=None, **flags):
        header = header or "Use <Picture 2> as the default background for all shots."
        source = header + "\n[Shot 1] " + body
        prompt = "detailed_description:\n<Picture 1>\n<d>Keep <Picture 2>.</d>"
        p = dict(prompt=prompt, route_slot_1=1, route_slot_2=2, crop_1=True)
        text = route(json.dumps(p), source, json.dumps(dict(shot=0, **flags)), ",".join(["0"]*9))
        out = json.loads(text)
        self.assertIn("<d>Keep <Picture 2>.</d>", out["prompt"])
        if body.startswith("Shot references:"):
            self.assertEqual(out["route_slot_1"], 2)
            self.assertFalse(out["crop_1"])
            self.assertEqual(out["route_slot_2"], 0)
        else:
            self.assertTrue(out["crop_1"])
        return out

    def test_negated_scene_does_not_inherit(self):
        for body in (
            "The background of <Picture 2> must not be used.",
            "Do not use the default background.",
            "<Picture 2> is not used as the background.",
            "不要使用图2的背景。", "不沿用默认背景。", "图2的背景不得入镜。",
            "Shot references: <Picture 2> product.\nDo not use the background of <Picture 2>.",
        ):
            with self.subTest(body=body):
                self.assertNotIn("Render this shot", self.run_scene(body)["prompt"])

    def test_keep_setting(self):
        for body in (
            "Keep <Picture 2> as background, but the sign is not copied.",
            "The sign in the background of <Picture 2> is not copied.",
            "Do not use background music.", "不要使用背景音乐。",
            "The background is not blurry.", "不要复制背景里的文字。",
            "<d>Do not use the default background.</d>",
        ):
            with self.subTest(body=body):
                self.assertIn("Render this shot", self.run_scene(body)["prompt"])

    def test_local_overrides_global(self):
        out = self.run_scene("Do not use the default background. Use <Picture 3> as the setting.")
        self.assertIn("Render this shot", out["prompt"])
        self.assertEqual(out["route_slot_2"], 3)

    def test_protected(self):
        for flag in ("first_frame_enabled", "last_frame_enabled", "continuation"):
            self.assertNotIn("Render this shot", self.run_scene("A table.", **{flag: True})["prompt"])
