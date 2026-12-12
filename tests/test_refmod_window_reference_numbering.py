"""Regression boundaries for RefMod window-local references."""

import json
from types import SimpleNamespace
import unittest

from ppc_workflow_nodes import refmod_consumer


class RefModWindowReferenceNumberingTest(unittest.TestCase):
    @staticmethod
    def window(prompt, original_slots, raw=False):
        return {
            "prompt": prompt,
            "original_slots": original_slots,
            "raw_passthrough": raw,
            "model_frames": 107,
        }

    def run_windows(
        self,
        segments,
        *,
        images=(),
        audios=(),
        videos=(),
        inventory=None,
        person=True,
        product=True,
    ):
        plan = {"count": len(segments), "segments": segments}
        if inventory is not None:
            plan["reference_context"] = {"inventory": inventory}
        captured = []

        def encode_stub(cache):
            namespace = vars(refmod_consumer)
            captured.append(
                {
                    "prompt": namespace["generation_prompt"],
                    "picture1": namespace["ref_image_1"],
                    "picture3": namespace["ref_image_3"],
                    "audio1": namespace["ref_audio_1"],
                    "video1": namespace["ref_video_1"],
                    "scene": namespace["scene_image"],
                }
            )
            return {"positive": [object()]}

        scene = SimpleNamespace(shape=(1, 1, 1, 3), source="scene")
        inputs = {
            "use_character": person,
            "use_product": product,
            "plan_json": json.dumps(plan),
            "window_count": len(segments),
            "scene_image_1": scene,
            "_vip_entry": encode_stub,
        }
        for slot in images:
            inputs[f"user_image_{slot}"] = SimpleNamespace(
                shape=(1, 1, 1, 3), source=slot
            )
        for slot in audios:
            inputs[f"user_audio_{slot}"] = {
                "waveform": SimpleNamespace(shape=(1, 1, 1)),
                "source": slot,
            }
        for slot in videos:
            inputs[f"user_video_{slot}"] = SimpleNamespace(
                shape=(1, 1, 1, 3), source=slot
            )
        result = refmod_consumer.invoke(refmod_consumer._vip_mw_main, inputs)
        self.assertTrue(json.loads(result["report"])["success"])
        self.assertEqual(len(captured), len(segments))
        return captured

    def test_sparse_picture_six_keeps_scene_and_spoken_text(self):
        line = "Coat <Picture 1>. <d>Keep my words.</d>"
        plans = [self.window(line, [6]), self.window("Coat <Picture 1>.", [6])]
        results = self.run_windows(
            plans, images=(6,), inventory={"audios": [], "videos": []}
        )
        self.assertEqual([x["picture1"].source for x in results], [6, 6])
        self.assertEqual(results[0]["scene"].source, "scene")
        self.assertIn(line, results[0]["prompt"])

    def test_reordered_window_uses_original_slot_bindings(self):
        result, = self.run_windows(
            [self.window("A <Picture 1>; B <Picture 2>.", [6, 1])],
            images=(1, 3, 6),
            inventory={"audios": [], "videos": []},
            product=False,
        )
        self.assertEqual((result["picture1"].source, result["picture3"].source), (1, 6))
        self.assertIn("A <Picture 3>; B <Picture 1>.", result["prompt"])

    def test_sparse_audio_and_video_use_planned_upload_slots(self):
        result, = self.run_windows(
            [self.window("Voice <Audio 1>; motion <Video 1>.", [])],
            audios=(3,),
            videos=(2,),
            inventory={"audios": [3], "videos": [2]},
            person=False,
        )
        self.assertEqual(result["audio1"]["source"], 3)
        self.assertEqual(result["video1"].source, 2)
        self.assertIn("Voice <Audio 1>; motion <Video 1>.", result["prompt"])

    def test_missing_asset_does_not_shift_to_next_available_slot(self):
        with self.assertRaisesRegex(ValueError, r"VIP_MW_PROMPT_REFERS_TO_EMPTY_PICTURE_SLOT:1"):
            self.run_windows(
                [self.window("Want <Picture 1>.", [6, 7])],
                images=(7,),
                inventory={"audios": [], "videos": []},
            )
        with self.assertRaisesRegex(ValueError, r"VIP_MW_PROMPT_REFERS_TO_EMPTY_AUDIO_SLOT:1"):
            self.run_windows(
                [self.window("Want <Audio 1>.", [])],
                audios=(3,),
                inventory={"audios": [2, 3], "videos": []},
            )

    def test_empty_optional_references_and_contiguous_picture(self):
        for slots, text in (([], "Natural voice."), ([1], "Keep <Picture 1>.")):
            with self.subTest(slots=slots):
                result, = self.run_windows(
                    [self.window(text, slots)],
                    images=tuple(slots),
                    inventory={"audios": [], "videos": []},
                )
                self.assertIn(text, result["prompt"])
                self.assertIsNone(result["audio1"])
                self.assertEqual(result["picture1"] is not None, bool(slots))

    def test_unmarked_and_raw_plans_keep_original_numbering(self):
        for inventory, raw in ((None, False), ({"audios": [], "videos": []}, True)):
            with self.subTest(raw=raw):
                result, = self.run_windows(
                    [self.window("Legacy <Picture 6>.", [6], raw=raw)],
                    images=(6,),
                    inventory=inventory,
                )
                self.assertIn("Legacy <Picture 1>.", result["prompt"])
                self.assertEqual(result["picture1"].source, 6)
