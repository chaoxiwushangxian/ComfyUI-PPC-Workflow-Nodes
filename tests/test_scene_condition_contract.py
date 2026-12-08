import importlib.util
import json
import sys
import types
import unittest
from unittest.mock import patch

from yunlu_nodes import shot_reference_scene_route, shot_scene_conditions
from yunlu_nodes.explicit_empty_scene import scope as scope_empty_scene
from yunlu_nodes.authored_still_presentation import PPCAuthoredStillPresentation
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute, route

SOURCE="""subject_definitions:
<Picture 1> is the actor identity.

<Picture 2> is the default scene for all shots.

<Picture 3> is a second location.

<Picture 4> is an editorial card.
summary:
An example.
[Shot 1]
A performer gestures.
<Subject 1> speaks: <d>[Chinese]你好。</d>
[Shot 2]
Use <Picture 3> as the scene. A performer turns.
[Shot 3]
Show <Picture 4> as the sole image source. Display the original image.
[Shot 4]
An empty establishing shot in the scene from <Picture 3>.
[Shot 5]
The actor stands still.
"""
FLAGS="false,false,false,false,true,true,true,true,true"


class SceneContract(unittest.TestCase):
    def setUp(self):
        self.node=PPCShotReferenceSceneRoute()

    def inputs(self,index,slots,speech="",**other):
        p={"prompt":"detailed_description:\n[Shot 1]\nA scene. "+speech,"route_audio_slot_1":2}
        for j in range(1,10):
            p[f"route_slot_{j}"]=slots[j-1] if j<=len(slots) else 0
            p[f"crop_{j}"]=False
        m={"shot":index,"source_blocks":[index],"bindings":[{"original_slot":1,"role":"speaker_identity"}],**other}
        return json.dumps(p),SOURCE,json.dumps(m),FLAGS

    def evaluate(self,*args):
        return json.loads(self.node.apply(*args,scene_condition_contract=True)[0])

    def test_old_workflow_is_identical(self):
        args=self.inputs(0,[1,2],"<d>[Chinese]你好。</d>")
        self.assertEqual(self.node.apply(*args)[0],route(*args))

    def test_default_and_original_dialogue(self):
        actual=self.evaluate(*self.inputs(0,[1,2],"<d>[Chinese]你好。</d>"))
        self.assertEqual((actual["scene_condition_slot"],actual["route_slot_1"],actual["route_slot_2"]),(2,1,0))
        self.assertTrue(actual["compose_scene_1"])
        self.assertIn("<d>[Chinese]你好。</d>",actual["prompt"])
        self.assertEqual(actual["route_audio_slot_1"],2)

    def test_scene_conditions_load_with_a_router_without_grouping_helper(self):
        old_router = types.ModuleType(shot_reference_scene_route.__name__)
        old_router.__dict__.update(shot_reference_scene_route.__dict__)
        del old_router.has_grouped_shots
        spec = importlib.util.spec_from_file_location(
            "yunlu_nodes._older_router_scene_contract", shot_scene_conditions.__file__
        )
        contract_module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {old_router.__name__: old_router}):
            spec.loader.exec_module(contract_module)
            plan, source, meta, flags = self.inputs(0, [1, 2])
            actual = json.loads(contract_module.contract(route(plan, source, meta, flags), source, meta, flags))
        self.assertEqual(actual["scene_condition_slot"], 2)

    def test_scene_override(self):
        self.assertEqual(self.evaluate(*self.inputs(1,[1,3]))["scene_condition_slot"],3)

    def test_explicit_offscreen_narration_keeps_product_and_audio_scope(self):
        line = "<d>[Chinese]看看这款。</d>"
        body = (
            "The pot mouth and printed product labels from <Picture 2> face camera. No person is in frame.\n"
            "<Subject 1> says in an off-screen voiceover: " + line
        )
        plan_text, _, metadata, flags = self.inputs(0, [2])
        plan = json.loads(plan_text)
        scoped_body = body.replace("<Picture 2>", "<Picture 1>")
        plan.update(prompt=(
            "subject_definitions:\n<Subject 1> is the visiting host, a woman with long red hair. "
            "Voice timbre follows <Audio 1>.\n"
            "summary:\nThe same female presenter demonstrates the item. Keep the original product colors.\n"
            "retention_analysis:\nThe presenter's identity and black jacket are retained. "
            "Preserve the same person, facial proportions, and hair. Product labels stay legible.\n"
            "detailed_description:\n[Shot 1]\n" + scoped_body + "\n"
            "overall_soundscape:\n" + shot_scene_conditions.NATIVE_MOUTH + " Preserve room tone.\n"
            "non_diegetic_music:\nNo music.\n"
        ))
        source = "detailed_description:\n[Shot 1]\n" + body + "\n"
        inherited = self.evaluate(json.dumps(plan), source, metadata, flags)
        self.assertEqual(inherited["prompt"], plan["prompt"])
        metadata = json.dumps(dict(json.loads(metadata), protect_explicit_offscreen_narration=True))
        actual = self.evaluate(json.dumps(plan), source, metadata, flags)
        prompt = actual["prompt"]
        for conflicting in ("same female presenter", "black jacket", "facial proportions", "mouth motion", "long red hair"):
            self.assertNotIn(conflicting, prompt)
        for preserved in ("original product colors", "Product labels stay legible", scoped_body,
                          "<Audio 1>", "Preserve room tone", "No music"):
            self.assertIn(preserved, prompt)
        for key in set(plan) - {"prompt"}:
            self.assertEqual(actual[key], plan[key], key)

        for untouched_body in (
            body.replace("No person is in frame.", "The presenter is visible."),
            body.replace("off-screen voiceover", "natural on-camera delivery"),
            body.replace("No person is in frame.", "No person is in frame until her hands enter."),
            body.replace("No person is in frame.", "No person is in frame until her mouth opens."),
            body.replace("No person is in frame.", "Avoid showing no person in frame."),
        ):
            with self.subTest(untouched_body=untouched_body):
                self.assertIs(shot_scene_conditions.scope_offscreen_narration(plan, untouched_body, {}), plan)
        self.assertIs(shot_scene_conditions.scope_offscreen_narration(plan, body, {"raw_passthrough": True}), plan)

    def test_group_preserves_later_scene_crop_and_voice_references(self):
        source = """subject_definitions:
<Picture 1> is the actor identity.
<Picture 2> is the first location.
<Picture 3> is the second location.
detailed_description:
[Shot 1] At 00:00.000,
Shot references: <Picture 1> (actor), <Picture 2> (setting).
Use <Picture 2> as the scene.
[Shot 2] At 00:04.000,
Use <Picture 3> as the scene.
<Subject 2> speaks with <Audio 2>: <d>[Chinese]请坐。</d>
[Shot 3] At 00:08.000,
Return to <Picture 2> as the scene.
<Subject 1> speaks with <Audio 1>: <d>[Chinese]谢谢。</d>
"""
        plan_text, _, meta_text, flags = self.inputs(
            0, [1, 2, 3], authored_shot_indices=[0, 1, 2])
        plan = json.loads(plan_text)
        plan.update(prompt=source, crop_3=True, route_audio_slot_2=1)
        actual = self.evaluate(json.dumps(plan), source, meta_text, flags)
        for key, value in plan.items():
            self.assertEqual(actual[key], value, key)
        self.assertEqual(actual["scene_condition_slot"], 0)
        self.assertFalse(actual["authored_insert_enabled"])
        self.assertFalse(any(actual[f"compose_scene_{j}"] for j in range(1, 10)))

    def test_grouped_silent_singleton_requires_native_window(self):
        inputs = list(self.inputs(1, [1, 2, 3]))
        inputs[1] = inputs[1].replace('A performer turns.', 'No person is visible.')
        metadata = json.loads(inputs[2])
        metadata.update(source_blocks=[], submitted_authored_cut_group=True, keep_count=48,
                        isolated_silent_reference_slot=3, authored_shot_indices=[1],
                        authored_shot_windows=[{'start': 0, 'end': 48, 'metadata': {
                            'shot': 1, 'visual_only': True, 'source_blocks': [],
                            'authored_visual_delivery_frames': 48,
                        }}])
        inputs[2] = json.dumps(metadata)
        scoped = self.evaluate(*inputs)
        self.assertEqual([3, 0, 0], [scoped[f'route_slot_{n}'] for n in (1, 2, 3)])
        self.assertIn('No person is visible.', scoped['prompt'])

        for label, overrides in (
            ('wrong reference', {'isolated_silent_reference_slot': 2}),
            ('more than one shot', {'authored_shot_indices': [1, 2]}),
            ('missing native window', {'authored_shot_windows': []}),
            ('guide reference', {'guide_enabled': True}),
        ):
            with self.subTest(label):
                modified = list(inputs)
                test_metadata = dict(metadata, **overrides)
                modified[2] = json.dumps(test_metadata)
                retained = self.evaluate(*modified)
                test_metadata.pop('isolated_silent_reference_slot')
                modified[2] = json.dumps(test_metadata)
                self.assertEqual(self.evaluate(*modified), retained)

    def test_empty_scene_does_not_replace_later_silent_shot(self):
        source = """detailed_description:
[Shot 1]
Shot references: <Picture 2> (location).
An empty establishing shot. No people are visible.
The narrator says <d>[Chinese]到了。</d>
[Shot 2]
The actor from <Picture 3> enters the café in silence.
overall_soundscape:
Keep the room ambience throughout.
"""
        plan_text, _, meta_text, _ = self.inputs(
            0, [2, 3], authored_shot_indices=[0, 1])
        plan = json.loads(plan_text)
        plan.update(prompt=source.replace("<Picture 2>", "<Picture 1>").replace(
            "<Picture 3>", "<Picture 2>"), route_audio_slot_1=0)
        plan_text = json.dumps(plan)
        self.assertEqual(scope_empty_scene(plan_text, source, meta_text), plan_text)

    def test_explicit_no_person_lightbox_uses_only_its_reference(self):
        body = (
            "The existing barbecue promotional lightbox in the upper-left area of <Picture 3> is "
            "shown as a flat in-store sign, with a slight push-in. The lightbox keeps its printed "
            "promotional-art state; no real skewers, smoke, or flame are generated. No person is "
            "visible; there is no dialogue and no on-screen lip movement. Only low indoor room tone continues."
        )
        source = SOURCE.replace("Use <Picture 3> as the scene. A performer turns.", body)
        plan_text, _, meta_text, flags = self.inputs(
            1, [1, 2, 3], segment_index=1, source_blocks=[], visual_only=True)
        plan = json.loads(plan_text)
        plan.update(
            prompt="summary:\nUse <Picture 1> in the business.\ndetailed_description:\n[Shot 1]\n"
                   + body + "\noverall_soundscape:\nKeep the indoor room tone.",
            route_audio_slot_1=0, crop_3=True,
        )
        actual = self.evaluate(json.dumps(plan), source, meta_text, flags)
        self.assertEqual([actual[f"route_slot_{i}"] for i in range(1, 4)], [3, 0, 0])
        self.assertTrue(actual["crop_1"])
        self.assertFalse(actual["authored_insert_enabled"])
        self.assertIn(body.replace("<Picture 3>", "<Picture 1>"), actual["prompt"])
        self.assertTrue(actual["prompt"].endswith("Keep the indoor room tone."))
        protected = dict(json.loads(meta_text), first_frame_enabled=True)
        actual = self.evaluate(json.dumps(plan), source, json.dumps(protected), flags)
        self.assertEqual([actual[f"route_slot_{i}"] for i in range(1, 4)], [1, 2, 3])

    def test_grouped_certificate_replaces_only_authorized_windows(self):
        import torch

        source = SOURCE.replace(
            "The actor stands still.",
            "Show <Picture 4> as the sole image source. Display the original image.")
        plan_text, _, meta_text, flags = self.inputs(
            2, [1, 3], authored_shot_indices=[2, 3, 4], local_cut_frames=[0, 3, 7],
            keep_count=10, authored_insert_windows=[
                {"shot": 2, "start": 0, "end": 3, "slot": 4, "needs_labels": False},
                {"shot": 4, "start": 7, "end": 10, "slot": 4, "needs_labels": False}])
        plan = self.evaluate(plan_text, source, meta_text, flags)
        self.assertEqual(plan["authored_insert_slot"], 4)
        self.assertEqual([plan["route_slot_1"], plan["route_slot_2"], plan["route_slot_3"]], [1, 3, 0])
        video = torch.zeros(10, 8, 8, 3)
        photo = torch.ones(1, 8, 8, 3)
        result, = PPCAuthoredStillPresentation().render(
            photo, video, source, meta_text, json.dumps(plan), "{}")
        self.assertTrue(torch.equal(result[3:7], video[3:7]))
        self.assertTrue(torch.all(result[:3] == 1))
        self.assertTrue(torch.all(result[7:] == 1))
        self.assertTrue(torch.all(video == 0))

    def test_authorized_original(self):
        actual=self.evaluate(*self.inputs(2,[4]))
        self.assertEqual(actual["authored_insert_slot"],4)
        self.assertFalse(actual["compose_scene_1"])
        self.assertNotIn(4,[actual[f"route_slot_{j}"] for j in range(1,10)])

    def test_same_photo_can_be_an_insert_and_a_different_shots_product_reference(self):
        mixed=SOURCE.replace("The actor stands still.","The actor holds the item from <Picture 4>.")
        args=list(self.inputs(2,[4]));args[1]=mixed
        inserted=self.evaluate(*args)
        self.assertEqual(inserted["authored_insert_slot"],4)
        self.assertNotIn(4,[inserted[f"route_slot_{j}"] for j in range(1,10)])
        args=list(self.inputs(4,[1,2,4]));args[1]=mixed
        live=self.evaluate(*args)
        self.assertEqual(live["authored_insert_slot"],0)
        self.assertIn(4,[live[f"route_slot_{j}"] for j in range(1,10)])

    def test_empty_shot(self):
        self.assertFalse(self.evaluate(*self.inputs(3,[3]))["compose_scene_1"])

    def test_existing_user_keyframe_and_group(self):
        for flag in ("first_frame_enabled","last_frame_enabled","continuation","guide_enabled","carry_image"):
            self.assertFalse(self.evaluate(*self.inputs(4,[1,2],**{flag:True}))["compose_scene_1"])
        self.assertFalse(self.evaluate(*self.inputs(4,[1,2],source_blocks=[3,4]))["compose_scene_1"])

    def test_negated_insert(self):
        args=list(self.inputs(2,[4]))
        args[1]=args[1].replace("Display the original image.","Never show the original image.")
        self.assertEqual(self.evaluate(*args)["authored_insert_slot"],0)

    def test_do_not_show_photo_still_isolates_the_live_background(self):
        for suffix in ("Do not show original photo.","禁止展示原图。","Use the original image for identity reference only."):
            args=list(self.inputs(4,[1,2]))
            args[1]=args[1].replace("The actor stands still.","The actor stands still. "+suffix)
            result=self.evaluate(*args)
            self.assertEqual(result["authored_insert_slot"],0)
            self.assertTrue(result["compose_scene_1"],suffix)

    def test_unrelated_identity_in_same_paragraph_as_insert_definition(self):
        args=list(self.inputs(4,[1,2,4]))
        args[1]=args[1].replace("<Picture 4> is an editorial card.",
                               "The performer from <Picture 1> wears glasses. <Picture 4> is an editorial card.")
        result=self.evaluate(*args)
        self.assertIn("wears glasses",result["prompt"])
        self.assertNotIn("editorial card",result["prompt"])

    def test_missing_scene_and_ambiguous_foreground(self):
        args=list(self.inputs(1,[1,3]))
        args[-1]="false,false,true,false,true,true,true,true,true"
        self.assertFalse(self.evaluate(*args)["compose_scene_1"])
        args=list(self.inputs(1,[1,3],bindings=[]))
        self.assertFalse(self.evaluate(*args)["compose_scene_1"])
