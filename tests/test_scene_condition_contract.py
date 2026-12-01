import json
import unittest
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

    def test_scene_override(self):
        self.assertEqual(self.evaluate(*self.inputs(1,[1,3]))["scene_condition_slot"],3)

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
