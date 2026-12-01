import json
import unittest
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute

SOURCE="""subject_definitions:
Subject 1: the gardener shown in <Picture 1>.
Subject 2: the musician shown in <Picture 2>.
summary:
Two shots of the gardener and musician at the same apartment.
detailed_description:
[Shot 1] The gardener from <Picture 1> waters a plant.
[Shot 2] The musician from <Picture 2> looks outside. The narrator speaks: <d>不错。</d>
"""


class CastScope(unittest.TestCase):
    def check(self,source=SOURCE,first=False,extra=None,reference_slots=None):
        slots=reference_slots or ([1,2] if first else [2,1])
        prompt=("subject_definitions:\nNarrator (S7) uses <Audio 1>.\nsummary:\n"
                "Two shots of the gardener and musician at the same apartment.\n"
                "detailed_description:\n[Shot 1] The current performer from <Picture 1> moves.\n"
                +("" if first else "<d>不错。</d>\n")+
                "overall_soundscape:\nQuiet room tone.")
        plan={"prompt":prompt,"route_audio_slot_1":0,"route_audio_slot_2":2}
        for j in range(1,10):
            plan[f"route_slot_{j}"]=slots[j-1] if j<=len(slots) else 0
            plan[f"crop_{j}"]=False
        meta={"shot":0 if first else 1,"segment_index":0 if first else 1,
              "visual_only":first,"source_blocks":[] if first else [0],**(extra or {})}
        return json.loads(PPCShotReferenceSceneRoute().apply(json.dumps(plan),source,json.dumps(meta),
                "false,false,false,true,true,true,true,true,true",True)[0])

    def test_inline_silent_and_narrated_solos(self):
        for first,outside,slot in ((True,"musician",1),(False,"gardener",2)):
            r=self.check(first=first)
            self.assertEqual([r["route_slot_1"],r["route_slot_2"]],[slot,0])
            self.assertNotIn(outside,r["prompt"])
            self.assertIn("apartment",r["prompt"])
            self.assertIn("<Audio 1>",r["prompt"])
            self.assertEqual(r["route_audio_slot_2"],2)
            self.assertEqual("<d>不错。</d>" in r["prompt"],not first)

    def test_two_subjects_remain_with_or_without_two_image_tags(self):
        for other in (" beside the gardener"," beside the gardener from <Picture 1>"," together with the other performer"):
            r=self.check(SOURCE.replace("looks outside",other+" looks outside"))
            self.assertEqual([r["route_slot_1"],r["route_slot_2"]],[2,1])

    def test_shared_scene_remains_and_grouped_or_authored_first_frame_bypasses(self):
        text=SOURCE.replace("summary:","Default scene in all shots is <Picture 3>.\nsummary:",1)
        r=self.check(text,reference_slots=[2,1,3])
        self.assertEqual([r["route_slot_1"],r["route_slot_2"],r["route_slot_3"]],[2,3,0])
        for e in ({"first_frame_enabled":True},{"source_blocks":[0,1]}):
            r=self.check(extra=e)
            self.assertEqual([r["route_slot_1"],r["route_slot_2"]],[2,1])
