import json
import unittest
from yunlu_nodes.spoken_hand_scope import isolate
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class HandScopeTest(unittest.TestCase):
    def setUp(self):
        self.script = ("<Picture 3>: identity reference for Subject 1's face, hair only.\n"
                       "<Picture 2>: hand details for Subject 1.\n"
                       "[Shot 1]\nA person speaking.\n[Shot 2]\n"
                       "Close-up of both hands folding <Picture 1>. Fixed camera. Hands per <Picture 2>.")
        self.row = dict(shot=1,output_start=48,visual_only=False,text="Example.",
                        subject_roles={"1":"person"},c1_authored_cut_v1=True)
        self.route = dict(prompt="<Picture 1>: hand details for Subject 1.\n[Shot 1]\nFold <Picture 2>.",
                          route_audio_slot_1=2)
        for i, v in enumerate([2,1,3,4,0,0,0,0,0],1):
            self.route.update({"route_slot_"+str(i):v,"crop_"+str(i):False,"compose_scene_"+str(i):False})

    def run_case(self, script=None, row=None, route=None):
        return json.loads(isolate(script or self.script, json.dumps(row or self.row),
                                  json.dumps(route or self.route)))

    def test_layout(self):
        option = PPCShotReferenceSceneRoute.INPUT_TYPES()["optional"]
        self.assertEqual(list(option)[-6:],["scope_spoken_hands", "scope_continued_presenter", "scope_outfit_slots", "label_active_sheet", "separate_overhead_cast", "isolate_hands_voiceover"])
        self.assertIs(option["scope_spoken_hands"][1]["default"],False)

    def test_tail_only(self):
        expected = dict(self.route,route_slot_3=0,route_slot_4=0)
        self.assertEqual(self.run_case(),expected)
        self.assertEqual(self.run_case(route=expected),expected)

    def test_role_and_protection(self):
        for key in ("first_frame_enabled","last_frame_enabled","authored_insert","carry_image",
                    "guide_enabled","protected_ranges","reference_video","visual_only","continuation"):
            self.assertEqual(self.run_case(row=dict(self.row,**{key:True})),self.route)
        for roles in ({"1":"person","2":"person"},{"1":"object"}):
            self.assertEqual(self.run_case(row=dict(self.row,subject_roles=roles)),self.route)

    def test_directives(self):
        for extra in (" Show her face.", " Tilt up to her eyes.", " 镜面倒影", " 指定首帧",
                      " <Picture 4>", " <picture 4>", " <Video 1>", " Keep all references.",
                      " A portrait.", " A poster.", " Cut to a mirror."):
            self.assertEqual(self.run_case(script=self.script+extra),self.route)

    def test_layout_conflicts(self):
        for change in (dict(route_slot_3=2),dict(route_slot_3=0),dict(crop_4=True),
                       dict(compose_scene_1=True),dict(scene_condition_slot=1),
                       dict(prompt=self.route["prompt"]+" <Picture 3>"),
                       dict(prompt=self.route["prompt"]+" <Picture 4>")):
            route=dict(self.route,**change)
            self.assertEqual(self.run_case(route=route),route)

    def test_malformed(self):
        for x in ("bad","[]","null","{}"):
            self.assertEqual(isolate(self.script,x,x),x)

    def test_exclusion_matches_both_descriptions(self):
        for text in ("Her face is not in the frame.", "His face remains off-screen.",
                     "不露脸。", "面部不入镜。"):
            source = self.script+"\n"+text
            route = dict(self.route,prompt=self.route["prompt"]+"\n"+text)
            self.assertEqual(self.run_case(source,route=route),dict(route,route_slot_3=0,route_slot_4=0))
            self.assertEqual(self.run_case(source),self.route)
            self.assertEqual(self.run_case(route=route),route)
            for extra in (" Later she appears.", " Then her face is visible.", " 随后露脸。",
                          " Her profile comes into view.", " Show the presenter."):
                self.assertEqual(self.run_case(source+extra,route=route),route)

    def test_generated_sound_only(self):
        from yunlu_nodes.spoken_hand_scope import _KEEP, _SOUND, _VOICE, _OFF
        sample = ("retention_analysis:\n"+_KEEP+"\n"+self.route["prompt"]+
                  "\n<d>Stay close.</d>\n"+_SOUND+_VOICE)
        route = dict(self.route,prompt=sample)
        result = self.run_case(route=route)
        self.assertIn(_OFF,result["prompt"])
        self.assertNotIn(_KEEP,result["prompt"])
        self.assertIn("<d>Stay close.</d>",result["prompt"])
        self.assertEqual(result["route_audio_slot_1"],2)
        self.assertEqual(self.run_case(script=self.script+"\n<d>"+_VOICE+"</d>",route=route)["prompt"],sample)
        for v in (sample.replace(_SOUND,""), sample+_VOICE, sample.replace("</d>","")):
            self.assertEqual(self.run_case(route=dict(route,prompt=v))["prompt"],v)

    def test_requested_face_and_conflicting_return(self):
        from yunlu_nodes.spoken_hand_scope import _SOUND, _VOICE
        for direction in ("镜头切至她的侧脸。", "让她的脸清晰可见。", "Face is visible.",
                          "不露脸。镜头切至她的侧脸。", "出现人物五官", "Show her profile.",
                          "The camera moves to the presenter.", "Face becomes visible.",
                          "脸清晰可见。", "切至主角面容。", "A woman's face fills the screen."):
            for prefix in ("", "不露脸。", "Her face is not in the frame. "):
                for where in ("source", "compiled", "both"):
                    note = "\n"+prefix
                    source = self.script+note+(direction if where!="compiled" else "")
                    prompt = self.route["prompt"]+note+(direction if where!="source" else "")
                    route = dict(self.route,prompt=prompt+"\n"+_SOUND+_VOICE)
                    self.assertEqual(self.run_case(source,route=route),route,(where,prefix,direction))
