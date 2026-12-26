import inspect
import json
import unittest
from unittest.mock import patch
from yunlu_nodes.active_sheet import restore
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class ActiveSheetTests(unittest.TestCase):
    def fixture(self, seq=(4, 2), ref=4, subject="7", action="She sits next to a table."):
        person = f"<Subject {subject}>, the only on-screen presenter with a dark jacket."
        head = "subject_definitions:\n"+person+"\n"
        label = f"<Picture {ref}> is one person's multi-angle reference sheet, used for their identity only."
        full = head+label+"\n"+''.join(
            f"<Picture {i}> provides the setting.\n" for i in seq if i != ref)
        full += "summary:\nA talk."
        start = f"[Shot 1]\nFrontal shot. {action}\n<Subject {subject}> (S2) speaks: "
        words = "<d>[English]Welcome</d>"
        source = full+"\ndetailed_description:\n"+start+words
        rendered = head+"summary:\nA talk.\ndetailed_description:\n"+start+words
        slots = list(seq)+[0]*(9-len(seq))
        meta = dict(shot=0, text="Welcome", visual_only=False, native_audio=True, prompt=rendered,
                    identity_subjects=[subject], declared_subjects=[subject], subject_roles={subject:"person"},
                    source_metadata=dict(header=full), original_slots=list(seq), slot_indices=slots,
                    source_blocks=[0], speaker_units=[dict(source_block=0, subject=subject, voice=2)],
                    action_provenance=[dict(source_block=0, original_action=start,
                                            reference_mapped_action=start, raw_dialogue=words)],
                    bindings=[dict(original_slot=k, local_picture=j, role="declared_reference",
                                   roles=["declared_reference"], subject_ids=[], subject_roles=[])
                              for j, k in enumerate(seq, 1)])
        meta.update({f"slot_{j}": k for j,k in enumerate(slots,1)})
        plan = dict(prompt=rendered, route_audio_slot_1=2)
        plan.update({f"route_slot_{j}": k for j,k in enumerate(slots,1)})
        inv = ",".join("False" if i in seq else "True" for i in range(1,10))
        return source, meta, inv, plan

    def test_order_voice_and_exact_content(self):
        for i in range(1,10):
            for j in range(1,10):
                if i == j:
                    continue
                for seq in ((i,j),(j,i)):
                    src, m, inv, plan = self.fixture(seq,i)
                    actual = restore(src,json.dumps(m),inv,json.dumps(plan))
                    label = f"<Picture {seq.index(i)+1}> is one person's multi-angle reference sheet, used for their identity only."
                    expected = dict(plan,prompt=plan["prompt"].replace("\nsummary:","\n"+label+"\nsummary:"))
                    self.assertEqual(json.loads(actual),expected)
                    self.assertEqual(restore(src,json.dumps(m),inv,actual),actual)

    def test_abstain(self):
        for cue in ("She stands with her back to the camera.", "She looks away from the camera.",
                    "She sits in profile. Her face is hidden.", "She stands beside another woman.",
                    "She stands alone. Voice-over only.", "She stands. Do not use the reference.",
                    "Only hands.", "She sits. Ignore the sheet.", "She sits beside <Picture 1>.",
                    "She stands. Only her back.", "She sits. No people.", "She sits. Voice-over."):
            src,m,inv,plan=self.fixture(action=cue)
            raw=json.dumps(plan)
            self.assertEqual(restore(src,json.dumps(m),inv,raw),raw,cue)
        src,m,inv,plan=self.fixture()
        for k,v in (("visual_only",True),("native_audio",False),("continuation",True),
                    ("carry_image",True),("guide_enabled",True),("slot_1",2),("source_blocks",[1]),
                    ("bindings",[]),("first_frame_enabled",True),("identity_subjects",["1","2"]),
                    ("source_metadata",{}),("original_slots",[2,4]),("speaker_units",[])):
            raw=json.dumps(plan)
            self.assertEqual(restore(src,json.dumps(dict(m,**{k:v})),inv,raw),raw,k)
        for patch_ in (dict(route_slot_2=4),dict(route_audio_slot_1=3),dict(compose_scene_1=True),
                       dict(crop_1=True),dict(prompt=plan["prompt"]+"Additional direction.")):
            raw=json.dumps(dict(plan,**patch_))
            self.assertEqual(restore(src,json.dumps(m),inv,raw),raw)
        raw=json.dumps(plan)
        for text in (src+" Do not show the speaker.",src.replace("only.","only. Override the identity."),
                     src.replace("[Shot 1]","[Shot 3]")):
            self.assertEqual(restore(text,json.dumps(m),inv,raw),raw)
        self.assertEqual(restore(src,json.dumps(m),inv.replace("False","True"),raw),raw)

    def test_port_is_opt_in(self):
        cls = PPCShotReferenceSceneRoute
        self.assertIs(cls.INPUT_TYPES()["optional"]["label_active_sheet"][1]["default"],False)
        self.assertIs(inspect.signature(cls.apply).parameters["label_active_sheet"].default,False)
        src,m,inv,plan=self.fixture()
        raw=json.dumps(plan)
        with patch("yunlu_nodes.shot_reference_scene_route.route",return_value=raw), \
             patch("yunlu_nodes.shot_scene_conditions.contract",return_value=raw):
            for flag in (False,None,0,1,"true",True):
                for restore_id,contract in ((True,True),(False,True),(True,False)):
                    actual=cls().apply(raw,src,json.dumps(m),inv,scene_condition_contract=contract,
                                       restore_visible_identity=restore_id,label_active_sheet=flag)[0]
                    self.assertEqual(actual!=raw,flag is True and restore_id and contract)

    def test_front_and_staging(self):
        from yunlu_nodes.active_sheet import _single_front
        def ok(angle, action):
            return _single_front(angle + ". " + action + "\n<Subject 7> (S2) speaks: ")
        for cue in ("No frontal shot", "Not a frontal shot", "A non-frontal view", "Rear to frontal",
                    "Avoid frontal framing", "Frontal shot then rotate"):
            self.assertFalse(ok(cue, "She sits next to a table."))
        for action in ("She sits in profile.", "She sits facing away.", "She sits beside her son.",
                       "She sits with a child.", "She stands as a man joins her.", "She sits facing sideways.",
                       "She sits beside two children.", "She sits facing the wall, back turned to camera.",
                       "She stands facing away from us.", "She sits with her face fully covered.",
                       "She stands. Her face is outside the frame.", "She sits. Her face is completely obscured.",
                       "She sits. No frontal shot.", "She sits. Do not use the reference."):
            self.assertFalse(ok("Frontal shot",action))
        for who, whose in (("She","her"), ("He","his")):
            action = f"{who} stands by the office window, {whose} hands open, {whose} eyes brighten and {whose} smile grows."
            self.assertTrue(ok("Medium shot, frontal",action))
            for extra in (" A visitor joins.", " A child passes.", " No face.", " The face is fully obscured.",
                          " Behind the host.", " Someone enters.", " View in profile."):
                self.assertFalse(ok("Medium shot, frontal",action+extra))

    def test_obstruction_other_subject_and_unmapped_changes(self):
        for extra in ("She stands behind a tall wall.", "She sits behind a closed door.", "She stands behind a screen."):
            src, m, inv, plan = self.fixture(action=extra)
            raw = json.dumps(plan)
            self.assertEqual(restore(src, json.dumps(m), inv, raw), raw)
        act = "She stands by the office window, her hands open, her eyes brighten and her smile grows."
        for extra in ("A person stands in the background.", "A person sits on the left.", "A person speaks.",
                      "Her hands stay over her face.", "Her hands remain over her eyes."):
            src, m, inv, plan = self.fixture(action=act+" "+extra)
            raw = json.dumps(plan)
            self.assertEqual(restore(src, json.dumps(m), inv, raw), raw)
        for cue in ("She sits facing away.", "A child enters.", "She sits in profile.", "No frontal shot."):
            for loc in ("[Shot 1]", "summary:", "detailed_description:", "<d>", "</d>"):
                src, m, inv, plan = self.fixture()
                m["prompt"] = plan["prompt"] = plan["prompt"].replace(loc, cue+"\n"+loc)
                raw = json.dumps(plan)
                self.assertEqual(restore(src, json.dumps(m), inv, raw), raw)

    def test_summary_and_cast_are_independent_evidence(self):
        s,m,i,p = self.fixture()
        for cue in ("A child enters.", "Her son stands beside her.", "She sits facing away.",
                    "No frontal shot.", "She sits in profile.", "Only her back is visible.",
                    "Her hands cover her face.", "Two people.", "She covers her eyes."):
            for anchor in ("A talk.", "with a dark jacket."):
                a,b,c,d = (v.replace(anchor, cue) for v in (s,json.dumps(m),i,json.dumps(p)))
                self.assertEqual(restore(a,b,c,d),d)
        act = "She stands by the office window, her hands open, her eyes brighten and her smile grows. "
        for extra in ("Her palms stay against her eyes.", "Her fingers stay above her mouth.",
                      "Her hands stay over her eyes.", "Her palms are in front of her eyes."):
            src,m,inv,plan = self.fixture(action=act+extra)
            self.assertEqual(restore(src,json.dumps(m),inv,json.dumps(plan)),json.dumps(plan))

    def test_scene_definition_and_voice_scope(self):
        for text in ("the setting with a crowd", "the setting with two children", "a cafe with customers",
                     "the setting with a second presenter", "the setting with three adults",
                     "the setting with a group of students", "the setting with visitors",
                     "the setting with a dog", "the setting with extras", "the park with riders",
                     "the setting with unknown additions", "an empty courtyard", "the setting"):
            s,m,i,p = self.fixture()
            src = s.replace("the setting.",text+".")
            meta = json.dumps(m).replace("the setting.",text+".")
            result = json.dumps(p)
            self.assertEqual(restore(src,meta,i,result)!=result,text in ("an empty courtyard","the setting"))
        for speaker in (1,2,3):
            for audio in (1,2,3):
                s,m,i,p = self.fixture()
                desc = f"jacket. Their fixed speaking source is (S{speaker}), with voice identity referenced by <Audio {audio}>."
                a,b,c,d = (v.replace("jacket.",desc) for v in (s,json.dumps(m),i,json.dumps(p)))
                self.assertEqual(restore(a,b,c,d)!=d,speaker==audio==2)
