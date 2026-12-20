import unittest
from ppc_workflow_nodes.shot_visibility import _role, _valid, _shot_contract, _product_scene
from yunlu_nodes.fixed_lazy_video import PPCFixedLazyVideo8


class TestShotVisibility(unittest.TestCase):
    def setUp(self):
        self.seg = dict(shot=0, visual_only=False, guide_enabled=False, text="Check.",
                        speaker_units=[{"subject":"1"}], identity_subjects=["1"],
                        declared_subjects=["1"], subject_roles={"1":"person"})
        self.body = "Hands only. <d>Check.</d>"
        self.prefix = ("MULTI-WINDOW SYSTEM CONSTRAINTS (test)\n"
                       "Mouth logic: show mouth\n"
                       "The lips are closed on the first frame; speak until the window ends.\n")
        self.script = "[Shot 1]\n" + self.body

    def test_roles(self):
        for text, expected in [
            ("Hands only. <d>Visible face.</d>", "hands"),
            ("无人出镜。画外音 <d>看向镜头</d>", "product_or_scene"),
            ("Face visible. Voice-over.", "review"),
            ("Show the certificate. Hands only.", "review"),
            ("无口播。", "review"), ("面部特写", "presenter"),
            ("不露脸。只露手。", "hands"), ("闪回。无人出镜。", "review")
        ]:
            self.assertEqual(_role(text), expected, text)

    def test_legacy(self):
        self.assertIs(PPCFixedLazyVideo8.INPUT_TYPES()["optional"]["protect_shot_scene"][1]["default"], False)
        with self.assertRaisesRegex(RuntimeError, "PRIVATE_PLAN_GUARD"):
            PPCFixedLazyVideo8().expand(False, "{}", protect_shot_scene=True)
        self.assertEqual(_shot_contract("legacy", self.script, None, None), "legacy")

    def test_hands(self):
        orig = self.prefix + self.body
        new = _shot_contract(orig, self.script, self.seg, 1)
        self.assertIn(self.body, new)
        self.assertNotIn("Mouth logic:", new)
        for flag in ["continuation", "first_frame_enabled", "guide_enabled", "visual_only"]:
            self.assertEqual(_shot_contract(orig, self.script, dict(self.seg, **{flag:True}), 1), orig)
        for extra in ["montage", "展示证书", "<d>", "<Subject 2>", "locked first frame"]:
            self.assertEqual(_shot_contract(orig, extra + "\n" + self.script, self.seg, 1), orig)

    def test_product(self):
        body = "No person appears. Product alone. Voice-over. <d>Check.</d>"
        script = "[Shot 1]\n" + body
        orig = self.prefix + "No watermark.\n{{product_ref}} {{person_ref}} <Audio 1>\n" + body + "\noverall_soundscape:\nRoom tone."
        out = _product_scene(orig, script, self.seg, None)
        self.assertNotIn("{{person_ref}}", out)
        for part in ["No watermark.", body, "<Audio 1>", "{{product_ref}}", "Room tone."]:
            self.assertIn(part, out)
        for bad in [None, "1", ["1","2"], []]:
            self.assertEqual(_product_scene(orig, script, dict(self.seg, declared_subjects=bad), None), orig)
        self.assertFalse(_valid("<d>bad", self.seg, orig))


    def test_silent_insert_scene_binding(self):
        from ppc_workflow_nodes.shot_visibility import _silent_insert
        shot = ("Hold for 3 seconds. Close-up of the product in <Scene 1>. "
                "No people or hands. No speech. Quiet room tone only.")
        local = "[Shot 1]\nSilent hold" + shot[4:]
        self.assertEqual(_role(shot), "product_or_scene")
        self.assertTrue(_silent_insert(shot, local, shot, 1))
        self.assertFalse(_silent_insert(shot, local, shot, None))
        self.assertFalse(_silent_insert(shot, local, "<Scene 2>" + shot, 1))
        self.assertFalse(_silent_insert(shot, local.replace("3 seconds", "2 seconds"), shot, 1))
        self.assertNotEqual(_role(shot + " Her hands enter."), "product_or_scene")

    def test_hands_scope_preserves_local_action(self):
        from ppc_workflow_nodes.shot_visibility import _hands_header
        detail = "detailed_description:\n[Shot 1]\nHands only. <d>Keep the silver earrings.</d>"
        identity = "Hair, bangs, blue jacket, earrings remain consistent."
        protected = "Keep the product logo unchanged. Hair, jacket and lighting remain consistent."
        original = "summary:\n" + identity + " " + protected + "\n" + detail
        new = _hands_header(original)
        self.assertIn("blue jacket", new)
        self.assertIn(protected, new)
        self.assertNotIn("bangs", new)
        self.assertTrue(new.endswith(detail))
        self.assertEqual(_hands_header(identity), identity)

    def test_silent_speaker_reference(self):
        import json
        from ppc_workflow_nodes.shot_visibility import _without_voice
        script = "<Subject 1> (S1), voice identity referenced by <Audio 1>."
        seg = dict(visual_only=True)
        binding = {"audio_1":{"filename":"ref.wav"}, "image_1":{"filename":"test.png"}}
        values = dict(use_character=False, audio_1="ref.wav", audio_2="", audio_3="",
                      generation_prompt="[Shot 1]\nNo speech.\noverall_soundscape: Room tone.",
                      input_bindings_json=json.dumps(binding))
        new = _without_voice(values, script, seg)
        self.assertEqual(new["audio_1"], "")
        self.assertEqual(json.loads(new["input_bindings_json"]), {"image_1":binding["image_1"]})
        self.assertEqual(values["audio_1"], "ref.wav")
        for extra in ["\n<Audio 1>", "\nOriginal audio", "\n保留原声"]:
            self.assertIs(_without_voice(values, script+extra, seg), values)
        for delta in [dict(audio_2="two.wav"),dict(use_character=True),
                      dict(audio_1="wrong.wav"),dict(input_bindings_json="bad"),
                      dict(generation_prompt="[Shot 1] No speech. <Audio 1>")]:
            candidate = dict(values, **delta)
            self.assertIs(_without_voice(candidate, script, seg), candidate)
        for delta in [dict(visual_only=False),dict(text="hello"),dict(continuation=True)]:
            self.assertIs(_without_voice(values, script, dict(seg, **delta)), values)
