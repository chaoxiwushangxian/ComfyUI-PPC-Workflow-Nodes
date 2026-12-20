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


    def test_explicit_layout_and_second_actor(self):
        job = (2, [1], {})
        for phrase in (
            "Use a precomposed image.", "Do not separate the references.",
            "Keep the original framing.", "Merge both references into one image.",
            "Another child appears.", "第二人出场。", "第二个孩子入画。", "Another woman enters.", "A second man appears.", "Two adults in frame.",
            "将人物与背景合成一张图。", "不要分图。", "保留原构图。", "两人同框。",
            "另一名男子走入画面。", "三人一起出镜。", "将两张参考图合并为一幅画面。",
        ):
            with self.subTest(phrase=phrase):
                self.assertFalse(keep_separate(self.source + phrase, self.meta, self.plan, job))
                changed = dict(self.plan, prompt=self.plan["prompt"] + phrase)
                self.assertFalse(keep_separate(self.source, self.meta, changed, job))
                other = self.source + "\n[Shot 2]\n" + phrase
                self.assertTrue(keep_separate(other, self.meta, self.plan, job))
                spoken = self.source.replace("早上好。", phrase)
                self.assertTrue(keep_separate(spoken, self.meta, self.plan, job))

    def test_explicit_layout_scope(self):
        for phrase in ("Do not separate the references.", "保留原构图。"):
            source = self.source.replace("An example.", phrase)
            self.assertFalse(keep_separate(source, self.meta, self.plan, (2, [1], {})))
        for phrase in ("No other child appears.", "不要出现第二人。", "第二人称叙述。", "Another cup appears.", "A second door opens.", "两个杯子同框。",
                       "No other people appear.", "No other adults appear.", "不要两人同框。", "合成材料。", "Keep the original clothing."):
            self.assertTrue(keep_separate(self.source + phrase, self.meta, self.plan, (2, [1], {})))

    def test_layout_lock_in_actual_route(self):
        source = self.source
        for phrase in ("Keep the original framing.", "禁止分图。", "另一名男子走入画面。", "第二人出场。", "Another child appears."):
            self.source = source + phrase
            old = self.run_route(separate_speaker_scene=False)
            self.assertTrue(old["compose_scene_1"])
            self.assertEqual(old, self.run_route(separate_speaker_scene=True))
            self.assertEqual(old, self.run_route())
        self.source = source.replace("早上好。", "禁止分图。")
        self.assertFalse(self.run_route(separate_speaker_scene=True)["compose_scene_1"])

    def test_cast_instruction_overrides_single_binding(self):
        for phrase in ("A second presenter enters.", "One more person appears.",
                       "No presenter is visible.", "Only hands in frame.",
                       "Reflection of the presenter.", "另一位讲解员入镜。",
                       "仅展示手部。", "人物不入画。", "背影入画。", "双人同框。"):
            with self.subTest(phrase=phrase):
                changed = dict(self.plan, prompt=self.plan["prompt"] + phrase)
                self.assertFalse(keep_separate(self.source, self.meta, changed, (2, [1], {})))
                self.assertFalse(keep_separate(self.source + phrase, self.meta, self.plan, (2, [1], {})))

    def test_other_shots_and_dialogue_are_not_cast_instructions(self):
        source = self.source.replace("早上好。", "另一位讲解员入镜。") + "\n[Shot 2]\nOnly hands in frame."
        plan = dict(self.plan, prompt=self.plan["prompt"].replace("早上好。", "A second presenter enters."))
        self.assertTrue(keep_separate(source, self.meta, plan, (2, [1], {})))

    def test_no_actor_change_for_object_or_camera_direction(self):
        for phrase in ("A second cup enters.", "Back door opens.", "Reflection of the window.",
                       "No other people appear.", "No one else.", "不出现其他人物。"):
            p = dict(self.plan, prompt=self.plan["prompt"] + phrase)
            self.assertTrue(keep_separate(self.source, self.meta, p, (2, [1], {})))


    def test_single_source_identity_line(self):
        from yunlu_nodes.speaker_scene import _single_identity_line
        definition = "<Picture 8> is the identity reference for <Subject 1>."
        local = definition.replace("8", "1")
        source = definition + "\nsummary:\nExample"
        tail = "summary:\n[Shot 1]\n<d>Keep this. Keep this.</d>"
        for newline in ("\n", "\r\n"):
            plan = dict(self.plan, route_slot_1=8, prompt=(local + newline) * 2 + tail)
            fixed = _single_identity_line(plan, source, self.meta)
            self.assertEqual(fixed["prompt"], local + newline + tail)
            self.assertEqual(plan["prompt"], (local + newline) * 2 + tail)
            self.assertIs(fixed, _single_identity_line(fixed, source, self.meta))
            for original in (source.replace("8", "7"), definition + newline + source, "", "<d>" + source):
                self.assertIs(plan, _single_identity_line(plan, original, self.meta))

    def test_keep_distinct_or_nonidentity_lines(self):
        from yunlu_nodes.speaker_scene import _single_identity_line
        for line in ("<Picture 1> scene for <Subject 1>.", "<Picture 1> identity for <Subject 2>.",
                     "<Picture 1> identity and <Picture 2> for <Subject 1>.", "A wall."):
            source = line + "\nsummary:\nExample"
            plan = dict(self.plan, prompt=line + "\n" + source)
            self.assertIs(plan, _single_identity_line(plan, source, self.meta))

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

    def test_declared_setting(self):
        definition = " is the indoor space and background anchor: warm lighting."
        head = "<Picture 2>" + definition + "\nsummary:\n"
        text = head + "[Shot 1]\nUse <Picture 1> in front of the wall from <Picture 2>. <d>Hi</d>"

        def ok(source=head, prompt=text):
            return keep_separate(source, self.meta, dict(self.plan, prompt=prompt), (2, [1], {}))

        self.assertTrue(ok())
        self.assertTrue(ok(head.replace("\n", "\r\n")))
        for bad in (head + "voiceover", head.replace("2", "3"), head.replace("warm", "cold"),
                    head.replace("is the", "is not the"), head + "split-screen",
                    "<d>" + head + "</d>", "<Picture 2> is an item.\n" + head):
            self.assertFalse(ok(bad))
        for bad in (text.replace("from", "not from"), text.replace("from", "ignore"),
                    text.replace("from <Picture 2>.", "").replace("Hi", "from <Picture 2>"),
                    text + " [Shot 2]", text + " <Picture 3>", text + " overlay"):
            self.assertFalse(ok(prompt=bad))

    def test_remapped_setting(self):
        head = "<Picture 2> is the scene reference.\nsummary:\n"
        text = head + "[Shot 1]\n<Picture 1> stands in <Picture 2>. <d>Hi</d>"
        self.meta["bindings"][1]["original_slot"] = 7
        plan = dict(self.plan, prompt=text, route_slot_2=7)
        self.assertTrue(keep_separate(head.replace("2", "7"), self.meta, plan, (7, [1], {})))
        self.assertFalse(keep_separate(head, self.meta, plan, (7, [1], {})))

    def location_example(self):
        head = ("subject_definitions:\n<Picture 1> is the speaker identity.\n"
                "<Picture 2> is the gallery background anchor: tall windows.\n")
        shot = ("[Shot 1]\n<Subject 1> from <Picture 1> is the only person in frame. "
                "Use the windows from <Picture 2>. ")
        if self.plan["route_slot_3"]:
            head += "<Picture 3> supplies the wall color.\n"
            shot += "The people in <Picture 2> and <Picture 3> are replaced by him. "
        self.source = head + "summary:\nA presentation.\ndetailed_description:\n" + shot + "<d>Welcome</d>"
        self.plan["prompt"] = self.source

    def test_single_location(self):
        self.location_example()
        self.assertTrue(self.run_route()["compose_scene_1"])
        route = self.run_route(separate_speaker_scene=True)
        self.assertFalse(route["compose_scene_1"])
        self.assertEqual(route["route_slot_2"], 2)
        self.assertEqual(route["prompt"], self.run_without_contract()["prompt"])

    def test_location_replacement(self):
        self.plan["route_slot_3"] = 3
        self.meta["bindings"].append(dict(original_slot=3, local_picture=3, subject_ids=[],
                                         role="declared_reference", roles=["declared_reference"]))
        self.location_example()

        def ok(prompt, meta=None):
            return keep_separate(self.source, meta or self.meta, dict(self.plan, prompt=prompt),
                                 (2, [1], None), location=True)
        self.assertTrue(ok(self.source))
        for a, b in (("only person", "only speaker"), ("only person", "first person"),
                     ("replaced", "joined"), ("are replaced", "are not replaced"),
                     ("<Picture 3> are", "<Picture 2> are"), ("windows", "product"),
                     ("The people", "Picture-in-picture. The people")):
            self.assertFalse(ok(self.source.replace(a, b)), b)
        for fields in (dict(role="product_reference"), dict(local_picture=4),
                       dict(subject_ids=["2"]), dict(roles=["person_identity"])):
            updated = self.meta["bindings"][:2] + [dict(self.meta["bindings"][2], **fields)]
            self.assertFalse(ok(self.source, dict(self.meta, bindings=updated)))
        self.assertFalse(ok(self.source, dict(self.meta, visual_only=True)))
        self.assertFalse(ok(self.source, dict(self.meta, first_frame_enabled=True)))
        self.assertFalse(ok(self.source, dict(self.meta, identity_subjects=["1", "2"])))

    def test_three_slot_contract(self):
        from yunlu_nodes.shot_scene_conditions import contract
        self.plan["route_slot_3"] = 3
        self.meta["bindings"].append(dict(original_slot=3, local_picture=3, subject_ids=[],
                                         role="declared_reference", roles=["declared_reference"]))
        self.location_example()
        args = (json.dumps(self.plan), self.source, json.dumps(self.meta), ",".join(["false"]*3 + ["true"]*6))
        before = json.loads(contract(*args))
        self.assertTrue(before["compose_scene_1"])
        after = json.loads(contract(*args, separate_speaker_scene=True))
        self.assertFalse(after["compose_scene_1"])
        self.assertEqual([after[f"route_slot_{i}"] for i in range(1, 4)], [1, 2, 3])
        self.assertEqual(after["prompt"], self.source)
        self.assertEqual(after["route_audio_slot_1"], 1)
