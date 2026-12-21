import unittest
from yunlu_nodes.continued_presenter import cue
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class ContinuedPresenterTest(unittest.TestCase):
    def setUp(self):
        self.head = """subject_definitions:
<Subject 1> (S1), one adult presenter.
<Picture 7>: identity reference for Subject 1's face, hair only.
<Picture 2>: the front view of the single notebook.
<Picture 3>: hand details for Subject 1.
<Picture 4>: ambient lighting.
<Picture 8>: an earlier shot.
Product: one single notebook throughout.
Scene per <Picture 4>: studio.
[Shot 1]
Subject 1 is on camera with face per <Picture 7>, hands per <Picture 3>, notebook per <Picture 2> with front face toward camera.
[Shot 2]
"""
        self.body = (
            "Subject 1 on camera, with face and hand details per <Picture 3> unchanged. "
            "The notebook is still in both hands with front face toward camera.\n"
            "<d>Keep looking.</d>"
        )
        self.source = self.head + self.body
        self.row = dict(
            subject_roles={"1": "person"},
            declared_subjects=["1"],
            identity_subjects=["1"],
            visual_only=False,
            c1_authored_cut_v1=True,
            shot=1,
            text="Keep looking.",
        )
        self.route = dict(
            prompt=(
                "<Picture 1>: hand details for Subject 1.\nsummary:\n"
                "Use the setting shown in <Picture 2>.\n[Shot 1]\n"
                + self.body.replace("<Picture 3>", "<Picture 1>")
            ),
            route_audio_slot_1=2,
        )
        self.slots([3, 4, 8, 2, 7])

    def slots(self, ids):
        self.row.update(
            original_slots=ids,
            slot_indices=ids,
            bindings=[
                dict(local_picture=j, original_slot=v) for j, v in enumerate(ids, 1)
            ],
        )
        for j, v in enumerate(ids + [0] * (9 - len(ids)), 1):
            self.row["slot_" + str(j)] = v
            self.route["route_slot_" + str(j)] = v
            self.route["crop_" + str(j)] = self.route["compose_scene_" + str(j)] = False

    def test_default(self):
        opts = PPCShotReferenceSceneRoute.INPUT_TYPES()["optional"]
        self.assertIs(opts["scope_continued_presenter"][1]["default"], False)

    def test_preserve_order_and_dialogue(self):
        for ids in ([3, 4, 8, 2, 7], [3, 4, 7, 8, 2], [3, 4, 2, 7, 8]):
            self.slots(ids)
            new = cue(self.source, self.row, self.route)
            active = [v for v in ids if v != 8]
            self.assertEqual(
                [new[f"route_slot_{j}"] for j in range(1, 10)], active + [0] * 5
            )
            self.assertIn(
                f"<Picture {active.index(7) + 1}> supplies only the established identity",
                new["prompt"],
            )
            self.assertIn(
                f"<Picture {active.index(2) + 1}> supplies the front appearance",
                new["prompt"],
            )
            self.assertEqual(
                new["prompt"].split("summary:")[1],
                self.route["prompt"].split("summary:")[1],
            )
            self.assertEqual(new["route_audio_slot_1"], 2)
            self.assertIs(cue(self.source, self.row, new), new)

    def test_conflicts_and_new_requests(self):
        for text in (
            " Swap hands.",
            " Flip the item.",
            " A second subject enters.",
            " Show the back.",
            " Switch to a different item.",
            " Use <Picture 8>.",
            " Release the item.",
            " Do not show the face.",
            "换人。",
            "遮挡。",
            "翻转。",
            "画外音。",
        ):
            self.assertIs(
                cue(self.source + text, self.row, self.route), self.route, text
            )
            other = dict(self.route, prompt=self.route["prompt"] + text)
            self.assertIs(cue(self.source, self.row, other), other, text)

    def test_incomplete_or_protected(self):
        for field in (
            "carry_image",
            "guide_enabled",
            "protected_ranges",
            "reference_video",
            "continuation",
            "first_frame_enabled",
            "last_frame_enabled",
            "authored_insert_enabled",
            "visual_only",
        ):
            self.assertIs(
                cue(self.source, dict(self.row, **{field: True}), self.route),
                self.route,
            )
        for field in (
            "bindings",
            "slot_4",
            "identity_subjects",
            "original_slots",
            "declared_subjects",
            "slot_indices",
        ):
            self.assertIs(
                cue(self.source, dict(self.row, **{field: None}), self.route),
                self.route,
            )
        for word in (
            "unchanged",
            "still in both hands",
            "Subject 1 on camera",
            "front view",
            "throughout",
            "Scene per",
        ):
            self.assertIs(
                cue(self.source.replace(word, ""), self.row, self.route), self.route
            )

    def test_global_reference_must_stay(self):
        for note in ("used throughout", "required for every shot", "全程必须保留"):
            source = self.source.replace("an earlier shot.", note)
            self.assertIs(cue(source, self.row, self.route), self.route)
        for note in ("Scene per <Picture 8>.", "Follow <Picture 8>."):
            source = self.source.replace("[Shot 1]", note + "\n[Shot 1]")
            self.assertIs(cue(source, self.row, self.route), self.route)

    def test_global_and_speaker_conflicts(self):
        for note in (
            "所有图片必须使用。",
            "每张图都要保留。",
            "Use all supplied references.",
            "All supplied images are mandatory.",
            "Use every original picture.",
            "Keep the entire set of uploaded images.",
            "All 5 input photos are important.",
        ):
            for s in (note + "\n" + self.source, self.source + "\n" + note):
                self.assertIs(cue(s, self.row, self.route), self.route, note)
        for note in (
            "换物。",
            "笔记本变成瓶子。",
            "把商品翻过来。",
            "改由男主持接手。",
            "换手。",
            "换人。",
            "A new presenter takes over.",
            "Show the reverse side.",
            "Morph it into a ball.",
            "A guest joins.",
            "Hand it over.",
            "Reveal the underside.",
            "Switch to the rear.",
            "A different box appears.",
            "The item becomes a hat.",
        ):
            for place in ("source", "compiled"):
                s = (
                    self.source.replace("<d>", note + "\n<d>")
                    if place == "source"
                    else self.source
                )
                route = dict(self.route)
                if place == "compiled":
                    route["prompt"] = self.route["prompt"].replace(
                        "<d>", note + "\n<d>"
                    )
                self.assertIs(cue(s, self.row, route), route, (place, note))

    def test_unicode_dialogue_is_not_stage_direction(self):
        text = "<d>这个故事里，笔记本变成瓶子。</d>"
        route = dict(
            self.route,
            prompt=self.route["prompt"].replace("<d>Keep looking.</d>", text),
        )
        s = self.source.replace("<d>Keep looking.</d>", text)
        result = cue(s, self.row, route)
        self.assertEqual(result["route_slot_5"], 0)
        self.assertIn(text, result["prompt"])

    def test_unannounced_item_change(self):
        for new in ("bottle", "red notebook", "second notebook", "object", "thing"):
            for place in ("source", "compiled", "both"):
                s = (
                    self.source
                    if place == "compiled"
                    else self.source.replace("The notebook", "The " + new)
                )
                route = dict(self.route)
                if place != "source":
                    route["prompt"] = route["prompt"].replace(
                        "The notebook", "The " + new
                    )
                self.assertIs(cue(s, self.row, route), route, (new, place))
        for name in ("canvas", "wooden box", "tea tin"):
            before = self.source.replace("notebook per", "holding the " + name + " per")
            self.assertIs(cue(before, self.row, self.route), self.route)
