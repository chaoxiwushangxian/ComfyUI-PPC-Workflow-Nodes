import copy
import unittest

from yunlu_nodes.wardrobe_slots import isolate
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class OutfitSelectionTests(unittest.TestCase):
    def setUp(self):
        self.source = (
            "[Shot 1] The presenter wears a linen dress from <Picture 6>.\n"
            "[Shot 2] The presenter wears a silk blouse from <Picture 7>."
        )
        ids = [4, 6, 7]
        slots = ids + [0] * 6
        self.meta = dict(
            prompt="Show <Picture 1> with <Picture 2>.\n"
                   "Declared uploaded references, with their original user roles: "
                   "<Picture 1>, <Picture 2>, <Picture 3>.",
            visual_only=True, native_audio=True, shot=0, identity_subjects=["3"],
            declared_subjects=["3"], guide_enabled=False, first_frame_enabled=False,
            carry_image=False, boundary_image_inherit=False, text="", speaker_units=[],
            source_blocks=[], continuation=False, original_slots=ids, slot_indices=slots,
            bindings=[dict(local_picture=i, original_slot=x, role="declared_reference",
                           roles=["declared_reference"], subject_ids=[], subject_roles=[])
                      for i, x in enumerate(ids, 1)],
        )
        self.out = dict(
            prompt="<Picture 1> supplies identity only. Use <Picture 2>. "
                   "Wardrobe reference from <Picture 2> for a linen dress. "
                   "The outfit sets remain separate, with no mixed wearing.\n"
                   "Additional an unbound reference is a literal face-detail crop of the same <Subject 3>. "
                   "Compare it with the original identity images only to preserve facial features. "
                   "It is not a shot, keyframe, scene, costume or camera target. "
                   "Never display the reference still or face card in the video.\n",
            authored_insert_enabled=False, authored_insert_needs_labels=False,
            authored_insert_slot=0, scene_condition_slot=0,
            route_audio_slot_1=0, route_audio_slot_2=0, route_audio_slot_3=0,
        )
        for i, pos in enumerate(slots, 1):
            self.out[f"route_slot_{i}"] = self.meta[f"slot_{i}"] = pos
            self.out[f"crop_{i}"] = self.out[f"compose_scene_{i}"] = False

    def test_opt_in(self):
        options = PPCShotReferenceSceneRoute.INPUT_TYPES()["optional"]
        self.assertIs(options["scope_outfit_slots"][1]["default"], False)

    def test_trailing_slot_only(self):
        snapshot = copy.deepcopy(self.out)
        result = isolate(self.meta, self.out, self.source)
        self.assertEqual(self.out, snapshot)
        self.assertEqual(result, dict(snapshot, route_slot_3=0,
                                      prompt=snapshot["prompt"].split("Additional")[0]))
        self.assertIs(isolate(self.meta, result, self.source), result)

    def test_ambiguous_roles_fail_closed(self):
        for patch in (dict(protected_frames=[0]), dict(guide_enabled=True),
                      dict(subjects=2, identity_subjects=["3", "4"]),
                      dict(text="Yes"), dict(first_frame_enabled=True),
                      dict(visual_only=False), dict(shot=True), dict(shot=1)):
            self.assertIs(isolate(dict(self.meta, **patch), self.out, self.source), self.out)
        self.meta["bindings"][-1]["subject_ids"] = ["4"]
        self.assertIs(isolate(self.meta, self.out, self.source), self.out)

    def test_preserve_inserts_audio_and_explicit_usage(self):
        for patch in (dict(crop_2=True), dict(compose_scene_3=True),
                      dict(route_audio_slot_1=1), dict(scene_condition_slot=7),
                      dict(authored_insert_slot=3), dict(route_slot_3=1),
                      dict(prompt=self.out["prompt"]+"Include <Picture 3>.")):
            candidate = dict(self.out, **patch)
            self.assertIs(isolate(self.meta, candidate, self.source), candidate)

    def test_original_script_controls_eligibility(self):
        for source in (self.source.replace("[Shot 2]", "[Shot 1]"),
                       self.source.replace("silk blouse", "glass bowl"),
                       self.source.replace("presenter", "presenter beside <Picture 7>"),
                       self.source.replace("presenter", "models side by side")):
            self.assertIs(isolate(self.meta, self.out, source), self.out)


    def test_global_indirect_and_unbound_requests(self):
        for source in (
            "Keep <Picture 7> visible in every shot.\n" + self.source,
            self.source + "\nUse <Picture 7> as the background for all shots.",
            self.source.replace("[Shot 1]", "[Shot 1] A second model stands behind the presenter."),
            self.source.replace("[Shot 1]", "[Shot 1] Keep the seventh reference visible."),
            self.source.replace("wears a linen", "never wears a linen"),
            "[Shot 1] Keep the previous look.\n" + self.source.replace("[Shot 2]", "[Shot 3]").replace("[Shot 1]", "[Shot 2]"),
            self.source.replace("[Shot 1]", "[Shot 1] With Subject 8 present."),
            self.source + " Include <Picture 7> as a label.",
            self.source + " Keep slot 7.",
            self.source.replace("wears a silk", "does not wear a silk"),
            self.source + " 全程沿用第七张图片。",
        ):
            with self.subTest(source=source):
                self.assertIs(isolate(self.meta, self.out, source), self.out)

    def test_no_cross_shot_or_secondary_wearer(self):
        for note in (
            "Another woman stands beside her.", "A man joins the presenter.",
            "Keep the blouse from Shot 2 visible on the hanger.", "Show both outfits.",
            "Keep the silk blouse in view.", "Keep reference seven visible.",
            "No outfit change.", "A second presenter appears.", "Her sister is also here.",
            "Use the other photo.", "Don't change outfits.", "A new woman stands in back.",
            "Next to a mannequin.", "The previous look is still visible.",
        ):
            for source in (self.source.replace("[Shot 1]", "[Shot 1] "+note),
                           self.source.replace("[Shot 2]", note+"\n[Shot 2]")):
                with self.subTest(source=source):
                    self.assertIs(isolate(self.meta, self.out, source), self.out)
        second = self.source.split("[Shot 2] ")[1]
        for source in (self.source.replace("The presenter wears a silk", "Her sister wears a silk"),
                       second+"\n"+self.source.replace(second, "The presenter smiles.")):
            self.assertIs(isolate(self.meta, self.out, source), self.out)

    def test_shared_instructions_may_appear_before_or_after_shots(self):
        for note in ("Keep reference seven visible.", "Another woman stands beside her.",
                     "No outfit change.", "The silk blouse from Shot 2 is visible on the table.",
                     "A man joins the presenter.", "The seventh image is visible.",
                     "Both looks remain in frame.", "A blouse appears on the table.",
                     "另一位模特入镜。", "全程保留第七套。"):
            for script in (note+"\n"+self.source, self.source+"\noverall_soundscape:\n"+note,
                           self.source+"\noverall_soundscape:\nRoom tone.\nnon_diegetic_music:\n"+note):
                with self.subTest(script=script):
                    self.assertIs(isolate(self.meta, self.out, script), self.out)

    def test_other_people_and_unbound_outfit_mentions(self):
        for note, expected in (("A child stands beside her.",7), ("Two kids walk by.",7),
                               ("The silk blouse is visible on the table.",7),
                               ("The silk blouse is draped over her shoulder.",7),
                               ("A blouse falls.",7), ("She smiles at the camera.",0),
                               ("The linen dress sways slightly.",0)):
            for script in (note+"\n"+self.source, self.source+"\noverall_soundscape: Quiet room tone.\n"+note,
                           self.source.replace("[Shot 2]",note+"\n[Shot 2]")):
                with self.subTest(script=script):
                    self.assertEqual(isolate(self.meta,self.out,script)["route_slot_3"],expected)
