"""Synthetic two-person opening. No production inputs."""
from copy import deepcopy
import unittest

from yunlu_nodes.overhead_cast import eligible
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class OverheadSeparationTests(unittest.TestCase):
    def sample(self, angle="An overhead shot", cue=""):
        header = ("subject_definitions:\n"
                  "<Subject 1> uses <Picture 1>. The reference background and pose are not adopted.\n"
                  "<Subject 2> uses <Picture 2>. The reference background and pose are not adopted.\n"
                  "<Picture 3> supplies the setting.\n")
        intro = header + "summary:\n" + cue + "Two colleagues sort pencils.\n"
        action = ("[Shot 1] From 00:00.000 to 00:05.000,\n"
                  "Beat 1 — 00:00.000–00:05.000: " + angle + " of the table in <Picture 3>. "
                  "<Picture 1> identifies <Subject 1> without adopting the reference background or pose. "
                  "<Picture 2> identifies <Subject 2> without adopting the reference background or pose. "
                  "<Subject 1> (S1) speaks: ")
        line = "<d>These are blue.</d>"
        source = intro + action + line
        slots = [1,2,3] + [0]*6
        units = [dict(subject="1", source_block=0, voice=None)]
        event = dict(source_block=0, original_action=action, raw_dialogue=line, reference_mapped_action=action)
        binds = []
        for s in (1,2,3):
            role = "person_identity" if s < 3 else "declared_reference"
            binds.append(dict(local_picture=s, original_slot=s, role=role, roles=[role],
                              subject_ids=[str(s)] if s < 3 else [], subject_roles=["person"] if s < 3 else []))
        meta = dict(shot=0,segment_index=0,output_start=0,keep_start=0,first_frame_enabled=False,
                    carry_image=False,continuation=False,guide_enabled=False,visual_only=False,
                    boundary_image_inherit=False,native_audio=True,source_blocks=[0],text="These are blue.",
                    original_slots=[1,2,3],bindings=binds,subject_roles={"1":"person","2":"person"},
                    identity_subjects=["1","2"],speaker_units=units,action_provenance=[event],prompt=source,
                    source_metadata={"header":header},slot_indices=slots,keep_count=120)
        plan = dict(crop_used=False,prompt=source)
        for i,slot in enumerate(slots,1):
            meta["slot_"+str(i)] = slot
            plan["route_slot_"+str(i)] = slot
            plan["crop_"+str(i)] = False
        for i in range(1,4):
            plan["route_audio_slot_"+str(i)] = 0
        return source,meta,plan,3,{1,2},set()

    def test_scope(self):
        for angle in ("An overhead shot", "A top-down view", "A bird's-eye view"):
            for gap in ("", " ", "\n", "\t"):
                self.assertTrue(eligible(*self.sample(gap+angle),enabled=True))
            a = self.sample(angle)
            saved = deepcopy(a)
            self.assertTrue(eligible(*a,enabled=True))
            self.assertEqual(saved,a)
            self.assertFalse(eligible(*a))
            for bad in (None,False,0,1,"true"):
                self.assertFalse(eligible(*a,enabled=bad))

    def test_opening_intent(self):
        for cue in ("Keep their poses. ", "Start with a portrait. ", "Do not begin overhead. ",
                    "先展示两人。", "首帧照用。", "Both faces appear first. "):
            self.assertFalse(eligible(*self.sample(cue=cue),enabled=True))
        for angle in ("An eye-level shot", "A medium shot", "Not a top-down view"):
            self.assertFalse(eligible(*self.sample(angle),enabled=True))

    def test_protected_inputs(self):
        for k in ("first_frame_enabled","last_frame_enabled","carry_image","continuation","guide_enabled",
                  "visual_only","boundary_image_inherit","reference_video","transition","locked_first_frame"):
            a = self.sample()
            a[1][k] = True
            self.assertFalse(eligible(*a,enabled=True))
        for k in ("crop_1", "route_slot_1", "route_audio_slot_2"):
            a = self.sample()
            a[2][k] = True
            self.assertFalse(eligible(*a,enabled=True))
        a = self.sample()
        a[1]["speaker_units"][0]["voice"] = 1
        self.assertFalse(eligible(*a,enabled=True))

    def test_port(self):
        ports = PPCShotReferenceSceneRoute.INPUT_TYPES()["optional"]
        self.assertEqual(list(ports)[-2:], ["separate_overhead_cast", "isolate_hands_voiceover"])
        self.assertIs(ports["separate_overhead_cast"][1]["default"],False)
