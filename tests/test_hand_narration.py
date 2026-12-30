"""In-memory test with invented props, speaker and dialogue only."""
import json
import unittest

from yunlu_nodes import hand_narration as hand
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


def fixture(crop=False, suffix="", add="", shot_extra=""):
    role = ("<Subject 1> (S1), the only person in the film, a man whose identity and appearance are locked to "
            "<Picture 2>, the three-view composite of the same person, with voice identity referenced by <Audio 1>.")
    desc = ("the man's identity reference, a three-view composite of one and the same person, "
            "registered for identity, hair and facial contour only.")
    tile = "<Picture 1>: a marble tile and a visible hand."
    keep = "The man's identity, dark hair and brown shirt stay exactly as in <Picture 2> for the whole film."
    header = (
        f"subject_definitions:\n{role}\n"
        "In Shots 1 and 3 only his hands enter the frame; hand skin tone and nail shape follow the visible hands of the corresponding pictures.\n"
        f"{tile}\n<Picture 2>: {desc}\n<Picture 3>: a card.\n"
        "summary:\nOne man only, his identity locked to <Picture 2>, appears on camera in one medium shot; "
        f"the other two shots are hands-only close-ups of a tile and a card. Three shots are joined by hard cuts.{add}\n"
        f"retention_analysis:\n{keep} The speaking voice is bound as S1.\n")
    action = ("[Shot 1]\nMacro close-up of a tile. Only his right hand enters the frame and no face is shown.\n"
              "<Picture 1> supplies the marble tile and visible hand.\n"
              f"His right hand turns the tile gently{suffix}.\n{shot_extra}"
              "<Subject 1> (S1) says in an off-screen voiceover, pace: steady: ")
    line = "<d>[English]Turn it slowly.</d>"
    lips = "while his lips remain completely closed."
    tail = "\nRoom tone.\nnon_diegetic_music:\nN/A."
    source = (header + "detailed_description:\n" + hand.INTRO + "\n" + action + line + "\n" + lips +
              "\n[Shot 2]\nA man looks up.\n[Shot 3]\nA close-up. Only his left hand enters the frame and no face is shown.\n"
              "overall_soundscape:" + tail)
    mapped = action.replace("<Picture 1>", "<Picture 2>")
    title = ("subject_definitions:\n" + role.replace("Picture 2", "Picture 1") + "\n" +
             tile.replace("Picture 1", "Picture 2") + "\nIdentity source for <Subject 1>: " + desc +
             " Use only the identity attributes explicitly assigned to <Picture 1>, not the source photograph as a displayed frame.")
    prompt = (title + "\nsummary:\nOne continuous shot, already established from the first frame. " +
              mapped.split("\n", 1)[1].strip() + "\nretention_analysis:\n" + keep.replace("Picture 2", "Picture 1") + " The speaking voice is bound as S1." +
              "\n" + hand.PROTECT + "\ndetailed_description:\n" + hand.INTRO + "\n" + mapped + line + "\n" +
              lips + "\n" + hand.TIMING + "\noverall_soundscape:\n" + hand.GENERATED + "\n\n" + tail)
    compiled = prompt.replace("detailed_description:\n", "detailed_description:\n" + hand.STYLE + "\n")
    compiled = compiled.replace("overall_soundscape:\n", "overall_soundscape:\nAll dialogue blocks specify audible speech only, without on-screen transcription.\n\n")
    if crop:
        compiled = compiled.replace(hand.PROTECT, hand.PROTECT +
            "\nAdditional <Picture 4> is a literal face-detail crop of the same <Subject 1>. "
            "Compare it with the original identity images only to preserve facial features. "
            "It is not a shot, keyframe, scene, costume or camera target. Never display the reference still or face card in the video.")
    slots = [2, 1, 3] + [0] * 6
    meta = dict(prompt=prompt, original_slots=slots[:3], slot_indices=slots, shot=0,
                c1_authored_cut_v1=True, native_audio=True, keep_start=0, crop_source=2,
                crop_is_suggestion_only=True, visual_only=False, continuation=False, guide_enabled=False,
                carry_image=False, boundary_image_inherit=False, first_frame_enabled=False,
                declared_subjects=["1"], subject_roles={"1": "person"}, identity_subjects=["1"],
                source_blocks=[0], text="Turn it slowly.", bindings=[],
                speaker_units=[dict(subject="1", voice=1, source_block=0)],
                action_provenance=[dict(source_block=0, original_action=action, raw_dialogue=line, reference_mapped_action=mapped)],
                source_metadata=dict(header=header+"Declared uploaded references, with their original user roles: <Picture 1>, <Picture 2>, <Picture 3>.\n", tail=tail))
    up = dict(prompt=compiled, crop_used=crop, route_audio_slot_1=1, route_audio_slot_2=0, route_audio_slot_3=0)
    for j, slot in enumerate(slots, 1):
        meta[f"slot_{j}"] = up[f"route_slot_{j}"] = slot
        up[f"crop_{j}"] = crop and j == 4
        if slot:
            role = "speaker_identity" if j == 1 else "declared_reference"
            meta["bindings"].append(dict(role=role, roles=[role], original_slot=slot, local_picture=j,
                                         subject_ids=["1"] if j == 1 else [], subject_roles=["person"] if j == 1 else []))
    out = {**up, **{f"compose_scene_{j}": False for j in range(1,10)}}
    return dict(source=source, meta=json.dumps(meta), result=json.dumps(out), plan=json.dumps(up),
                inventory="False,False,False,True,True,True,True,True,True")


class HandsOnly(unittest.TestCase):
    def test_complete_soundscape(self):
        for crop in (True, False):
            for ambience in ("Room tone.", "Quiet kitchen ambience.",
                             "Soft room tone.", "Natural outdoor ambience. No music, no extra speech."):
                d = {k:v.replace("Room tone.", ambience) for k,v in fixture(crop).items()}
                z = json.loads(hand.only_hands(**d, enabled=True))
                self.assertEqual(z["route_slot_1"], 1)
                self.assertIn(ambience, z["prompt"])

    def test_synchronized_conflicts_keep_the_original_route(self):
        for crop in (True, False):
            for field in ("Room tone.", "N/A.", "The speaking voice is bound as S1.",
                          "A man looks up.", "a marble tile and a visible hand."):
                for cue in ("No narration.", "Replace S1 with S2.",
                            "The performer is visible in shot one.", "S1 sings.",
                            "S1 is silent.", "Cut back to S1."):
                    d = {k:v.replace(field, field+" "+cue) for k,v in fixture(crop).items()}
                    self.assertEqual(hand.only_hands(**d, enabled=True), d["result"], (crop, field, cue))

    def test_missing_unknown_or_mismatched_cues(self):
        for crop in (True, False):
            for field, value in (("Room tone.", ""), ("N/A.", "Singer."),
                                 ("Room tone.", "Unspecified ambience."),
                                 ("Room tone.", "Room tone. Room tone."),
                                 ("S1.", "S2."), ("a man whose", "a woman whose"),
                                 ("Only his", "Only her"), ("while his", "while her"),
                                 ("non_diegetic_music:", "music:")):
                d = {k:v.replace(field, value) for k,v in fixture(crop).items()}
                self.assertEqual(hand.only_hands(**d, enabled=True), d["result"], (crop, field, value))
            for key in ("source","meta","result","plan"):
                d = fixture(crop)
                d[key] = d[key].replace("Room tone.", "Soft room tone.")
                self.assertEqual(hand.only_hands(**d, enabled=True), d["result"])

    def test_port_default_and_types(self):
        new = PPCShotReferenceSceneRoute.INPUT_TYPES()["optional"]
        self.assertEqual(list(new)[-1], "isolate_hands_voiceover")
        self.assertEqual(new["isolate_hands_voiceover"], ("BOOLEAN", {"default":False}))
        d=fixture()
        for v in (False, None, 1, 0, "True", [], {}):
            self.assertEqual(hand.only_hands(**d, enabled=v), d["result"])

    def test_explicit_hands_with_or_without_auto_crop(self):
        for crop in (True, False):
            d = fixture(crop)
            z = json.loads(hand.only_hands(**d, enabled=True))
            self.assertEqual([z[f"route_slot_{j}"] for j in range(1,10)], [1,3]+[0]*7)
            self.assertFalse(z["crop_used"] or z["crop_4"])
            self.assertEqual(z["route_audio_slot_1"], 1)
            self.assertIn(hand.OFF, z["prompt"])
            self.assertIn("<d>[English]Turn it slowly.</d>", z["prompt"])
            self.assertNotIn("literal face-detail", z["prompt"])

    def test_protected(self):
        for crop in (True, False):
            for cue in (dict(suffix=" as the camera tilts up to the sculptor"),
                        dict(shot_extra="Show his photo on the table.\n"),
                        dict(shot_extra="Do not use the uploaded voice.\n"),
                        dict(shot_extra="The host walks into frame.\n"),
                        dict(add=" His image is printed on the tile.")):
                d=fixture(crop, **cue)
                self.assertEqual(hand.only_hands(**d, enabled=True), d["result"])

    def test_wrong_sources(self):
        for crop in (True, False):
            for field,key,value in (("meta","crop_source",1),("meta","carry_image",True),
                                    ("plan","route_slot_9",2),("result","route_slot_3",4),
                                    ("result","crop_5",True),("result","route_audio_slot_1",True)):
                d=fixture(crop)
                d[field]=json.dumps({**json.loads(d[field]),key:value})
                self.assertEqual(hand.only_hands(**d, enabled=True), d["result"])
