"""Only synthetic scripts. Never depend on media, weights or a service."""
import json
import unittest
from yunlu_nodes.unoccupied_scene import PPCUnoccupiedScenePlan


class UnoccupiedSceneTests(unittest.TestCase):
    def make(self, who=7, where=3, reverse=False, body="", summary="A realistic view.",
             room="room", seconds="3", speaker="host", extra=""):
        slots = [who, where]
        if reverse:
            slots.reverse()
        order = slots + [0] * 7
        actor = (f"<Subject 1> is the {speaker}, with identity from <Picture {who}>. "
                 "She speaks with a native English female voice, directly on camera.")
        place = f"<Picture {where}> is the {room} setting."
        head = f"subject_definitions:\n{actor}\n{place}\nsummary:\n{summary}\n"
        tail = (f"This shot has no dialogue, hold for {seconds} seconds.\n"
                f"The {speaker} is not in frame. A wide view of the {room} in <Picture {where}>."
                f"{body}\n")
        background = "Quiet nonverbal location ambience only.\nnon_diegetic_music:\nNone."
        source = (head + f"[Shot 1]\n<Subject 1> at <Picture {where}> says <d>Welcome.</d>\n"
                  + "[Shot 2]\n" + tail + "overall_soundscape:\n" + background)
        prompt = head + "[Shot 1]\n" + tail + "overall_soundscape:\n" + background
        import re
        prompt = re.sub(r"<Picture (\d)>", lambda m: f"<Picture {slots.index(int(m[1]))+1}>", prompt)
        bindings = []
        for i, s in enumerate(slots, 1):
            role = "speaker_identity" if s == who else "declared_reference"
            bindings.append(dict(local_picture=i, original_slot=s, role=role, roles=[role],
                                 subject_roles=["person"] if s == who else [],
                                 subject_ids=["1"] if s == who else []))
        live = dict(visual_only=True, native_audio=True, text="", shot=1, segment_index=1,
                    source_blocks=[], speaker_units=[], identity_subjects=["1"], declared_subjects=["1"],
                    subject_roles={"1": "person"}, source_metadata=dict(header=head, tail="\n"+background),
                    prompt=prompt, original_slots=slots, slot_indices=order, bindings=bindings)
        plan = dict(prompt=prompt + extra, authored_insert_enabled=False, authored_insert_needs_labels=False,
                    authored_insert_slot=0, scene_condition_slot=0, crop_used=False,
                    reference_audio_route_v1=dict(applied=False), route_audio_slot_1=2,
                    route_audio_slot_2=0, route_audio_slot_3=0)
        for i, value in enumerate(order, 1):
            live[f"slot_{i}"] = plan[f"route_slot_{i}"] = value
            plan[f"crop_{i}"] = plan[f"compose_scene_{i}"] = False
        return dict(source=source, plan=json.dumps(plan), live=json.dumps(live), enabled=True)

    def reject(self, args):
        out, used = PPCUnoccupiedScenePlan().run(**args)
        self.assertIs(out, args["plan"])
        self.assertIs(used, False)

    def test_remapping_and_duration(self):
        for i in range(1, 10):
            for j in range(1, 10):
                if i == j:
                    continue
                for reverse in (True, False):
                    inp = self.make(i, j, reverse)
                    text, used = PPCUnoccupiedScenePlan().run(**inp)
                    self.assertTrue(used, (i, j, reverse))
                    p = json.loads(text)
                    self.assertEqual([p[f"route_slot_{n}"] for n in range(1, 10)], [j]+[0]*8)
                    self.assertEqual([p[f"route_audio_slot_{n}"] for n in range(1, 4)], [0]*3)
                    self.assertNotIn("<Subject", p["prompt"])
                    self.assertNotIn("speaks", p["prompt"])
                    self.assertIn("A wide view of the room in <Picture 1>.", p["prompt"])
                    self.assertIn("hold for 3 seconds.", p["prompt"])
                    self.assertIn("Quiet nonverbal location ambience only.", p["prompt"])

    def test_different_scenes_and_lengths(self):
        for room in ("room", "street", "park", "building"):
            for seconds in ("1", "2", "4", "6", "8"):
                a = self.make(room=room, seconds=seconds, speaker="presenter")
                output, used = PPCUnoccupiedScenePlan().run(**a)
                self.assertTrue(used, (room, seconds))
                self.assertIn(f"hold for {seconds} seconds.", json.loads(output)["prompt"])

    def test_keep_foreground_and_people(self):
        for body in (" The host returns.", " No dialogue until she enters.", " A human hand is visible.",
                     " A bell rings.", " The man is standing.", " Her face is visible.", " He speaks.",
                     " <d>Hello.</d>", " Use <Audio 1>.", " Switch to a different room.", " Piano only.",
                     " A quiet voice over.", " A shadow of a person.", " A child sits on a chair."):
            self.reject(self.make(body=body))
        for line in ("The host is present.", "Only the last shot shows the presenter.",
                     "A second person stands by the door.", "A man is visible throughout.",
                     "A child stands near the host.", "She sings in the background.", "Music continues."):
            self.reject(self.make(summary=line))

    def test_ambiguous_or_disabled(self):
        sample = self.make()
        for flag in (False, None, 1, "true", []):
            self.reject(dict(sample, enabled=flag))
        for key in ("plan", "live", "source"):
            for bad in ("", "{", "[]", "null", None):
                self.reject(dict(sample, **{key: bad}))
        for extra in (" A person enters.", " Keep the music.", "\nShe speaks."):
            self.reject(self.make(extra=extra))

    def test_conflicting_routes_and_shots(self):
        for key, fields in (
            ("live", dict(shot=0, continuation=True, text="Hi", speaker_units=[{"voice": 1}],
                          source_blocks=[0], guide_enabled=True, visual_only=False, first_frame_enabled=True,
                          last_frame_enabled=True, carry_image=True, slot_1=True, raw_passthrough=True,
                          boundary_image_inherit=True, authored_shot_indices=[1, 2], crop_source=3)),
            ("plan", dict(route_slot_1=1, route_slot_3=1, crop_2=True, compose_scene_1=True,
                          route_audio_slot_1=True, route_audio_slot_2=1, scene_condition_slot=1,
                          authored_insert_enabled=True, reference_audio_route_v1={"applied": True})),
        ):
            for field, value in fields.items():
                a = self.make()
                a[key] = json.dumps(dict(json.loads(a[key]), **{field: value}))
                self.reject(a)

    def test_mismatched_role_or_conflicting_header(self):
        for label in ("woman", "boss", "presenter", "actor"):
            args = self.make()
            for k in ("source", "live", "plan"):
                args[k] = args[k].replace("host is not in frame", label + " is not in frame")
            self.reject(args)
        for cue in ("A child stands on the left.", "The host sits on the chair.",
                    "The host is present throughout.", "A man is in the foreground.",
                    "A man stands near the door.", "The host is also in the final shot."):
            for field in ("summary:", "retention_analysis:"):
                self.reject(self.make(summary=field + " " + cue if field != "summary:" else cue))

    def test_other_people_and_cross_shot_instructions(self):
        for cue in ("An employee is present in the final shot.", "A salesperson is present in the last shot.",
                    "A builder is present in the final shot.", "An employee walks in the room.",
                    "A salesperson is in the foreground.", "A customer stands behind the door.",
                    "A new person is on screen.", "A child is in the last shot."):
            self.reject(self.make(summary=cue))
            self.reject(self.make(summary="A realistic view.\nretention_analysis:\n" + cue))
        for cue in ("In the last shot the host returns.", "The presenter returns in the final shot.",
                    "Keep the host visible in the final shot.", "At the end, show another person.",
                    "Continue into the next scene.", "Keep her in frame throughout.",
                    "The second shot shows another actor.", "In shot 2 the customer arrives."):
            a = self.make()
            a["source"] = a["source"].replace("[Shot 2]", cue + "\n[Shot 2]")
            self.reject(a)

    def test_local_framing_is_not_a_forecast(self):
        for cue in ("A wide shot.", "At the end of the sentence she smiles."):
            a = self.make()
            a["source"] = a["source"].replace("[Shot 2]", cue + "\n[Shot 2]")
            self.assertTrue(PPCUnoccupiedScenePlan().run(**a)[1])

    def test_setting_projection_conflicts(self):
        for cue in ("An employee is present.", "A salesperson is in the foreground.",
                    "A builder is standing in the room.", "An employee walks in the room."):
            for sep in (". ", ", "):
                a = self.make()
                for key in ("source", "live", "plan"):
                    a[key] = a[key].replace("room setting.", "room setting" + sep + cue)
                self.reject(a)

    def test_full_duration_directions_anywhere_in_prior_shot(self):
        for cue in ("Keep the host visible for the entire video.",
                    "The host stays on screen for the whole video.",
                    "An employee stays in frame from now on.",
                    "Keep the host in frame for the entire clip.",
                    "An employee remains visible for the entire video.", "A person returns."):
            for key in ("[Shot 2]", "<Subject 1> at"):
                a = self.make()
                a["source"] = a["source"].replace(key, cue + "\n" + key)
                self.reject(a)

    def test_no_unknown_staging_outside_visual_body(self):
        for cue in ("The host is visible in all frames.", "The host stays visible when the dialogue stops.",
                    "An employee is visible in all frames.", "A child is visible in all frames.",
                    "A girl is in the room.", "A boy is in the room.",
                    "A child is in the room.", "An employee is in the room."):
            a = self.make()
            a["source"] = a["source"].replace("<Subject 1> at", cue + "\n<Subject 1> at")
            self.reject(a)
            b = self.make()
            for k in ("source", "live", "plan"):
                b[k] = b[k].replace("directly on camera.", "directly on camera. " + cue)
            self.reject(b)

    def test_validate_whole_prefix_and_all_sentences(self):
        for cue in ("The host stays on camera for the full three-second hold.",
                    "Show the host in the three-second hold too.",
                    "The host is on camera from beginning to completion, including the three-second hold.",
                    "The host stays in view when she stops speaking.",
                    "The presenter remains on camera once she stops speaking.",
                    "The host stays on camera from beginning to completion.",
                    "The host remains in view even as she stops speaking.",
                    "A child stays on camera when the presenter stops speaking.",
                    "The host stays on camera without interruption.",
                    "The host remains on camera non-stop.", "A visitor stands at the end.",
                    "At the end of the sentence he smiles and stays on camera.",
                    "The host leans closer for the closing view.",
                    "The host says nothing but never leaves.", "伫立到片尾。"):
            for intro in ("", "A wide shot. ", "A close shot. She smiles. ", "The camera is fixed, "):
                for suffix in ("", " A wide shot."):
                    a = self.make()
                    a["source"] = a["source"].replace("<Subject 1> at", intro + cue + suffix + "\n<Subject 1> at")
                    self.reject(a)

    def test_known_shot_local_phrases_preserve_projection(self):
        for cue in ("A wide shot.", "The camera is fixed.", "She smiles. A medium shot.",
                    "A close shot. At the end of the sentence she nods.",
                    "The presenter is framed in a medium shot.",
                    "The camera is fixed. A wide shot. She smiles."):
            a = self.make()
            a["source"] = a["source"].replace("<Subject 1> at", cue + "\n<Subject 1> at")
            self.assertTrue(PPCUnoccupiedScenePlan().run(**a)[1], cue)

    def test_scope_before_and_after_first_shots(self):
        def make(n, phrase):
            a = self.make(summary=phrase.replace("#", "1 shot" if n == 1 else "two shots"))
            if n == 2:
                a["source"] = a["source"].replace(
                    "[Shot 2]", "[Shot 2]\n<Subject 1> at <Picture 3> says <d>Hello.</d>\n[Shot 3]")
                a["live"] = json.dumps(dict(json.loads(a["live"]), shot=2, segment_index=2))
            return a
        for n in (1, 2):
            for word in ("employee", "salesperson", "builder", "team", "family", "customer",
                         "artist", "surprise", "guest", "portrait", "audience", "unknown"):
                self.reject(make(n, "The host is in the first # and a final " + word + " reveal."))
                self.reject(make(n, "The " + word + " joins the host in the first #."))
                self.reject(make(n, "An " + word + " stays. The host is in the first #."))
            for text in ("The host is in the first # and a final reveal.",
                         "The host is in the first # and a final product reveal of the employee.",
                         "The host plus another person is in the first #.",
                         "Everyone is present including the host in the first #.",
                         "The host is in the first #. 最后展示员工。"):
                self.reject(make(n, text))
            for obj in ("building", "product", "room", "storefront", "landscape"):
                args = make(n, "The host is in the first # and a final " + obj + " reveal.")
                self.assertTrue(PPCUnoccupiedScenePlan().run(**args)[1], (n, obj))

    def test_keep_identity_objects_and_on_screen_instructions(self):
        def make(line):
            return self.make(summary="A realistic view.\nretention_analysis:\n" + line)
        for text in ("Keep <Picture 7> as a physical identity photo on the wall.",
                     "Show the host in the room with identity from <Picture 7>.",
                     "The host is in the room with identity from <Picture 7>.",
                     "Keep the identity photo from <Picture 7> on the table.",
                     "The poster on the wall shows the identity photo from <Picture 7>.",
                     "Keep <Picture 7> on the wall as an identity poster.",
                     "The host's identity and photo remain consistent and are referenced by <Picture 7>.",
                     "The boss's identity remains consistent and is referenced by <Picture 7>.",
                     "The host's identity remains consistent and is referenced by <Picture 3>.",
                     "The host's identity remains consistent and is referenced by <Picture 7>. Keep the photo.",
                     "Two workers remain two distinct people with different faces and builds, in team photo clothing.",
                     "墙上的照片必须保留。"):
            self.reject(make(text))
        for text in ("The host's identity remains consistent and is referenced by <Picture 7>.",
                     "The host's identity, short hair, and thick brows remain consistent and are referenced by <Picture 7>."):
            self.assertTrue(PPCUnoccupiedScenePlan().run(**make(text))[1])

    def test_physical_identity_is_not_discardable_in_any_slot(self):
        for i in range(1, 10):
            for j in range(1, 10):
                if i == j:
                    continue
                for reverse in (False, True):
                    for text in ("Keep <Picture {}> as a physical identity photo on the wall.",
                                 "Keep the identity photo from <Picture {}> on the table.",
                                 "Keep <Picture {}> on the wall as an identity poster.",
                                 "Show the host in the room with identity from <Picture {}>."):
                        self.reject(self.make(i, j, reverse, summary=(
                            "A realistic view.\nretention_analysis:\n" + text.format(i))))

    def floor(self, args, x, context=None, rate=32000, **override):
        from yunlu_nodes.missing_ambience_bed import PPCMissingAmbienceBed
        data = {"sample_rate": rate, "waveform": x}
        ctx = {"sample_rate": rate, "waveform": context if context is not None else x}
        settings = dict(audio=data, context=ctx, source=args["source"], segment=args["live"],
                        enabled=args["enabled"], isolated_floor_plan=args["plan"])
        return PPCMissingAmbienceBed().fill(**dict(settings, **override))

    def test_floor_requires_positive_proof_and_exact_blank_target(self):
        import torch
        x = torch.zeros(1, 2, 32000)
        a = self.make(seconds="1")
        for bad in ("", None, True, 1, "[]", {}, a["live"], a["plan"] + "x"):
            self.assertFalse(self.floor(a, x, isolated_floor_plan=bad)[1])
        for flag in (False, 0, 1, None, "true"):
            self.assertFalse(self.floor(a, x, enabled=flag)[1])
        for v in (1e-7, 0.1, float("inf"), float("nan")):
            self.assertFalse(self.floor(a, x.clone().fill_(v), x)[1])
        for y in (x[..., :-2000], x[..., :0], x[:, :1], x.double(), x + float("nan"), x + 6):
            self.assertFalse(self.floor(a, x, y)[1])
        self.assertFalse(self.floor(a, x, rate=8000)[1])

    def test_floor_respects_every_protected_case(self):
        import torch
        x = torch.zeros(1, 2, 32000)
        for text in (" A bird chirps.", " The host returns.", " No ambient sound.",
                     " Please mute this shot.", " Keep the original audio.",
                     " Music only.", " A bell rings.", " A visitor is in frame.",
                     " A voiceover starts.", " A person sings.", " She smiles.", " No sound."):
            self.assertFalse(self.floor(self.make(seconds="1", body=text), x)[1])
        for text in ("The host is present.", "Keep the person in the last shot.",
                     "A realistic view.\nretention_analysis:\nKeep the identity photo from <Picture 7> on the table."):
            self.assertFalse(self.floor(self.make(seconds="1", summary=text), x)[1])

    def test_floor_spectrum_layout_repeatability_and_edges(self):
        import torch
        for rate, ch, seconds in ((32000, 2, .5), (24000, 1, 1), (44100, 2, 3), (48000, 1, 8)):
            x = torch.zeros(1, ch, int(rate * seconds))
            a = self.make(seconds=str(seconds))
            out, used = self.floor(a, x, rate=rate)
            self.assertTrue(used, seconds)
            y = out["waveform"]
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, x.dtype)
            self.assertEqual(out["sample_rate"], rate)
            self.assertEqual(y[..., [0, -1]].abs().max(), 0)
            self.assertLess(y.abs().max(), .006)
            self.assertTrue(.0007 < y.square().mean().sqrt() < .001)
            self.assertTrue(torch.equal(y, self.floor(a, x, x + .3, rate=rate)[0]["waveform"]))
            self.assertEqual(x.abs().max(), 0)
            self.assertFalse(self.floor(a, x, rate=rate, isolated_floor_plan="")[1])

    def test_floor_does_not_change_normal_quiet_donor(self):
        import torch
        x = torch.zeros(1, 2, 64000)
        a = self.make(seconds="2")
        other = .002 * torch.randn(x.shape, generator=torch.Generator().manual_seed(55))
        old, used = self.floor(a, x, other, isolated_floor_plan="")
        new, used2 = self.floor(a, x, other)
        self.assertTrue(used and used2)
        self.assertTrue(torch.equal(old["waveform"], new["waveform"]))
