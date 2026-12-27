import unittest
import json
import torch
from yunlu_nodes.quiet_music_onset import PPCQuietMusicOnset


class QuietMusicOnsetTests(unittest.TestCase):
    def setUp(self):
        self.node = PPCQuietMusicOnset()
        meta = dict(
            tail="non_diegetic_music:\nSoft instrumental music mixed beneath the environment."
        )
        pre = dict(
            segment_index=0,
            output_start=0,
            keep_count=48,
            source_metadata=meta,
            visual_only=False,
            text="Test.",
            speaker_units=[{}],
        )
        seg = dict(
            segment_index=1,
            output_start=48,
            keep_count=48,
            source_metadata=meta,
            visual_only=True,
            native_audio=True,
            text="",
            speaker_units=[],
            source_blocks=[],
            prompt="Hard cut. Stationary. No dialogue. Quiet room tone only.",
        )
        wave = torch.full((1, 2, 64000), 0.15)
        prior = wave.clone()
        prior[:, :, -12000:] = 0.008
        self.inputs = dict(
            current=dict(sample_rate=32000, waveform=wave),
            previous=dict(sample_rate=32000, waveform=prior),
            plan=json.dumps(dict(segments=[pre, seg])),
            clock=json.dumps(
                dict(
                    clock="cumulative_video_24fps_32000hz",
                    segment_index=1,
                    output_start=48,
                )
            ),
            live=json.dumps(seg),
            compiled="[reference generation] Single uninterrupted indoor still life.\noverall_soundscape:\nNo dialogue. Quiet room tone.",
            state=json.dumps(dict(paths=["a"])),
            visual=True,
            mixed=False,
            special=False,
            narration=False,
            enabled=True,
        )

    def bypass(self, **updates):
        x = dict(self.inputs, **updates)
        y, changed = self.node.run(**x)
        self.assertIs(y, x["current"])
        self.assertFalse(changed)

    def test_opt_in(self):
        self.assertFalse(self.node.INPUT_TYPES()["required"]["enabled"][1]["default"])
        for value in (False, 1, None, "true"):
            self.bypass(enabled=value)

    def test_level(self):
        x = self.inputs["current"]["waveform"]
        before = x.clone()
        y, ok = self.node.run(**self.inputs)
        self.assertTrue(ok)
        w = y["waveform"]
        self.assertTrue(torch.equal(x, before))
        self.assertTrue(torch.equal(w[:, :, 32000:], x[:, :, 32000:]))
        self.assertTrue(torch.all((w >= x * 0.25) & (w <= x)))
        self.assertLess(w[0, 0, 2000], 0.07)

    def test_narration(self):
        for key in ("mixed", "special", "narration"):
            self.bypass(**{key: True})
        self.bypass(visual=False)

    def test_malformed(self):
        for key in ("clock", "plan", "live", "state", "compiled"):
            self.bypass(**{key: "bad"})

    def test_sound_cues(self):
        for text in (
            "Applause",
            "Sound bridge",
            "Music starts",
            "clink",
            "narrator",
            "画外音",
            "转场音",
        ):
            self.bypass(compiled=self.inputs["compiled"] + " " + text)

    def test_no_jump(self):
        self.bypass(previous=self.inputs["current"])

    def test_shape(self):
        self.bypass(current=dict(sample_rate=32000, waveform=torch.zeros(1, 1, 64000)))

    def test_impulse(self):
        w = torch.zeros(1, 2, 64000)
        w[0, :, 512] = 0.9
        self.bypass(current=dict(sample_rate=32000, waveform=w))

    def test_wrong_clock(self):
        self.bypass(
            clock=json.dumps(
                dict(
                    clock="cumulative_video_24fps_32000hz",
                    segment_index=1,
                    output_start=49,
                )
            )
        )

    def test_score_priority(self):
        for cue in (
            "Music cuts out.",
            "Music fades out.",
            "Music stops.",
            "Music fades away.",
            "Do not play soft instrumental music mixed beneath the environment.",
            "No instrumental soundtrack.",
            "Fade out.",
            "音乐切断。",
            "配乐渐隐。",
        ):
            for source in ("tail", "prompt", "compiled", "header"):
                plan = json.loads(self.inputs["plan"])
                pre, seg = plan["segments"]
                compiled = self.inputs["compiled"]
                if source == "compiled":
                    compiled += "\n" + cue
                elif source == "prompt":
                    seg["prompt"] += "\n" + cue
                else:
                    for row in (pre, seg):
                        meta = row["source_metadata"]
                        meta[source] = meta.get(source, "") + "\n" + cue
                self.bypass(
                    compiled=compiled, live=json.dumps(seg), plan=json.dumps(plan)
                )

    def test_negative_score_in_place(self):
        for action in (
            "Do not play ",
            "Never play ",
            "Without ",
            "Avoid ",
            "Stop ",
            "No ",
        ):
            plan = json.loads(self.inputs["plan"])
            for row in plan["segments"]:
                meta = row["source_metadata"]
                meta["tail"] = meta["tail"].replace("Soft", action + "soft")
            self.bypass(plan=json.dumps(plan), live=json.dumps(plan["segments"][1]))


class CompiledBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.node = PPCQuietMusicOnset()
        self.bed = "Soft instrumental music mixed beneath natural sounds."
        self.meta = dict(header="Studio view.", tail=(
            "Soft room tone.\nnon_diegetic_music:\n" + self.bed
        ))
        prev = dict(
            segment_index=0, shot=0, output_start=0, keep_count=48,
            source_blocks=[0], visual_only=False, text="A line.",
            speaker_units=[{"subject": "1", "source_block": 0}],
            source_metadata=self.meta,
        )
        action = ("[Shot 1] From 00:00.000 to 00:02.000,\nMedium shot. "
                  "<Subject 1> (S1) speaks in English, pace: natural: ")
        prev["speaker_units"][0]["voice"] = None
        prev["action_provenance"] = [dict(
            original_action=action, reference_mapped_action=action,
            source_block=0, raw_dialogue="<d>A line.</d>", numeric_speech_times_advisory=False,
        )]
        prev["prompt"] = ("detailed_description:\n" + action +
                          "<d>A line.</d>\noverall_soundscape:\n" + self.meta["tail"])
        current = dict(
            segment_index=1, shot=1, output_start=48, keep_count=48,
            source_blocks=[], speaker_units=[], visual_only=True, native_audio=True,
            text="", continuation=False, guide_enabled=False, action_provenance=[],
            source_metadata=self.meta,
            prompt=(
                "detailed_description:\nHard cut. Stationary. No dialogue. "
                "Quiet room tone only.\noverall_soundscape:\nSoft room tone.\n"
                "non_diegetic_music:\n" + self.bed
            ),
        )
        self.plan = dict(schema="rh-native-plan-v1", count=2, segments=[prev, current])
        self.clock = dict(
            clock="cumulative_video_24fps_32000hz", output_start=48, segment_index=1,
            retained_count=48, target_samples=64000, pad_samples=0, native_samples=64000,
        )
        self.state = dict(paths=["a"], records=[
            dict(output_start=0, segment_index=0, retained_count=48)
        ])
        self.rendered = (
            "[reference generation] Single uninterrupted indoor still life.\n"
            "overall_soundscape:\nNo dialogue. Quiet room tone only.\nSoft room tone.\n"
            "non_diegetic_music:\n" + self.bed
        )
        wave = torch.full((1, 2, 64000), 0.15)
        prior = wave.clone()
        prior[:, :, -12000:] = 0.008
        self.now = dict(sample_rate=32000, waveform=wave)
        self.prev = dict(sample_rate=32000, waveform=prior)

    def arguments(self):
        from ppc_workflow_nodes.fixed_text_nodes import PPCFixed409612
        plan = json.dumps(self.plan)
        live, _, blocked = PPCFixed409612().run(input_text="1", input_json=plan)
        self.assertIs(blocked, False)
        return dict(
            enabled=True, verify_compiled_boundary=True, current=self.now,
            previous=self.prev, clock=json.dumps(self.clock), state=json.dumps(self.state),
            compiled=self.rendered, live=live, plan=plan, visual=True, mixed=False,
            special=False, narration=False,
        )

    def unchanged(self, args):
        out, used = self.node.run(**args)
        self.assertFalse(used)
        self.assertIs(out, self.now)

    def test_default_off_and_exact_projection(self):
        inputs = self.arguments()
        self.assertFalse(self.node.INPUT_TYPES()["optional"]
                         ["verify_compiled_boundary"][1]["default"])
        for v in (False, None, 1, "true"):
            self.unchanged(dict(inputs, verify_compiled_boundary=v))
        inputs.pop("verify_compiled_boundary")
        self.unchanged(inputs)
        before = self.now["waveform"].clone()
        out, used = self.node.run(**self.arguments())
        self.assertTrue(used)
        y = out["waveform"]
        self.assertTrue(torch.equal(before, self.now["waveform"]))
        self.assertTrue(torch.equal(before[..., 32000:], y[..., 32000:]))
        self.assertLess(y[0, 0, 3000], before[0, 0, 3000])

    def test_live_and_original_must_both_agree(self):
        args = self.arguments()
        for key, value in (
            ("carry_image", True), ("carry_image", 0), ("first_frame_enabled", 0),
            ("c1_authored_cut_v1", 1), ("boundary_image_policy_v1", {}),
            ("guide_enabled", 0), ("segment_index", True), ("shot", 1.0),
            ("source_blocks", [1]), ("text", "other"), ("new", True),
        ):
            row = json.loads(args["live"])
            row[key] = value
            self.unchanged(dict(args, live=json.dumps(row)))
        self.unchanged(dict(args, live='{"text":"",' + args["live"][1:]))
        self.unchanged(dict(args, plan='{"count":2,' + args["plan"][1:]))
        self.unchanged(dict(args, live=json.dumps(self.plan["segments"][1])))
        self.plan["segments"][1]["keep_start"] = 1
        self.unchanged(dict(args, plan=json.dumps(self.plan)))

    def test_cues_and_scope(self):
        args = self.arguments()
        for cue in ("No music.", "Play a flute.", "Siren.", "Applause.", "Voiceover."):
            self.unchanged(dict(args, compiled=cue + "\n" + self.rendered))
        self.unchanged(dict(args, compiled=self.rendered.replace("Soft", "Quiet")))
        for instruction in ("An extra signal.", "No dialogue.", "Leave audio as is."):
            self.unchanged(dict(args, compiled=self.rendered.replace(
                "Soft room tone.", instruction + " Soft room tone."
            )))
        self.meta["tail"] = "A note first.\n" + self.meta["tail"]
        self.unchanged(self.arguments())

    def test_clock_and_state(self):
        args = self.arguments()
        for field, value in (
            ("pad_samples", 1), ("output_start", 48.0), ("retained_count", 47),
            ("native_samples", False), ("target_samples", 64001),
        ):
            clock = dict(self.clock, **{field: value})
            self.unchanged(dict(args, clock=json.dumps(clock)))
        for field, value in (
            ("retained_count", 49), ("segment_index", False), ("output_start", 2),
        ):
            row = dict(self.state["records"][0], **{field: value})
            self.unchanged(dict(args, state=json.dumps(dict(self.state, records=[row]))))

    def test_one_sample_cumulative_rounding(self):
        self.clock.update(native_samples=63999, pad_samples=1)
        self.unchanged(self.arguments())
        self.now["waveform"] = self.now["waveform"][..., :-1]
        self.assertTrue(self.node.run(**self.arguments())[1])
        self.clock.update(native_samples=63998, pad_samples=2)
        self.now["waveform"] = self.now["waveform"][..., :-1]
        self.unchanged(self.arguments())



    def test_unknown_notes_preserve_local_mix(self):
        for cue in (
            "Keep the volume unchanged.", "\u4fdd\u6301\u97f3\u91cf\u4e0d\u53d8\u3002",
            "Keep the first second at full volume.", "A door creaks.",
            "A dog growls.", "A cash register dings.", "A train passes.",
            "Play the intro unchanged.", "Trigger FX.", "Set to -10 dB.",
            "Preserve the original mix.", "Keep this untouched.",
            "A single note.", "Punctuate with a snare.", "Do not change levels.",
            "A glass shatters.", "A brook babbles.", "Neither raise nor lower gain.",
        ):
            for field in ("compiled", "prompt", "header"):
                for prefix in ("", "Studio view. ", "Studio view, "):
                    self.setUp()
                    entry = prefix + cue + "\n"
                    if field == "compiled":
                        self.rendered = entry + self.rendered
                    elif field == "header":
                        self.meta["header"] += "\n" + entry
                    else:
                        row = self.plan["segments"][1]
                        row["prompt"] = row["prompt"].replace("Hard cut.", "Hard cut. " + entry)
                    self.unchanged(self.arguments())

    def test_checked_still_life_with_visual_description(self):
        for item in ("red jar", "ceramic plate", "round glass bowl"):
            self.setUp()
            self.meta["header"] = "A daylight studio scene. Preserve the original shape."
            shot = self.plan["segments"][1]
            shot["prompt"] = shot["prompt"].replace(
                "Stationary.", "The " + item + " remains stationary."
            )
            self.assertTrue(self.node.run(**self.arguments())[1])


    def test_prior_may_not_introduce_directions(self):
        prev = self.plan["segments"][0]
        prev["prompt"] = (
            "detailed_description:\n[Shot 1] From 00:00.000 to 00:02.000,\n"
            "Medium shot. <Subject 1> (S1) speaks in English, pace: natural: "
            "<d>A line.</d>\noverall_soundscape:\n" + self.meta["tail"]
        )
        self.assertTrue(self.node.run(**self.arguments())[1])
        original = prev["prompt"]
        for key in ("Medium shot.", "overall_soundscape:", "detailed_description:"):
            prev["prompt"] = original.replace(key, key + " Keep levels fixed throughout.")
            self.unchanged(self.arguments())
        prev["prompt"] = None
        self.unchanged(self.arguments())


    def test_conflicts_in_each_visual_source(self):
        for old, new in (("Stationary.", "The cup is not stationary."),
                         ("Stationary.", "The cup is not motionless."),
                         ("Hard cut.", "Do not use a hard cut.")):
            self.setUp()
            row = self.plan["segments"][1]
            row["prompt"] = row["prompt"].replace(old, new)
            self.unchanged(self.arguments())
        for instruction in (
            "The woman remains visible.", "The camera keeps moving.",
            "The cup is not still.", "Do not keep the object motionless.",
            "The camera moves.", "The presenter comes back.", "The camera is moving.",
            "The host walks on camera.", "The hands are visible.", "Keep her face in view.",
            "Hold the product.", "The item moves.", "Pan left.", "Use a moving shot.",
            "Do not use a hard cut.", "The cup is not stationary.", "Crossfade instead.",
            "The man is visible.", "Do not use the static camera.", "Zoom out.",
            "The presenter's hand is in view.", "The object rises.", "The lens moves.",
        ):
            for field in ("header", "prompt", "compiled"):
                self.setUp()
                if field == "header":
                    self.meta["header"] += " " + instruction
                elif field == "prompt":
                    row = self.plan["segments"][1]
                    row["prompt"] = row["prompt"].replace(
                        "Stationary.", "Stationary. " + instruction
                    )
                else:
                    self.rendered = self.rendered.replace(
                        "life.", "life. " + instruction
                    )
                self.unchanged(self.arguments())


    def test_clocks_have_to_match_their_own_coordinate_system(self):
        for marker in ("[Shot 2] From 00:04.000 to 00:02.000,",
                       "[Shot 9] From 00:00.000 to 00:01.000,",
                       "[Shot 1] From 00:00.000 to 00:01.000,",
                       "[Shot 1] From 00:02.000 to 00:04.001,"):
            self.setUp()
            cur = self.plan["segments"][1]
            cur["prompt"] = cur["prompt"].replace("Hard cut.", marker + "\nHard cut.")
            self.unchanged(self.arguments())
        for marker in ("[Shot 1] From 00:00.000 to 00:03.000,",
                       "[Shot 2] From 00:02.000 to 00:04.000,"):
            self.setUp()
            self.plan["segments"][0]["prompt"] = (
                "detailed_description:\n" + marker + "\nMedium shot. "
                "<Subject 1> (S1) speaks in English, pace: natural: "
                "<d>A line.</d>\noverall_soundscape:\n" + self.meta["tail"]
            )
            self.unchanged(self.arguments())
        self.setUp()
        cur = self.plan["segments"][1]
        cur["prompt"] = cur["prompt"].replace(
            "Hard cut.", "[Shot 1] From 00:02.000 to 00:04.000,\nHard cut."
        )
        self.assertTrue(self.node.run(**self.arguments())[1])
        self.rendered = "[Shot 1] From 00:02.000 to 00:04.000,\n" + self.rendered
        self.unchanged(self.arguments())
        self.rendered = self.rendered.replace("00:02.000 to 00:04.000", "00:00.000 to 00:02.000")
        self.assertTrue(self.node.run(**self.arguments())[1])
        self.plan["duration_estimate"] = {}
        self.unchanged(self.arguments())


    def test_action_provenance_cannot_change_the_scope(self):
        prev = self.plan["segments"][0]
        action = ("[Shot 1] From 00:00.000 to 00:02.000,\nMedium shot. "
                  "<Subject 1> (S1) speaks in English, pace: natural: ")
        dialogue = "<d>A line.</d>"
        prev["prompt"] = (
            "detailed_description:\n" + action + dialogue +
            "\noverall_soundscape:\n" + self.meta["tail"]
        )
        meta = dict(source_block=0, original_action=action,
                    reference_mapped_action=action, raw_dialogue=dialogue,
                    numeric_speech_times_advisory=False)
        prev["action_provenance"] = [meta]
        self.assertTrue(self.node.run(**self.arguments())[1])
        for text in ("Keep the volume unchanged throughout both shots.",
                     "No music in the next shot.",
                     "Keep the presenter visible throughout both shots.",
                     "Let the final note ring.", "Sustain the original voice."):
            for flag in range(1, 4):
                row = dict(meta)
                if flag & 1:
                    row["original_action"] += text
                if flag & 2:
                    row["reference_mapped_action"] += text
                prev["action_provenance"] = [row]
                self.unchanged(self.arguments())
        for field, val in (("raw_dialogue", dialogue + " Extra."),
                           ("source_block", False), ("extra", "New instruction.")):
            prev["action_provenance"] = [dict(meta, **{field: val})]
            self.unchanged(self.arguments())
        prev["action_provenance"] = [meta]
        prev["speaker_units"][0]["subject"] = 2
        self.unchanged(self.arguments())


    def test_missing_or_disagreeing_origin_is_never_eligible(self):
        for missing in (False, True):
            for field, value in (("subject", 2), ("source_block", 1), ("voice", 2),
                                 ("subject", True), ("source_block", False)):
                self.setUp()
                prev = self.plan["segments"][0]
                if missing:
                    del prev["action_provenance"]
                prev["speaker_units"][0][field] = value
                self.unchanged(self.arguments())
            self.setUp()
            prev = self.plan["segments"][0]
            if missing:
                del prev["action_provenance"]
            prev["prompt"] = prev["prompt"].replace("Subject 1", "Subject 2").replace("S1", "S2")
            self.unchanged(self.arguments())
            prev["speaker_units"] = "invalid"
            self.unchanged(self.arguments())
        for field in ("prompt", "speaker_units", "source_blocks", "action_provenance"):
            self.setUp()
            del self.plan["segments"][0][field]
            self.unchanged(self.arguments())


    def test_header_conflicts_are_checked_before_normalizing(self):
        for who, alias in ((2, 2), (1, 2), (2, 1), (1, 1)):
            for joint in (False, True):
                self.setUp()
                line = (f"<Subject {who}> (S{alias}), a man with dark hair; "
                        "their identity and wardrobe are referenced from <Picture 4>.\n")
                self.meta["header"] = line + self.meta["header"]
                if joint:
                    for row in self.plan["segments"]:
                        row["prompt"] = line + row["prompt"]
                self.unchanged(self.arguments())
        for key in ("identity_subjects", "declared_subjects", "subject_roles", "bindings"):
            self.setUp()
            for row in self.plan["segments"]:
                row[key] = {}
            self.unchanged(self.arguments())


    def test_incomplete_picture_tables_cannot_be_used(self):
        for k in ("slot_1", "slot_9", "slot_0", "slot_10", "original_slots",
                  "bindings", "slot_indices", "subject_roles", "picture_slots"):
            for val in (None, False, 0, 7, [], [1]):
                for idx in (0, 1):
                    self.setUp()
                    self.plan["segments"][idx][k] = val
                    self.unchanged(self.arguments())
        for mask in (1, 2, 3):
            self.setUp()
            if mask & 1:
                row = self.plan["segments"][1]
                row["prompt"] = row["prompt"].replace(
                    "Hard cut.", "Hard cut to a close-up of the cup from <Picture 9>."
                )
            if mask & 2:
                self.rendered = ("<Picture 1> shows a bottle.\ndetailed_description:\n"
                                 + self.rendered)
            self.unchanged(self.arguments())

    def test_bound_picture_words_and_declarations(self):
        from yunlu_nodes.quiet_music_onset import _product_scope
        role = "<Subject 1> (S1), a speaker from <Picture 3>."
        table = "Declared uploaded references, with their original user roles: <Picture 3>, <Picture 7>."
        for name in ("blue ceramic bowl", "square box", "red book"):
            original = f"<Picture 7> shows the {name}."
            header = "\n".join([role, original, table])
            body = f"detailed_description:\nHard cut to a close-up of the {name} from <Picture 7>."
            out = (original + "\n" + body.replace("Hard cut to", "In a studio,")).replace("<Picture 7>", "<Picture 1>")
            def check(h=header, b=body, c=out):
                return _product_scope([h, header, header], role, [3, 7], "7", b, c)
            self.assertTrue(check())
            for intro in ("", "Studio view. ", "Preserve the original shape. "):
                extra = intro + "<Picture 9> shows a bottle.\n"
                self.assertFalse(check(h=extra + header))
                self.assertFalse(check(c=extra.replace("9", "1") + out))
            self.assertFalse(check(b=body.replace(name, "bottle")))
            self.assertFalse(check(c=out.replace("of the " + name, "of the bottle")))
            self.assertFalse(check(b=body + " The bottle remains stationary."))
            self.assertFalse(check(h=header.replace("<Picture 3>,", "<Picture 9>,")))
            for space in (" ", "  ", "   ", "\t"):
                for row in ("In a studio, a close-up of the bottle.",
                            "The bottle remains stationary.", "This mug stays still."):
                    extra = " " + row.replace(" ", space)
                    self.assertFalse(check(c=out + extra))
                    self.assertFalse(check(b=body + extra))
                    self.assertFalse(check(b=body + extra, c=out + extra))

    def test_cannot_reopen_scene_after_visual_ending(self):
        for phrase in ("In a studio, a close-up of the bottle.",
                       "In a studio, a detail shot of the jar.",
                       "The resting object alone occupies the foreground. Bright light."):
            self.unchanged(dict(self.arguments(), compiled=self.rendered.replace(
                "life.", "life. " + phrase,
            )))

    def test_places_must_match_in_all_sections(self):
        from yunlu_nodes.quiet_music_onset import _projected_header
        headers = ["summary: Two shots in a studio. retention_analysis: Keep the original shape."] * 3
        heading = (
            "subject_definitions: <picture 1> shows the book. summary: "
            "[reference generation] single uninterrupted indoor still life in a studio. "
            "the entire composition is established at the first instant and remains unchanged. "
            "retention_analysis: keep the original shape. use the reference for the physical object only. "
            "generate the full scene with its natural contact shadow and material texture. "
            "exclude source-image subtitles, screen captions, title cards, playback controls, search boxes "
            "and player interfaces. physical product labels and scene signage requested by the user "
            "remain part of the scene."
        )
        def check(h, v, rows):
            return _projected_header(h, "shows the book", "book", rows, "in " + v + ", a close-up")
        self.assertTrue(check(heading, "a studio", headers))
        for other in ("a shop", "a kitchen", "a workshop", "a plain studio"):
            self.assertFalse(check(heading, other, headers))
            self.assertFalse(check(heading.replace("a studio", other), "a studio", headers))
            for pos in range(3):
                updated = headers.copy()
                updated[pos] = updated[pos].replace("a studio", other)
                self.assertFalse(check(heading, "a studio", updated))

    def test_complete_headers_reject_unassigned_clauses(self):
        from yunlu_nodes.quiet_music_onset import _authored_headers
        role = ("<Subject 1> (S1), a presenter with dark glasses; her identity and "
                "wardrobe are referenced from <Picture 3>. She speaks in natural English.")
        obj = "shows the blue bowl"
        inventory = "Declared uploaded references, with their original user roles: <Picture 3>, <Picture 7>."
        lines = [
            "subject_definitions:", role, "<Picture 7> " + obj + ".",
            "summary:", "Two shots in a kitchen.", "retention_analysis:",
            "Keep the original shape.", inventory,
        ]
        raw = "\n".join(lines)
        prompt = raw.replace("<Picture 7> shows", "Declared visual reference: <Picture 7> shows")
        def check(rows):
            return _authored_headers(rows, role, "7", obj, inventory)
        self.assertTrue(check([raw, prompt, prompt]))
        for cue in ("Studio view.", "A studio scene.", "A daylight studio scene.",
                    "An indoor product presentation.", "Keep the original cap."):
            for split in ("\n", " ", "\t"):
                for i in range(len(lines) + 1):
                    injected = split.join(lines[:i] + [cue] + lines[i:])
                    self.assertFalse(check([injected, prompt, prompt]))
                    self.assertFalse(check([raw, injected, injected]))
                    self.assertFalse(check([injected] * 3))
        self.assertFalse(check([raw, prompt + " Studio view.", prompt]))
        self.assertFalse(check([raw, prompt, prompt.replace("Two shots", "Three shots")]))

    def test_minimal_plan_must_not_change_or_stack_settings(self):
        for first in ("Studio view.", "Two shots in a shop.", "Two shots in a kitchen.",
                      "A daylight studio scene. Preserve the original shape."):
            for prefix in ("", "Studio view.", "Two shots in a shop.", "Two shots in a kitchen.",
                           "A daylight studio scene. Preserve the original shape."):
                self.setUp()
                self.meta["header"] = first
                if prefix:
                    for row in self.plan["segments"]:
                        row["prompt"] = prefix + "\n" + row["prompt"]
                if not prefix or prefix == first:
                    self.assertTrue(self.node.run(**self.arguments())[1])
                else:
                    self.unchanged(self.arguments())
        for sep in (" ", "\n", "\t"):
            for other in ("Two shots in a shop.", "Two shots in a kitchen.",
                          "A daylight studio scene.", "Studio view.", "Keep the original label."):
                for order in (True, False):
                    for copy in (True, False):
                        self.setUp()
                        parts = ("Studio view.", other)
                        raw = sep.join(parts if order else reversed(parts))
                        self.meta["header"] = raw
                        if copy:
                            for row in self.plan["segments"]:
                                row["prompt"] = raw + "\n" + row["prompt"]
                        self.unchanged(self.arguments())

    def test_minimal_body_requires_one_coherent_sound_policy(self):
        for cue in (
            "Quiet room tone and faint breeze only.",
            "Quiet room tone only.",
            "No dialogue.",
            "No dialogue. Low room tone only.",
            "Follow the chosen total duration, the authored actions, "
            "their exact lines and the intentional pauses.",
        ):
            for at in ("Hard cut.", "Stationary.", "No dialogue."):
                for sep in (" ", "\n", "\t"):
                    self.setUp()
                    shot = self.plan["segments"][1]
                    shot["prompt"] = shot["prompt"].replace(at, at + sep + cue)
                    self.unchanged(self.arguments())

    def test_minimal_sound_projection_and_stationary_subject(self):
        for level in ("Gentle", "Soft", "Quiet", "Low"):
            for effect in ("", " and faint breeze"):
                self.setUp()
                shot = self.plan["segments"][1]
                request = level + " room tone" + effect + " only."
                shot["prompt"] = shot["prompt"].replace(
                    "Quiet room tone only.", request
                ).replace("Stationary.", "Motionless. Soft light.")
                if request != "Quiet room tone only.":
                    self.unchanged(self.arguments())
                self.rendered = self.rendered.replace("Quiet room tone only.", request)
                self.assertTrue(self.node.run(**self.arguments())[1])
                shot["prompt"] = shot["prompt"].replace(
                    "Motionless.", "Motionless. The bottle remains stationary."
                )
                self.unchanged(self.arguments())
    def test_all_declared_totals_must_match_the_cumulative_clock(self):
        for frames, seconds in (
            (48, 2), (96, 2), (48, 4), (96.0, 4.0), ("96", 4),
            (96, True), (None, 4), (96, "4"), (96, float("nan")),
            (96, float("inf")), (True, 4), (97, 4.0), (95, 95 / 24),
        ):
            self.setUp()
            self.plan.update(output_frames=frames, actual_seconds=seconds)
            self.unchanged(self.arguments())
        for update in (dict(output_frames=96), dict(actual_seconds=4.0),
                       dict(output_start=24), dict(frame_rate=30),
                       dict(mode="voice"), dict(max_seconds=2)):
            self.setUp()
            self.plan.update(update)
            self.unchanged(self.arguments())
        for seconds in (4, 4.0):
            self.setUp()
            self.plan.update(output_frames=96, actual_seconds=seconds)
            self.assertTrue(self.node.run(**self.arguments())[1])

    def test_native_clock_matches_producer(self):
        from ppc_workflow_nodes.fixed_text_nodes import PPCFixed970010
        for n in (64000, 65335, 65336, 128000, 0, -1):
            with self.subTest(native_samples=n):
                self.setUp()
                self.clock.update(native_samples=n)
                args = self.arguments()
                value, _, problem = PPCFixed970010().run(json.dumps(dict(
                    decoded_count=48, sample_rate=32000, segment_index=1,
                    native_audio_seconds=n / 32000,
                )), json.dumps(self.state))
                if n not in (64000, 65335):
                    self.assertTrue(problem)
                    self.unchanged(args)
                    continue
                self.assertFalse(problem)
                self.assertTrue(self.node.run(**args)[1])
                self.assertTrue(self.node.run(**dict(args, clock=value))[1])
                for key in ("trim_seconds", "fade_in_seconds", "fade_out_seconds",
                            "audio_origin"):
                    broken = json.loads(value)
                    broken[key] = None
                    self.unchanged(dict(args, clock=json.dumps(broken)))
                    self.unchanged(dict(args, clock=json.dumps(dict(self.clock, **{key: 0}))))

    def test_prior_record_cannot_contain_unverified_facts(self):
        for key, bad in (("decoded_count", 96), ("planned_output_start", 48),
                         ("source_blocks", [1]), ("text", "Another line."),
                         ("keep_start", 1), ("sample_rate", 48000),
                         ("source_blocks", [False]), ("keep_count", 48)):
            with self.subTest(field=key, value=bad):
                self.setUp()
                self.state["records"][0][key] = bad
                self.unchanged(self.arguments())
        self.setUp()
        self.state["ambience_previous"] = {"seconds": 4.0}
        self.unchanged(self.arguments())

    def test_native_record_reconstructed_and_bound(self):
        self.plan["segments"][0].update(native_audio=True, model_frames=48, original_slots=[1])
        self.state["records"][0].update(
            decoded_count=48, planned_output_start=0, keep_start=0, keep_count=48,
            source_blocks=[0], original_slots=[1], sample_rate=32000,
            text="A line.", model_frames=48, native_audio_seconds=2.0,
            ambience_context_plan={"current": {"seconds": 2.0}},
        )
        self.state.update(paths=["output/selflift_auto_segment_check.mp4"],
                          ambience_previous={"seconds": 2.0})
        from yunlu_nodes.quiet_music_onset import _prior_records_match
        self.assertFalse(_prior_records_match(self.state, self.plan["segments"]))
        from ppc_workflow_nodes.fixed_text_nodes import (
            PPCFixed762000, PPCFixed762001, PPCFixed7801682, PPCFixed762018,
        )
        def call(cls, *values):
            out, _, bad = cls().run(*values)
            self.assertFalse(bad)
            return out
        seg = call(PPCFixed762000, json.dumps(self.plan["segments"][0]))
        context = call(PPCFixed762001, seg, '{"records":[],"paths":[]}')
        actual = call(PPCFixed7801682, context, seg)
        record = json.loads(call(PPCFixed762018, json.dumps(self.state["records"][0]), actual))
        self.state["records"][0] = record
        self.state["ambience_previous"] = record["ambience_context_plan"]["current"].copy()
        self.assertTrue(_prior_records_match(self.state, self.plan["segments"]))
        for key, value in (("delivered_frames", 96), ("render_frames", 96),
                           ("delivered_seconds", 4.0), ("enabled", True)):
            state = json.loads(json.dumps(self.state))
            state["records"][0]["ambience_context_plan"][key] = value
            self.assertFalse(_prior_records_match(state, self.plan["segments"]))
        for block in ("current", "head_trim", None):
            context = record["ambience_context_plan"]
            for key in context[block] if block else context:
                state = json.loads(json.dumps(self.state))
                obj = state["records"][0]["ambience_context_plan"]
                del (obj[block] if block else obj)[key]
                self.assertFalse(_prior_records_match(state, self.plan["segments"]))
        # This minimal fixture deliberately has no reference table. Its
        # partial identity metadata must continue to block the full transition.
        self.unchanged(self.arguments())
        args = self.arguments()
        for field, bad in (("decoded_count", 96), ("sample_rate", 16000),
                           ("source_blocks", [False]), ("original_slots", [True]),
                           ("text", "Another line."), ("native_audio_seconds", 2.25),
                           ("planned_output_start", 48), ("keep_start", 2),
                           ("model_frames", 56), ("keep_count", 40)):
            state = json.loads(args["state"])
            state["records"][0][field] = bad
            self.assertFalse(_prior_records_match(state, self.plan["segments"]))
            self.unchanged(dict(args, state=json.dumps(state)))
        for key, bad in (("ambience_previous", {"seconds": 3.0}), ("paths", ["missing"])):
            state = dict(self.state, **{key: bad})
            self.assertFalse(_prior_records_match(state, self.plan["segments"]))
            self.unchanged(dict(args, state=json.dumps(state)))
