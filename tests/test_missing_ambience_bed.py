"""Generated inputs only. Verify a silent closing shot and all bypasses."""

import json
import unittest

import torch

from yunlu_nodes.missing_ambience_bed import PPCMissingAmbienceBed

SCRIPT = """[Shot 1]
A cyclist at <Picture 6> says <d>Welcome to the park.</d>
[Shot 2]
No dialogue. A still view of the path in <Picture 6>.
overall_soundscape:
Quiet nonverbal location ambience only.
non_diegetic_music:
None."""
RATE = 32000


def row(source=SCRIPT, **changes):
    base = dict(visual_only=True, native_audio=True, text="", source_blocks=[],
                speaker_units=[], shot=1, segment_index=1,
                source_metadata={"tail": source.partition("overall_soundscape:")[2]})
    return json.dumps(dict(base, **changes))


def audio(x, sr=RATE):
    return {"waveform": x, "sample_rate": sr}


class MissingBedTests(unittest.TestCase):
    def setUp(self):
        self.fn = PPCMissingAmbienceBed().fill
        self.x = audio(torch.zeros(1, 2, RATE))
        self.ctx = audio(torch.randn(1, 2, RATE * 2, generator=torch.Generator().manual_seed(10)) * 0.002)

    def check_skip(self, **changes):
        args = dict(audio=self.x, context=self.ctx, enabled=True, source=SCRIPT, segment=row())
        args.update(changes)
        output, used = self.fn(**args)
        self.assertIs(output, args["audio"])
        self.assertIs(used, False)

    def test_opt_in(self):
        schema = PPCMissingAmbienceBed.INPUT_TYPES()["required"]
        self.assertIs(schema["enabled"][1]["default"], False)
        for bad in (False, 1, "true", None):
            self.check_skip(enabled=bad)

    def test_layout_and_level(self):
        for sr, ch, n in [(24000, 1, .4), (32000, 2, 3.7), (44100, 2, 9), (48000, 1, 30)]:
            x = torch.zeros(1, ch, round(n * sr))
            prev = torch.randn(1, ch, sr, generator=torch.Generator().manual_seed(103)) * .003
            before = prev.clone()
            out, ok = self.fn(audio(x, sr), audio(prev, sr), SCRIPT, row(), True)
            self.assertTrue(ok)
            y = out["waveform"]
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(out["sample_rate"], sr)
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(y[..., [0, -1]].abs().max(), 0)
            self.assertLess(y.abs().max(), .025)
            self.assertTrue(.0002 < y.square().mean().sqrt() < .0031)
            self.assertEqual(x.abs().max(), 0)
            self.assertTrue(torch.equal(prev, before))

    def test_no_waveform_reuse(self):
        p = self.ctx["waveform"]
        alt = -p.view(1, 2, 50, -1).flip(2).reshape_as(p)
        a, ok = self.fn(self.x, self.ctx, SCRIPT, row(), True)
        b, used = self.fn(self.x, audio(alt), SCRIPT, row(), True)
        self.assertTrue(ok and used)
        self.assertTrue(torch.allclose(a["waveform"], b["waveform"], atol=1e-7))

    def test_live_audio(self):
        x = self.x["waveform"].clone()
        x[..., -1] = .00011
        for bad in (x, x + .03, x + float("nan"), x + float("inf")):
            self.check_skip(audio=audio(bad))

    def test_source_instructions(self):
        for word in ("absolute silence", "silent", "no ambient sound", "music", "sfx", "no background noise", "another room", "gasp", "at first",
                     "knock", "whisper", "without sound", "foley", "bell", "voiceover",
                     "spoken except at the end", "ringing bell", "wind", "<Video 1>",
                     "use <Audio 1>", "mute", "<d>word</d>", "\u9759\u97f3"):
            s = SCRIPT.replace("A still", word + ". A still")
            self.check_skip(source=s, segment=row(s))

    def test_ambiguous_and_conflicting_instructions(self):
        for text in (
            "Keep this shot completely quiet.", "No noise of any kind.",
            "Do not add any noise.", "Cut to a different room.", "Cut to another scene.",
            "The setting switches to a different city.", "A car horn blares.",
            "Keep the track noiseless.", "No added background noise.",
            "A new office space.", "A transition outdoors.", "We move to the patio.",
            "The same prop in a separate building.", "No background layer.",
            "Quiet throughout.", "A siren.", "Two beeps.", "A soft whistle.",
            "Background chatter.", "The clatter continues.", "A distant bark.", "Only the ticking of a clock.", "An unspecified cue.",
        ):
            with self.subTest(text=text):
                s = SCRIPT.replace("No dialogue.", "No dialogue. " + text)
                self.check_skip(source=s, segment=row(s))

    def test_visual_word_cannot_authorize_a_cue(self):
        for text in (
            "Keep this shot at zero volume.", "Set the volume to 0% for this shot.",
            "No background hiss.", "The camera pans from the park to a busy airport.",
            "The camera is now in a hospital instead of the park.",
            "Only a piano in the background.", "No dialogue, just a piano solo.",
            "No dialogue; do not add anything to the soundtrack.",
            "No dialogue; absolutely nothing should be heard.",
            "No dialogue; a mysterious instruction midway through the shot.",
            "No dialogue, add marimba in the background.",
            "No dialogue and a flute under the camera shot.",
            "The camera sees a new city.", "No dialogue, maximum gain.",
        ):
            with self.subTest(text=text):
                s = SCRIPT.replace("No dialogue.", text if text.startswith("No dialogue") else "No dialogue. " + text)
                self.check_skip(source=s, segment=row(s))

    def test_other_settings(self):
        for visual in (
            "A fixed wide view of the trees in <Picture 6>.",
            "The cup from <Picture 6> is still on the table.",
            "A close-up of the book from <Picture 6>. Soft daylight.",
        ):
            s = SCRIPT.replace("A still view of the path in <Picture 6>.", visual)
            _, used = self.fn(self.x, self.ctx, s, row(s), True)
            self.assertTrue(used, visual)

    def test_source_structure(self):
        for s in (SCRIPT.replace("path in <Picture 6>", "path in <Picture 7>"),
                  SCRIPT.replace("Quiet", "Loud"), SCRIPT.replace("None.", "Piano."),
                  SCRIPT.replace("[Shot 1]", "[Shot 0]"), SCRIPT.replace("No dialogue.", ""),
                  SCRIPT.replace("A still", "A different location. A still"),
                  SCRIPT.replace("No dialogue.", "No dialogue until the end."),
                  SCRIPT.replace("No dialogue.", "No dialogue. Then she speaks."),
                  SCRIPT.replace("<d>", ""), SCRIPT + "\ntrack"):
            self.check_skip(source=s, segment=row(s))

    def test_missing_or_stale_segment(self):
        for v in ("", "[]", "{}", "null", None, row(source_metadata={}), "{"):
            self.check_skip(segment=v)
        for k, v in (("speaker_units", [{}]), ("visual_only", 1), ("native_audio", False),
                     ("text", "yes"), ("shot", True), ("segment_index", 0), ("shot", 2),
                     ("continuation", True), ("raw_passthrough", True), ("guide_enabled", True),
                     ("action_provenance", [1]), ("source_blocks", [0]), ("local_cut_frames", [2])):
            self.check_skip(segment=row(**{k: v}))

    def test_invalid_inputs(self):
        x = self.x["waveform"]
        for bad in (None, {}, audio(x, RATE + 1), audio(x.double()), audio(x[0]),
                    audio(x[..., :100]), audio(torch.zeros(2, 2, RATE)), audio(x[:, :1])):
            self.check_skip(audio=bad)
            self.check_skip(context=bad)
        for prev in (x, x + .1, x + float("nan"), x + .003):
            self.check_skip(context=audio(prev))

    def compiled(self, slot=6, local=1):
        slots = [slot] if local == 1 else [1, slot]
        order = slots + [0] * (9 - len(slots))
        raw = SCRIPT.replace("<Picture 6>", f"<Picture {slot}>")
        body = raw.partition("[Shot 2]")[2].replace(f"<Picture {slot}>", f"<Picture {local}>")
        return raw, json.loads(row(
            raw, original_slots=slots, slot_indices=order, prompt="[Shot 1]" + body,
            bindings=[dict(local_picture=i, original_slot=s) for i, s in enumerate(slots, 1)],
            **{f"slot_{i}": s for i, s in enumerate(order, 1)}
        ))

    def test_complete_compiled_shot_and_mapped_pictures(self):
        for i in range(1, 10):
            for local in ([1, 2] if i > 1 else [1]):
                raw, q = self.compiled(i, local)
                out, used = self.fn(self.x, self.ctx, raw, json.dumps(q), True)
                self.assertTrue(used)
                self.assertIsNot(out, self.x)

    def test_preserve_on_unknown_body_sound_or_header(self):
        for cue in ("Leave this completely muted.", "Only piano.", "He speaks again.",
                    "Use <Picture 9>.", "A different place.", "Keep the original mix.",
                    "An unknown instruction.", "<d>Yes</d>", "No additional noise."):
            for where in ("start", "body", "sound", "header", "end"):
                raw, q = self.compiled()
                if where == "start":
                    q["prompt"] = cue + "\n" + q["prompt"]
                elif where == "header":
                    q["source_metadata"]["header"] = cue
                elif where == "end":
                    q["prompt"] += "\n" + cue
                else:
                    key = "overall_soundscape:" if where == "body" else "non_diegetic_music:"
                    q["prompt"] = q["prompt"].replace(key, cue + "\n" + key)
                with self.subTest(cue=cue, where=where):
                    self.check_skip(source=raw, segment=json.dumps(q))

    def test_compiled_slot_and_structure_conflicts(self):
        raw, q = self.compiled()
        for changes in (
            dict(prompt=None), dict(prompt=False), dict(prompt=""),
            dict(prompt=q["prompt"].replace("No dialogue.", "Dialogue.")),
            dict(prompt=q["prompt"].replace("<Picture 1>", "<Picture 2>")),
            dict(prompt=q["prompt"].replace("Shot 1", "Shot 2")),
            dict(slot_1=1), dict(slot_2=False), dict(original_slots=[6, 6]),
            dict(original_slots=[True]), dict(original_slots=[]), dict(slot_indices=[6]),
            dict(bindings=[None]), dict(bindings=[dict(original_slot=6, local_picture=True)]),
            dict(bindings=[dict(original_slot=1, local_picture=1)]),
        ):
            self.check_skip(source=raw, segment=json.dumps(dict(q, **changes)))
        self.check_skip(source=raw, segment=json.dumps(q).replace('"prompt":', '"prompt":"Mute.", "prompt":'))
        del q["prompt"]
        self.check_skip(source=raw, segment=json.dumps(q))

    def test_compare_whole_declarations_without_dropping_negations(self):
        raw, q = self.compiled()
        original = "The person never sings.\nThe setting is warm.\n"
        q["source_metadata"]["header"] = original
        q["prompt"] = "The setting is warm.\n" + q["prompt"]
        self.assertTrue(self.fn(self.x, self.ctx, original + raw, json.dumps(q), True)[1])
        for value in ("The person sings.", "The setting is warm.\nThe person never sings."):
            bad = q["prompt"].replace("The setting is warm.", value)
            self.check_skip(source=original + raw, segment=json.dumps(dict(q, prompt=bad)))

    def test_wrapped_negations_and_unrecognized_soundtrack_requests(self):
        for authored, compiled in (
            ("Never play\npiano.", "piano."), ("The person must not\nspeak again.", "speak again."),
            ("No\nadded vocals.", "added vocals."), ("The person never\nsings.", "sings."),
            ("The person never\r\nspeaks.", "speaks."), ("Piano only.", "Piano only."),
            ("The person never\nstands.", "stands."), ("A gentle flute.", "A gentle flute."),
            ("Violin under the scene.", ""), ("A solo oboe.", "A solo oboe."),
            ("Cello in the background.", "Cello in the background."),
            ("A trumpet near the desk.", "A trumpet near the desk."),
        ):
            raw, q = self.compiled()
            q["source_metadata"]["header"] = authored
            q["prompt"] = compiled + "\n" + q["prompt"]
            with self.subTest(authored=authored):
                self.check_skip(source=authored + "\n" + raw, segment=json.dumps(q))

    def test_visual_header_soft_wrap_and_structured_field_labels(self):
        for actual, rendered in (
            ("The setting is warm.", "The setting is warm."),
            ("The setting is\nwarm.", "The setting is warm."),
            ("The person never\nsings.", "The person never sings."),
            ("summary:\nA red cup.\nThe setting is warm.", "summary:\nThe setting is warm."),
            ("subject_definitions:\nA girl.\nsummary:\nA green book.", "summary:\nA green book."),
        ):
            raw, q = self.compiled()
            q["source_metadata"]["header"] = actual
            q["prompt"] = rendered + "\n" + q["prompt"]
            with self.subTest(actual=actual):
                self.assertTrue(self.fn(self.x, self.ctx, actual + "\n" + raw, json.dumps(q), True)[1])

    def test_voice_profiles_are_scoped_to_their_role_or_spoken_shots(self):
        line = "He speaks with a native English male voice, directly on camera."
        role = "subject_definitions:\n<Subject 1> is the presenter. "
        for header, expected in (
            (role + line, True),
            ("During the spoken shots " + line.lower(), True),
            ("A still view of a kitchen.", True),
            ("In the final shot " + line.lower(), False),
            ("Last shot: she speaks with a Chinese female voice, directly on camera.", False),
            ("Shot 2: the presenter speaks with a native English male voice, directly on camera.", False),
            ("Last shot. " + line, False),
            (role + "In the last shot. " + line, False),
            (role + "\nsummary:\n" + line, False),
            (role + "In the final shot " + line.lower(), False),
            (role + "Last shot: during the spoken shots " + line.lower(), False),
            (role + "<Picture 1> is the setting. " + line, False),
        ):
            raw, q = self.compiled()
            q["source_metadata"]["header"] = header
            q["prompt"] = header + "\n" + q["prompt"]
            with self.subTest(header=header):
                out, used = self.fn(self.x, self.ctx, header + "\n" + raw, json.dumps(q), True)
                self.assertIs(used, expected)
                if not expected:
                    self.assertIs(out, self.x)

    def test_voice_scope_must_survive_each_projection(self):
        label = "subject_definitions:\n"
        one = "<Subject 1> is the presenter. "
        two = "<Subject 2> is the host. "
        voice = "He speaks with a native English male voice, directly on camera."
        for original, partial, expected in (
            (label + one + voice, label + one + voice, True),
            (label + one + voice, voice, False),
            (label + one + voice, label + voice, False),
            (label + one + voice, one + voice, False),
            (label + one + two + voice, label + one + voice, False),
            (label + one + two + voice, label + two + voice, True),
            (label + one + two + voice, label + one, True),
            (label + one + two + voice, "", True),
        ):
            for field in ("prompt", "metadata"):
                raw, q = self.compiled()
                q["source_metadata"]["header"] = partial if field == "metadata" else original
                q["prompt"] = (partial if field == "prompt" else original) + "\n" + q["prompt"]
                with self.subTest(field=field, partial=partial):
                    out, used = self.fn(self.x, self.ctx, original + "\n" + raw, json.dumps(q), True)
                    self.assertIs(used, expected)
                    if not used:
                        self.assertIs(out, self.x)

    def test_wrapping_context_cannot_turn_a_profile_into_a_shot_direction(self):
        label = "subject_definitions:\n"
        role = "<Subject 1> is the presenter. "
        line = "He speaks with a native English male voice, directly on camera."
        for title in ("Last shot.", "Shot 2.", "Final shot:", "Shot 2:", "The last scene"):
            head = title + "\n" + label + role + line
            for fragment in (title + " " + line, title + "\n" + label + line, line, role + line):
                for field in ("prompt", "metadata"):
                    raw, q = self.compiled()
                    q["source_metadata"]["header"] = fragment if field == "metadata" else head
                    q["prompt"] = (fragment if field == "prompt" else head) + "\n" + q["prompt"]
                    self.check_skip(source=head + "\n" + raw, segment=json.dumps(q))
