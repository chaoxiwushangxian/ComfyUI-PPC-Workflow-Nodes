import json
import unittest

import torch
from yunlu_nodes.silent_expression import PPCSilentExpressionTail


class TailTests(unittest.TestCase):
    def setUp(self):
        self.node = PPCSilentExpressionTail()
        self.body = "No dialogue. A silent laugh with no vocal sound."
        self.tail = "Quiet room tone. non_diegetic_music: None."
        self.row = {
            "segment_index": 1,
            "shot": 1,
            "output_start": 72,
            "keep_count": 96,
            "text": "",
            "source_blocks": [],
            "speaker_units": [],
            "visual_only": True,
            "native_audio": True,
            "guide_enabled": False,
            "continuation": False,
            "carry_image": False,
        }
        self.wave = (
            torch.randn((1, 2, 128000), generator=torch.Generator().manual_seed(76))
            * 0.004
        )
        self.wave[..., 96000:] *= 18

    def args(self):
        row = dict(
            self.row,
            prompt="[Shot 1]\n" + self.body + "\noverall_soundscape:\n" + self.tail,
            source_metadata={"header": "", "tail": self.tail},
        )
        first = {"segment_index": 0, "output_start": 0, "keep_count": 72}
        return {
            "audio": {"waveform": self.wave, "sample_rate": 32000},
            "source": "[Shot 1]\nA wide shot.\n[Shot 2]\n"
            + self.body
            + "\noverall_soundscape:\n"
            + self.tail,
            "plan": json.dumps(
                {"segments": [first, row], "count": 2, "output_frames": 168}
            ),
            "live": json.dumps(row),
            "enabled": True,
            "mixed": False,
            "previously_selected": False,
        }

    def bypass(self, **changes):
        d = self.args() | changes
        self.assertEqual(self.node.check_lazy_status(**d), [])
        out, used = self.node.apply(**d, intervals="3.0-4")
        self.assertFalse(used)
        self.assertIs(out, d["audio"])

    def test_stable_room_tone(self):
        d = self.args()
        self.assertEqual(self.node.check_lazy_status(**d), ["intervals"])
        for windows in ["3.00-4.00", "3.0-3.36,3.55-4.00"]:
            before = self.wave.clone()
            out, used = self.node.apply(**d, intervals=windows)
            self.assertTrue(used)
            self.assertTrue(torch.equal(before, self.wave))
            w = out["waveform"]
            self.assertTrue(torch.equal(w[..., :90880], before[..., :90880]))
            self.assertEqual(w.shape, before.shape)
            self.assertLess(w[..., 96000:].std().item(), 0.008)
            self.assertGreater(w[..., 96000:].std().item(), 0.002)

    def test_protect(self):
        self.bypass(enabled=False)
        self.bypass(previously_selected=True)
        self.bypass(mixed=True)
        self.bypass(plan="{}")
        self.bypass(live="bad")
        self.bypass(source="unrelated")
        for field in [
            "continuation",
            "guide_enabled",
            "carry_image",
            "raw_passthrough",
            "first_frame_enabled",
        ]:
            self.row[field] = True
            self.bypass()
            self.row[field] = False
        self.row["text"] = "Please wait."
        self.bypass()

    def test_conflicting_requests(self):
        body = self.body
        for cue in [
            "keep original audio",
            "leave a knock",
            "SFX",
            "singing",
            "applause",
            "audible laughter",
            "voiceover",
            "Use <Video 1>",
            "preserve the footsteps",
            "原声",
            "保持笑声",
        ]:
            self.body = body + " " + cue
            self.bypass()
        self.body = "She smiles."
        self.bypass()

    def test_compiled_sound_override(self):
        for cue in ("Keep the footsteps.", "She chuckles.", "An echoing knock."):
            d = self.args()
            plan = json.loads(d["plan"])
            row = plan["segments"][-1]
            row["prompt"] = row["prompt"].replace(self.body, self.body + " " + cue)
            d.update(live=json.dumps(row), plan=json.dumps(plan))
            self.assertFalse(self.node.check_lazy_status(**d))
            self.assertIs(self.node.apply(**d, intervals="3-4")[0], d["audio"])

    def test_invalid_detections(self):
        d = self.args()
        for s in [
            None,
            "",
            "3.0-4.5",
            "1.0-1.6",
            "3.0-3.6,3.1-3.8",
            "1.8-2.0,3.4-4",
            "NaN-4",
            "3-4,",
        ]:
            self.assertIs(self.node.apply(**d, intervals=s)[0], d["audio"])
        self.wave.zero_()
        self.assertIs(self.node.apply(**d, intervals="3-4")[0], d["audio"])

class RemappedTailTests(unittest.TestCase):
    def setUp(self):
        case = TailTests()
        case.setUp()
        self.node = case.node
        self.data = case.args()
        self.data["source"] = self.data["source"].replace(case.body, "<Picture 2> " + case.body)
        plan = json.loads(self.data["plan"])
        row = plan["segments"][-1]
        row["prompt"] = row["prompt"].replace(case.body, "<Picture 1> " + case.body)
        row.update(original_slots=[2, 1], slot_indices=[2, 1] + [0] * 7,
                   bindings=[dict(original_slot=v, local_picture=j, role="declared_reference",
                                  roles=["declared_reference"]) for j, v in enumerate([2, 1], 1)])
        row.update({f"slot_{j}": v for j, v in enumerate(row["slot_indices"], 1)})
        self.data.update(plan=json.dumps(plan), live=json.dumps(row), verify_local_picture_slots=True)

    def reject(self, data):
        self.assertEqual(self.node.check_lazy_status(**data), [])
        out, ok = self.node.apply(**data, intervals="3-4")
        self.assertIs(ok, False)
        self.assertIs(out, data["audio"])

    def test_strict_opt_in_and_previous_chain(self):
        key = "verify_local_picture_slots"
        self.assertEqual(self.node.INPUT_TYPES()["optional"][key], ("BOOLEAN", {"default": False}))
        self.reject({k: v for k, v in self.data.items() if k != key})
        for flag in (False, "true", None, 1):
            self.reject(self.data | {key: flag})
        for flag in ("mixed", "previously_selected"):
            self.reject(self.data | {flag: True})
        self.assertEqual(self.node.check_lazy_status(**self.data), ["intervals"])
        out, ok = self.node.apply(**self.data, intervals="3-4")
        self.assertTrue(ok)
        expected, used = self.node.apply(**dict(self.data, source=self.data["source"].replace(
            "<Picture 2>", "<Picture 1>"), verify_local_picture_slots=False), intervals="3-4")
        self.assertTrue(used)
        self.assertTrue(torch.equal(out["waveform"], expected["waveform"]))

    def test_unproven_or_stale_bindings(self):
        for name, value in (("original_slots", [2, 2]), ("slot_indices", [2, 1]),
                            ("slot_1", 1), ("slot_2", True), ("slot_9", 1),
                            ("bindings", None), ("bindings", []), ("original_slots", "21")):
            for location in ("live", "plan", "both"):
                p, q = json.loads(self.data["plan"]), json.loads(self.data["live"])
                if location != "live":
                    p["segments"][-1][name] = value
                if location != "plan":
                    q[name] = value
                self.reject(self.data | dict(plan=json.dumps(p), live=json.dumps(q)))
        for name, value in (("local_picture", 2), ("original_slot", 3),
                            ("roles", ["scene"]), ("role", "speaker")):
            p = json.loads(self.data["plan"])
            row = p["segments"][-1]
            row["bindings"][0][name] = value
            self.reject(self.data | dict(plan=json.dumps(p), live=json.dumps(row)))

    def test_no_fuzzy_script_matching(self):
        for value in ("<Picture 9>", "<Picture 02>", "<Picture 2> extra", "<Audio 2>",
                      "<Picture 2> <d>line</d>", "<Picture 2> and <Picture 1>"):
            self.reject(self.data | dict(source=self.data["source"].replace("<Picture 2>", value)))
        for cue in ("Keep original audio.", "Preserve the footsteps.", "A whisper.", "He sings."):
            data = {k: (v.replace("No dialogue.", "No dialogue. " + cue) if k in
                        ("source", "live", "plan") else v) for k, v in self.data.items()}
            self.reject(data)

    def test_additions_are_not_compiler_text(self):
        for cue in ("<Picture 9>", "Show <Picture 9>.", "<Picture 02>", "Keep all live audio.",
                    "Preserve the dialogue.", "He speaks now.", "She says hello.",
                    "Something unanticipated.", "原声保留。"):
            for place in ("before", "body", "sound", "end"):
                row = json.loads(self.data["live"])
                text = row["prompt"]
                if place == "before":
                    row["prompt"] = cue + "\n" + text
                elif place == "body":
                    row["prompt"] = text.replace("no vocal sound.", "no vocal sound. " + cue)
                elif place == "sound":
                    row["prompt"] = text.replace("overall_soundscape:", "overall_soundscape: " + cue)
                else:
                    row["prompt"] = text + " " + cue
                plan = json.loads(self.data["plan"])
                plan["segments"][-1] = row
                self.reject(self.data | dict(plan=json.dumps(plan), live=json.dumps(row)))

    def test_projected_header_must_have_a_source(self):
        p = json.loads(self.data["plan"])
        row = p["segments"][-1]
        row["prompt"] = "<Picture 1> is the setting.\n" + row["prompt"]
        data = self.data | dict(plan=json.dumps(p), live=json.dumps(row))
        self.reject(data)
        data["source"] = "<Picture 2> is the setting.\n" + data["source"]
        self.assertEqual(self.node.check_lazy_status(**data), ["intervals"])
        self.assertTrue(self.node.apply(**data, intervals="3-4")[1])

    def test_no_cross_statement_projection(self):
        def with_header(raw, compiled):
            p = json.loads(self.data["plan"])
            row = p["segments"][-1]
            row["prompt"] = compiled + "\n" + row["prompt"]
            return self.data | dict(source=raw + "\n" + self.data["source"],
                                    live=json.dumps(row), plan=json.dumps(p))
        for first, second in (
            ("She never says hello.", "She says hello."),
            ("He never speaks now.", "He speaks now."),
            ("No one speaks now.", "one speaks now."),
            ("No dialogue.", "dialogue."),
            ("She says hello.", "She says hello."),
            ("She says hello.", ""),
            ("Room. She says hello.", "Room."),
            ("Room. She whispers to the audience.", "Room."),
            ("Room. Keep the audio.", "Room."),
            ("A dog never runs.", "A dog runs."),
            ("The first wall is red. The other wall is blue.", "The first wall is blue."),
        ):
            self.reject(with_header(first, second))
        raw = "<Picture 2> is the actor. <Picture 1> is the setting."
        self.reject(with_header(raw, "<Picture 1> is the setting."))
        self.assertEqual(self.node.check_lazy_status(**with_header(
            raw, "<Picture 2> is the setting.")), ["intervals"])

class VocalReentryTests(unittest.TestCase):
    def setUp(self):
        self.t = TailTests()
        self.t.setUp()
        self.node = self.t.node

    def sample(self, first=True, second=True, harmonic=True, sweep=True):
        x = torch.randn((1, 2, 128000), generator=torch.Generator().manual_seed(89)) * 0.004
        for enabled, start, hz in [(first, 2.3, 175), (second, 3.4, 250)]:
            if not enabled:
                continue
            t = torch.arange(6400) / 32000
            phase = 2 * torch.pi * hz * (t + (t * t if sweep else 0))
            signal = torch.sin(phase)
            if harmonic:
                signal += 0.7 * torch.sin(2 * phase)
            i = round(start * 32000)
            x[..., i:i + len(t)] += 0.06 * signal
        self.t.wave = x
        return self.t.args()

    def expect_original(self, d, text="2-3.25", flag=True):
        out, used = self.node.apply(**d, intervals=text, verify_vocal_reentry=flag)
        self.assertFalse(used)
        self.assertIs(out, d["audio"])

    def test_opt_in_only(self):
        d = self.sample()
        self.assertEqual(self.node.INPUT_TYPES()["optional"]["verify_vocal_reentry"],
                         ("BOOLEAN", {"default": False}))
        self.assertFalse(self.node.apply(**d, intervals="2-3.25")[1])
        for flag in (False, None, "true", 1, 0):
            self.expect_original(d, flag=flag)
        for text in ("2-3.25", "2-3.95"):
            before = self.t.wave.clone()
            out, used = self.node.apply(**d, intervals=text, verify_vocal_reentry=True)
            self.assertTrue(used)
            self.assertTrue(torch.equal(before, self.t.wave))
            w = out["waveform"]
            self.assertEqual(before.shape, w.shape)
            self.assertTrue(torch.equal(before[..., :58880], w[..., :58880]))
            self.assertLess(w[..., 70000:].std().item(), 0.007)
            self.assertGreater(w[..., 70000:].std().item(), 0.002)

    def test_no_unsubstantiated_extension(self):
        for key in ("first", "second", "sweep", "harmonic"):
            self.expect_original(self.sample(**{key: False}))
        self.expect_original(self.t.args() | {"audio": dict(
            waveform=torch.zeros_like(self.t.wave), sample_rate=32000)})
        d = self.sample()
        d["audio"]["waveform"][:, 1, 64000:] = 0
        self.expect_original(d)
        d = self.sample()
        for text in ("", "1.6-3.95", "2-3", "2-3,3.2-3.25", "2-4.1", "a-b", "3-2"):
            self.expect_original(d, text=text)

    def test_protected_ambience_and_scope(self):
        d = self.sample()
        for key, v in (("enabled", False), ("mixed", True), ("previously_selected", True),
                       ("source", ""), ("plan", "{}"), ("live", "{}")):
            self.expect_original(d | {key: v})
        body = self.t.body
        for cue in ["Keep the original audio.", "A bird chirps.", "Phone rings.",
                    "Footsteps.", "Play a piano.", "He speaks.", "Preserve a cough.",
                    "Singing.", "Leave the music.", "There is a whistle.", "Music.", "A saxophone plays.", "The cat meows."]:
            self.t.body = body + " " + cue
            self.expect_original(self.sample())

    def test_unmapped_source_and_non_ambient_tail(self):
        original = self.t.tail
        for cue in ("A bird chirps.", "Phone rings.", "A saxophone plays.",
                    "The cat meows.", "A siren rises twice.", "A cello plays twice.",
                    "A trumpet plays twice.", "A clarinet plays twice.", "Unknown event."):
            self.t.tail = original
            d = self.sample()
            self.expect_original(d | {"source": cue + "\n" + d["source"]})
            self.t.tail = original.replace("Quiet room tone.", "Quiet room tone. " + cue)
            self.expect_original(self.sample())

    def test_transients_and_unrelated_lead_in(self):
        for at in (2.28, 2.9, 3.84, 3.995):
            d = self.sample()
            i = round(at * 32000)
            d["audio"]["waveform"][..., i:i + 160] = 0.65
            self.expect_original(d)
        d = self.sample()
        d["audio"]["waveform"][..., 64000:64160] = 0.65
        out, used = self.node.apply(**d, intervals="2-3.25", verify_vocal_reentry=True)
        self.assertTrue(used)
        self.assertTrue(torch.equal(out["waveform"][..., :64160], self.t.wave[..., :64160]))

    def test_local_stereo_foreground(self):
        for channel in (0, 1):
            for at in (2.90, 3.84):
                for count in (160, 640, 960, 3200):
                    d = self.sample()
                    i = round(at * 32000)
                    w = d["audio"]["waveform"]
                    w[0, channel, i:i + count] += (
                        0.12 * torch.sin(2 * torch.pi * 880 * torch.arange(count) / 32000)
                        * torch.hann_window(count))
                    self.expect_original(d)

    def test_unknown_stage_directions(self):
        body = self.t.body
        for cue in ("An oboe swells twice.", "A harp is plucked twice.",
                    "A duck quacks twice.", "A distant lute.", "Unspecified event."):
            self.t.body = body + " " + cue
            self.expect_original(self.sample())

    def test_reference_labels_are_not_a_free_pass(self):
        for cue in ("<Subject 1> plucks a harp twice.", "<Subject 1> strums a banjo.",
                    "<Picture 1> shows a duck that quacks twice.",
                    "<Subject 1> is the presenter."):
            d = self.sample()
            d["source"] = cue + "\n" + d["source"]
            plan = json.loads(d["plan"])
            row = plan["segments"][-1]
            row["prompt"] = cue + "\n" + row["prompt"]
            row["source_metadata"]["header"] = cue
            d.update(plan=json.dumps(plan), live=json.dumps(row))
            if cue.endswith("presenter."):
                self.assertTrue(self.node.apply(
                    **d, intervals="2-3.25", verify_vocal_reentry=True)[1])
            else:
                self.expect_original(d)

    def test_shared_tonal_inserts(self):
        for at in (2.90, 3.84):
            for hz in (180, 220, 330, 440, 880, 1200):
                d = self.sample()
                i = round(at * 32000)
                d["audio"]["waveform"][..., i:i + 3200] += (
                    0.12 * torch.sin(2 * torch.pi * hz * torch.arange(3200) / 32000)
                    * torch.hann_window(3200))
                self.expect_original(d)

    def test_near_end_detection_preserves_authored_cues(self):
        body = self.t.body
        for cue in ("A harp is plucked.", "A siren rises.", "A duck quacks twice.",
                    "A child plays the piano.", "An oboe swells.", "Unspecified event."):
            self.t.body = body + " " + cue
            d = self.sample()
            self.assertEqual(self.node.check_lazy_status(**d, verify_vocal_reentry=True), [])
            for text in ("2.18-3.25", "2.18-3.95", "2.18-2.60,2.72-3.95"):
                self.expect_original(d, text=text)

    def test_near_end_detection_protects_whole_edit_range(self):
        for at in (2.14, 2.65, 2.92, 3.835):
            for kind in ("impulse", "left", "right", "shared"):
                d = self.sample()
                i = round(at * 32000)
                w = d["audio"]["waveform"]
                if kind == "impulse":
                    w[..., i:i + 100] += 0.65
                else:
                    if kind != "shared":
                        w = w[:, int(kind == "right")]
                    w[..., i:i + 3200] += (
                        0.12 * torch.sin(2 * torch.pi * 880 * torch.arange(3200) / 32000)
                        * torch.hann_window(3200))
                for text in ("2.18-3.95", "2.18-2.60,2.72-3.95"):
                    self.expect_original(d, text=text)

    def test_near_end_normal_bed_and_legacy_selection(self):
        d = self.sample()
        for text in ("2.18-3.95", "2.18-2.60,2.72-3.95"):
            original, used = self.node.apply(**d, intervals=text)
            self.assertTrue(used)
            for flag in (True, False, None, 1, "true"):
                actual, applied = self.node.apply(**d, intervals=text, verify_vocal_reentry=flag)
                self.assertTrue(applied)
                self.assertTrue(torch.equal(original["waveform"], actual["waveform"]))
        d["audio"]["waveform"][..., 92000:92160] += 0.65
        self.expect_original(d, text="2.18-3.95")
        for flag in (False, None, 1, "true"):
            self.assertTrue(self.node.apply(
                **d, intervals="2.18-3.95", verify_vocal_reentry=flag)[1])
