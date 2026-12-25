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
