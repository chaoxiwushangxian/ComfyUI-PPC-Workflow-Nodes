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
