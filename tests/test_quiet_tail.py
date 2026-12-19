"""Synthetic tests of clock, protection and selective ambience replacement."""

import json
import unittest

import numpy as np
import torch
from yunlu_nodes.quiet_tail import PPCQuietTail


def example(scene="courtyard", channels=2, frames=72):
    tail = "Continuous room tone, no background voices.\nnon_diegetic_music: None."
    src = "detailed_description:\n[Shot 1]\n<d>Hello.</d>\n"
    rows = [
        {
            "segment_index": 0,
            "shot": 0,
            "text": "Hello.",
            "visual_only": False,
            "output_start": 0,
            "keep_count": frames,
        }
    ]
    for i in (1, 2):
        body = f"No dialogue. A {scene} view <Picture 1>. No vocalization."
        src += f"[Shot {i + 1}]\n{body}\n"
        rows.append(
            {
                "shot": i,
                "segment_index": i,
                "visual_only": True,
                "native_audio": True,
                "text": "",
                "source_blocks": [],
                "speaker_units": [],
                "original_slots": [1],
                "continuation": False,
                "guide_enabled": False,
                "source_metadata": {"header": "", "tail": tail},
                "output_start": i * frames,
                "keep_count": frames,
                "prompt": "[Shot 1]\n" + body + "\noverall_soundscape:" + tail,
            }
        )
    src += "overall_soundscape:" + tail
    plan = {
        "schema": "rh-native-plan-v1",
        "mode": "with_voice",
        "count": 3,
        "segments": rows,
        "output_frames": 3 * frames,
    }
    rng = np.random.default_rng(1)
    signal = rng.normal(0, 0.006, (1, channels, frames * 4000)).astype(np.float32)
    offset = frames / 24
    a, b = round((offset + 0.8) * 32000), round((offset + 1.6) * 32000)
    signal[:, :, a:b] += 0.1 * np.sin(np.arange(b - a) * 0.081)
    intervals = f"0.2-1.3,{offset + 0.8}-{offset + 1.6}"
    return {
        "audio": {"waveform": torch.from_numpy(signal), "sample_rate": 32000},
        "enabled": True,
        "source": src,
        "plan": json.dumps(plan),
        "low": intervals,
        "high": intervals,
        "previously_selected": False,
        "mixed": False,
    }


class TestQuietTail(unittest.TestCase):
    def setUp(self):
        self.guard = PPCQuietTail()

    def unchanged(self, kw):
        result, edited = self.guard.apply(**kw)
        self.assertIs(result, kw["audio"])
        self.assertFalse(edited)

    def test_alignment(self):
        for scene, ch, f in [
            ("courtyard", 1, 72),
            ("studio", 2, 80),
            ("balcony", 2, 60),
        ]:
            kw = example(scene, ch, f)
            y = kw["audio"]["waveform"]
            before = y.clone()
            out, changed = self.guard.apply(**kw)
            self.assertTrue(changed)
            z = out["waveform"]
            self.assertEqual(z.shape, y.shape)
            self.assertTrue(torch.equal(y, before))
            start = round(f * 32000 / 24)
            self.assertTrue(
                torch.equal(y[..., : start + 16000], z[..., : start + 16000])
            )
            self.assertTrue(
                torch.equal(y[..., start + 64000 :], z[..., start + 64000 :])
            )
            piece = z[..., start + 32000 : start + 46000]
            self.assertGreater(float(piece.std()), 0.002)
            self.assertLess(float(piece.std()), 0.015)

    def test_lazy(self):
        kw = example()
        self.assertFalse(self.guard.INPUT_TYPES()["required"]["enabled"][1]["default"])
        for field, val in [
            ("enabled", False),
            ("mixed", True),
            ("previously_selected", True),
            ("source", ""),
            ("plan", "{}"),
        ]:
            args = {**kw, field: val, "low": None, "high": None}
            self.assertEqual(self.guard.check_lazy_status(**args), [])
            self.unchanged({**kw, field: val})
        for low, want in [
            (None, ["low"]),
            ("", []),
            ("bad", []),
            ("0-1", []),
            (kw["low"], ["high"]),
        ]:
            self.assertEqual(
                self.guard.check_lazy_status(**{**kw, "low": low, "high": None}), want
            )

    def test_protection(self):
        kw = example()
        for key, value in [
            ("text", "Line"),
            ("continuation", True),
            ("guide_enabled", True),
            ("source_blocks", [1]),
            ("speaker_units", [1]),
            ("first_frame_enabled", True),
            ("raw_passthrough", True),
            ("action_provenance", [1]),
            ("output_start", 1),
            ("keep_count", 5),
            ("original_slots", [2]),
            ("shot", 7),
            ("carry_image", True),
            ("native_audio", False),
        ]:
            x = json.loads(kw["plan"])
            x["segments"][1][key] = value
            self.unchanged({**kw, "plan": json.dumps(x)})
        for key in ("low", "high"):
            for token in (
                "0-2",
                "3.84-3.9",
                "",
                None,
                "0-3,1-2",
                "3.8-14",
                "inf-2",
                "x",
                "4-4",
            ):
                self.unchanged({**kw, key: token})
        for cue in (
            "keep original sound",
            "retain voiceover",
            "play music",
            "add a beep",
            "a bird chirps",
            "a phone rings",
            "She laughs out loud",
            "a bell rings",
            "music cue",
            "a camera shutter",
        ):
            p = json.loads(kw["plan"])
            for row in p["segments"][1:]:
                row["prompt"] = row["prompt"].replace(
                    "No dialogue.", f"No dialogue. {cue}."
                )
            self.unchanged(
                {
                    **kw,
                    "source": kw["source"].replace(
                        "No dialogue.", f"No dialogue. {cue}."
                    ),
                    "plan": json.dumps(p),
                }
            )

    def test_ambiguous(self):
        for typ in ("silent", "late", "click", "nan", "clock", "tone"):
            kw = example()
            w = kw["audio"]["waveform"]
            if typ == "silent":
                w.zero_()
            if typ == "late":
                kw["high"] = "0-1,6-8"
            if typ == "click":
                w[:, :, (4 * 32000)] = 0.95
            if typ == "nan":
                w[:, :, 0] = float("nan")
            if typ == "clock":
                kw["audio"]["waveform"] = w[..., :-1600]
            if typ == "tone":
                w[:] = 0.02 * torch.sin(torch.arange(w.shape[-1]) * 0.24)
            self.unchanged(kw)
