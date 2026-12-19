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


class TestSeparatedActionWindows(unittest.TestCase):
    def fixture(self, scene="hall", channels=2, frames=90, detail="Footsteps. She stops."):
        kw = example(scene, channels, frames)
        plan = json.loads(kw["plan"])
        shot = plan["segments"][1]
        marker = f"A {scene} view"
        for item, key in ((shot, "prompt"), (kw, "source")):
            item[key] = item[key].replace(marker, detail + " " + marker, 1)
        kw["plan"] = json.dumps(plan)
        offset = frames / 24
        boundary = offset + max(1.7, offset * 0.52)
        first = boundary + 0.22
        last = 2 * offset + 1.7
        kw["low"] = kw["high"] = (
            f"0.20-1.50,{boundary - 0.06:.3f}-{first + 0.7:.3f},"
            f"{last:.3f}-{last + 0.6:.3f}"
        )
        wave = kw["audio"]["waveform"].numpy()
        for pos in (first, last):
            start = round(pos * 32000)
            wave[:, :, start:start + 19200] += 0.24 * np.sin(np.arange(19200) * 0.12)
        wave[:, :, round(boundary * 32000)] = 0.85
        return kw, first, last

    def test_opt_in(self):
        guard = PPCQuietTail()
        self.assertFalse(guard.INPUT_TYPES()["optional"]["protect_actions_separately"][1]["default"])
        for scene, ch, frames in (("lobby", 1, 84), ("park", 2, 90), ("deck", 2, 96)):
            with self.subTest(scene=scene):
                kw, first, last = self.fixture(scene, ch, frames)
                original = kw["audio"]["waveform"].clone()
                self.assertFalse(guard.apply(**kw)[1])
                kw["protect_actions_separately"] = True
                self.assertEqual(guard.check_lazy_status(**dict(kw, low=None)), ["low"])
                out, ok = guard.apply(**kw)
                self.assertTrue(ok)
                z = out["waveform"]
                self.assertTrue(torch.equal(original, kw["audio"]["waveform"]))
                self.assertEqual(original.shape, z.shape)
                stop = round((first - 0.15) * 32000)
                self.assertTrue(torch.equal(original[..., :stop], z[..., :stop]))
                for t in (first, last):
                    start = round(t * 32000)
                    self.assertLess(float(z[..., start:start + 16000].abs().max()), 0.06)

    def test_ambiguous_action_does_not_veto_later_speech(self):
        kw, first, last = self.fixture()
        w = kw["audio"]["waveform"]
        start = round(first * 32000)
        w[..., start:start + 19200] = 0
        w[..., start:start + 320] = 0.4
        out, ok = PPCQuietTail().apply(**kw, protect_actions_separately=True)
        self.assertTrue(ok)
        z = out["waveform"]
        limit = round((last - 0.20) * 32000)
        self.assertTrue(torch.equal(w[..., :limit], z[..., :limit]))
        self.assertFalse(torch.equal(w[..., limit:], z[..., limit:]))

    def test_intent_protection(self):
        for text in ("Footsteps throughout.", "Footsteps. She stops. A bell rings.",
                     "Footsteps. She stops. Keep the original audio.",
                     "Footsteps. She stops. Background speech.",
                     "Footsteps. She stops. Piano."):
            with self.subTest(detail=text):
                kw, _, _ = self.fixture(detail=text)
                out, ok = PPCQuietTail().apply(**kw, protect_actions_separately=True)
                self.assertFalse(ok)
                self.assertIs(out, kw["audio"])

    def test_low_level_and_noisy_background(self):
        for noisy in (True, False):
            kw, first, last = self.fixture()
            w = kw["audio"]["waveform"]
            start = round(first * 32000)
            w[..., start:start + 19200] *= 0.34
            if noisy:
                w[..., start - 7040:start] = 0.03
            z, changed = PPCQuietTail().apply(**kw, protect_actions_separately=True)
            self.assertTrue(changed)
            block = slice(start, start + 16000)
            self.assertEqual(torch.equal(w[..., block], z["waveform"][..., block]), noisy)

class TestShortGaps(unittest.TestCase):
    def test_guarded_gap(self):
        from yunlu_nodes.quiet_tail import _short_ambience_gap
        rng = np.random.default_rng(35)
        for channels in (1, 2):
            y = rng.normal(0, 0.035, (64000, channels))
            def check(x, t=1.46, edge=1.9, drift=0):
                return _short_ambience_gap(x, 1, t, [(0, 1), (t+drift, 1.8)], [0, edge])
            self.assertTrue(check(y))
            self.assertFalse(check(y, edge=1.2))
            self.assertFalse(check(y, drift=0.09))
            self.assertFalse(check(y, t=1.55))
            self.assertFalse(check(y * 0.1))
            self.assertFalse(check(0.06 * np.sin(np.arange(64000)[:,None] * 0.1)))
            y[40000] = 0.88
            self.assertFalse(check(y))

    def test_opt_in_and_default(self):
        guard = PPCQuietTail()
        self.assertFalse(guard.INPUT_TYPES()["optional"]["smooth_short_gaps"][1]["default"])
        for scene,ch in (("office", 1), ("garden", 2)):
            kw = example(scene, ch, 96)
            kw["low"] = kw["high"] = "0.2-1.3,4.8-5.6,6.06-6.75"
            w = kw["audio"]["waveform"]
            rng = np.random.default_rng(35)
            section = slice(182400, 192000)
            w[..., section] = torch.tensor(rng.normal(0, 0.05, w[..., section].shape))
            original = w.clone()
            old, ok = guard.apply(**kw)
            self.assertTrue(ok)
            new, ok = guard.apply(**kw, smooth_short_gaps=True)
            self.assertTrue(ok)
            self.assertTrue(torch.equal(original, w))
            self.assertTrue(torch.equal(original[..., :144000], new["waveform"][..., :144000]))
            self.assertLess(float(new["waveform"][..., section].std()), 0.015)
            self.assertGreater(float(old["waveform"][..., section].std()), 0.025)
            kw["mixed"] = True
            self.assertFalse(guard.apply(**kw, smooth_short_gaps=True)[1])
