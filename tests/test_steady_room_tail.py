import unittest

import torch
from yunlu_nodes.steady_room_tail import PPCSteadyRoomTail

SCRIPT = """No people or hands.
[Shot 1]
Off-screen narrator: <d>Example.</d>
[Shot 2]
Same angle. No dialogue.
overall_soundscape:
Soft steady room tone.
non_diegetic_music:
N/A."""


class TestSteadyRoom(unittest.TestCase):
    def setUp(self):
        self.node = PPCSteadyRoomTail()
        self.x = (
            torch.randn(1, 2, 96000, generator=torch.Generator().manual_seed(9182))
            * 0.001
        )
        self.x[:, :, 42000:43000] *= 35
        self.base = {
            "ambience": {"sample_rate": 32000, "waveform": self.x, "extra": "keep"},
            "source": SCRIPT,
            "first_seconds": 1.0,
            "tail_seconds": 2.0,
            "isolated_static_branch": True,
            "enabled": True,
        }

    def skip(self, **params):
        args = {**self.base, **params}
        out, applied = self.node.apply(**args)
        self.assertIs(out, args["ambience"])
        self.assertFalse(applied)

    def test_deterministic_and_boundary(self):
        copy = self.x.clone()
        y, active = self.node.apply(**self.base)
        self.assertTrue(active)
        v = y["waveform"]
        self.assertTrue(torch.equal(copy, self.x))
        self.assertEqual(y["extra"], "keep")
        self.assertEqual(v.shape, self.x.shape)
        self.assertTrue(torch.equal(v[:, :, :32001], self.x[:, :, :32001]))
        self.assertTrue(torch.equal(v[:, :, -1], self.x[:, :, -1]))
        self.assertTrue(torch.equal(self.node.apply(**self.base)[0]["waveform"], v))
        self.assertLess(v.abs().max(), 0.01)

    def test_default_and_time(self):
        self.skip(enabled=False)
        self.skip(isolated_static_branch=False)
        self.skip(first_seconds=1.1)
        self.skip(tail_seconds=float("nan"))
        self.skip(first_seconds=-1.0)
        self.assertFalse(self.node.apply(self.base["ambience"], SCRIPT, 1.0, 2.0)[1])

    def test_intent(self):
        for word in (
            "A door slams.",
            "Birds chirp.",
            "music",
            "chime",
            "SFX",
            "knock",
            "original audio",
            "rain",
            "turns",
            "steam",
            "footstep",
            "拟音",
            "[Shot 3]",
            "<d>extra</d>",
        ):
            self.skip(source=SCRIPT.replace("Same angle", word + " Same angle"))
        for word in (
            "No dialogue.",
            "Soft steady room tone.",
            "No people or hands.",
            "Off-screen",
        ):
            self.skip(source=SCRIPT.replace(word, ""))

    def test_unsupported(self):
        for wave in [
            self.x.double(),
            self.x[:, :1],
            self.x.expand(2, -1, -1),
            self.x[0],
            self.x * 0,
            self.x * 100,
            torch.full_like(self.x, float("nan")),
            torch.full_like(self.x, 0.001),
        ]:
            self.skip(ambience={"sample_rate": 32000, "waveform": wave})
        self.skip(ambience={"sample_rate": 44100, "waveform": self.x})

    def test_steady(self):
        self.x[:, :, 42000:43000] /= 35
        self.skip()
