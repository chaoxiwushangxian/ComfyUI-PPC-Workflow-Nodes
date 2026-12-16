import unittest

import torch

from yunlu_nodes.steady_room_tail import PPCSteadyRoomTail


SCRIPT = """No people or hands.
[Shot 1]
Off-screen narrator: <d>Example.</d>
[Shot 2]
Close-up of the same box matching <Picture 1> from the same angle. No dialogue.
overall_soundscape:
Soft steady room tone.
non_diegetic_music:
N/A."""


class LocalRoom(unittest.TestCase):
    def setUp(self):
        self.node = PPCSteadyRoomTail()
        self.x = (
            torch.randn(1, 2, 128000, generator=torch.Generator().manual_seed(76))
            * 0.001
        )

    def call(self, *indices, script=SCRIPT, **extra):
        x = self.x.clone()
        for i in indices:
            x[:, :, i : i + 1280] *= 28
        a = {"waveform": x, "sample_rate": 32000}
        copy = x.clone()
        options = dict(
            enabled=True, isolated_static_branch=True, local_transient_only=True
        )
        options.update(extra)
        r, active = self.node.apply(a, script, 1.0, 3.0, **options)
        self.assertTrue(torch.equal(x, copy))
        if not active:
            self.assertIs(r, a)
        return copy, r["waveform"], active

    def test_offsets(self):
        for i in (40000, 76000, 115200):
            copy, y, active = self.call(i)
            self.assertTrue(active)
            self.assertEqual(copy.shape, y.shape)
            self.assertTrue(torch.equal(copy[:, :, : i - 3200], y[:, :, : i - 3200]))
            self.assertTrue(torch.equal(copy[:, :, i + 5120 :], y[:, :, i + 5120 :]))
            self.assertLess(y.abs().max(), 0.01)
            self.assertTrue(torch.equal(y, self.call(i)[1]))

    def test_protect_events(self):
        for pos in [(), (32100,), (125800,), (52000, 71000), (12000,)]:
            self.assertFalse(self.call(*pos)[2])
        for term in (
            "A bell rings.",
            "A quiet click.",
            "Its lid falls.",
            "A door opens.",
            "敲击。",
            "A long pause.",
        ):
            self.assertFalse(
                self.call(
                    72000, script=SCRIPT.replace("No dialogue.", term + " No dialogue.")
                )[2]
            )

    def test_contract(self):
        self.assertIs(
            self.node.INPUT_TYPES()["optional"]["local_transient_only"][1]["default"],
            False,
        )
        self.assertFalse(self.call(72000, enabled=False)[2])
        self.assertFalse(self.call(72000, isolated_static_branch=False)[2])
        for script in (
            SCRIPT.replace("N/A.", "Music."),
            SCRIPT.replace("No dialogue.", "<d>Continue.</d>"),
            SCRIPT.replace("steady room tone", "rain"),
        ):
            self.assertFalse(self.call(72000, script=script)[2])

    def test_global_audio_directions_outside_dialogue(self):
        for cue in (
            "Keep the original track.",
            "Retain location recording.",
            "Include a muted thud.",
            "BGM and a faint jingle.",
            "A metallic clang.",
            "保留同期声。",
            "结尾加一段配乐。",
            "留一声叮。",
        ):
            with self.subTest(cue=cue):
                self.assertFalse(self.call(72000, script=cue + "\n" + SCRIPT)[2])
                spoken = SCRIPT.replace("Example.", cue)
                self.assertTrue(self.call(72000, script=spoken)[2])
