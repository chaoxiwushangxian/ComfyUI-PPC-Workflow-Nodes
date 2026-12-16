import json
import unittest

import torch

from yunlu_nodes.indoor_room_tone import PPCIndoorRoomTone


class TestRoomTone(unittest.TestCase):
    def setUp(self):
        self.node = PPCIndoorRoomTone()
        self.audio = {"sample_rate": 32000, "waveform": torch.ones(1, 2, 64000)}
        self.source = "[Shot 1]\nA vase in a studio. No dialogue.\noverall_soundscape:\nQuiet room tone only.\nnon_diegetic_music:\nNone."
        self.segment = dict(shot=0, text="", native_audio=True, guide_enabled=False, visual_only=True, source_blocks=[])
        self.plan = dict(schema="rh-native-plan-v1", mode="without_voice", count=1, segments=[self.segment])
        self.flags = ",".join(["true"] * 9) + "|true,true,true|true,true,true|4.0"

    def render(self, **kw):
        args = dict(audio=self.audio, enabled=True, source=self.source, plan=json.dumps(self.plan), flags=self.flags)
        return self.node.render(**{**args, **kw})

    def test_protected(self):
        self.assertFalse(self.node.INPUT_TYPES()["required"]["enabled"][1]["default"])
        for case in [dict(enabled=False), dict(flags=""), dict(flags=self.flags.replace("|true", "|false")),
                     dict(plan="{}"), dict(plan="[]"), dict(plan="not-json"), dict(plan=json.dumps({**self.plan, "mode": "with_voice"})),
                     dict(source=self.source.replace("None.", "Piano.")), dict(source=self.source.replace("No dialogue.", "")),
                     dict(source=self.source.replace("non_diegetic_music", "overall_soundscape"))]:
            audio, applied = self.render(**case)
            self.assertIs(audio, self.audio)
            self.assertFalse(applied)
        for text in ["<Audio 1>", "<Video 2>", "<Subject 1>", "<d>Line</d>", "Original audio.", "Keep footsteps.",
                     "Music.", "Singing.", "Laughter.", "Silence.", "Wind.", "保留原声", "A bell rings."]:
            self.assertFalse(self.render(source=text + "\n" + self.source)[1])
        for key, value in dict(guide_enabled=True, native_audio=False, visual_only=False, text="Hi", source_blocks=[0]).items():
            self.assertFalse(self.render(plan=json.dumps({**self.plan, "segments": [{**self.segment, key: value}]}))[1])

    def test_layout(self):
        for shape in [(1, 2), (1, 3, 32000), (2, 1, 32000), (1, 1, 200)]:
            self.assertFalse(self.render(audio={**self.audio, "waveform": torch.ones(shape)})[1])
        self.audio["waveform"][0, 0, 0] = float("nan")
        self.assertFalse(self.render()[1])

    def test_independent(self):
        for rate in (24000, 32000, 44100, 48000):
            for channels in (1, 2):
                x = torch.ones(1, channels, rate)
                a = dict(sample_rate=rate, waveform=x)
                y, ok = self.render(audio=a)
                self.assertTrue(ok)
                z = y["waveform"]
                self.assertTrue(torch.equal(z, self.render(audio={**a, "waveform": -x})[0]["waveform"]))
                self.assertEqual(z.shape, x.shape)
                self.assertEqual(y["sample_rate"], rate)
                self.assertTrue(0.004 < z.square().mean().sqrt() < 0.006)
                self.assertEqual(z[..., [0, -1]].abs().max(), 0)
                self.assertTrue(torch.all(x == 1))

    def test_multi(self):
        self.plan.update(count=2, segments=[self.segment, {**self.segment, "shot": 1}])
        s = self.source.replace("overall_soundscape", "[Shot 2]\nAnother view. No dialogue.\noverall_soundscape")
        self.assertTrue(self.render(source=s)[1])
        self.assertFalse(self.render(source=s.replace("No dialogue.", "", 1))[1])
