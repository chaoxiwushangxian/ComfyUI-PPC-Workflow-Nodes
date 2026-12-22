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
