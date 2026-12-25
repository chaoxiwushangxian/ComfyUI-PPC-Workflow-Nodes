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
