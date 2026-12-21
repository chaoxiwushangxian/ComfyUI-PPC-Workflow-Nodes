import json
import unittest
import sys
import types
from unittest.mock import Mock, patch
import yunlu_nodes.dialogue_join as join

import torch
from yunlu_nodes.dialogue_join import PPCDialogueJoinProbe, PPCDialogueJoinReview


def segment(i, text):
    line = f"<d>[Chinese]{text}</d>"
    return {
        "segment_index": i,
        "shot": i,
        "text": text,
        "native_audio": True,
        "visual_only": False,
        "guide_enabled": False,
        "continuation": False,
        "carry_image": False,
        "source_blocks": [i],
        "speaker_units": [{"subject": "1", "voice": 1, "source_block": i}],
        "source_metadata": {
            "header": "Voice timbre only.",
            "tail": "Low nonverbal room tone.\nnon_diegetic_music:\nNone.",
        },
        "prompt": f"[Shot 1] <Subject 1> (S1) speaks softly: {line}",
        "action_provenance": [
            {
                "source_block": i,
                "original_action": "The subject speaks.",
                "raw_dialogue": line,
            }
        ],
    }


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.probe = PPCDialogueJoinProbe()
        self.review = PPCDialogueJoinReview()
        self.a = segment(0, "风景真漂亮。")
        self.b = segment(1, "我们继续出发。")
        self.plan = {"count": 2, "mode": "with_voice", "segments": [self.a, self.b]}
        self.state = {
            "paths": ["a"],
            "records": [
                {
                    "sample_rate": 32000,
                    "output_start": 0,
                    "segment_index": 0,
                    "retained_count": 24,
                    "decoded_count": 24,
                    "keep_count": 24,
                    "keep_start": 0,
                    "source_blocks": [0],
                    "text": self.a["text"],
                }
            ],
        }
        self.clock = {
            "segment_index": 1,
            "output_start": 24,
            "retained_count": 24,
            "pad_samples": 0,
            "native_samples": 32000,
            "target_samples": 32000,
            "clock": "cumulative_video_24fps_32000hz",
            "audio_origin": "native_vae_before_aac",
        }
        self.wave = torch.zeros(1, 2, 32000)
        self.prev = torch.zeros_like(self.wave)
        self.signal = torch.sin(torch.arange(32000) * 0.2) * 0.15
        self.wave[..., 640:3840] = self.signal[640:3840]
        self.wave[..., 11520:] = self.signal[11520:]

    def args(self):
        return {
            "current": {"waveform": self.wave, "sample_rate": 32000},
            "previous": {"waveform": self.prev, "sample_rate": 32000},
            "plan": json.dumps(self.plan),
            "state": json.dumps(self.state),
            "clock": json.dumps(self.clock),
            "live": json.dumps(self.b),
            "mixed": False,
            "narration": False,
            "visual": False,
            "special": False,
            "enabled": True,
        }

    def bypass(self, **updates):
        args = self.args() | updates
        review, *clips = self.probe.inspect_join(**args)
        self.assertEqual(self.review.check_lazy_status(review), [])
        out, flag = self.review.choose(review)
        self.assertFalse(flag)
        self.assertIs(out, args["current"])
        self.assertTrue(all(x is out for x in clips))

    def test_optional_onset_threshold(self):
        port = self.probe.INPUT_TYPES()["optional"]["protect_long_onset"]
        self.assertEqual(port, ("BOOLEAN", {"default": False}))
        for end_ms, skip in [(110, False), (115, True), (120, True), (135, True)]:
            self.wave[..., 640:5120] = 0
            self.wave[..., 640:end_ms * 32] = self.signal[640:end_ms * 32]
            rv, *_ = self.probe.inspect_join(**self.args(), protect_long_onset=True)
            self.assertEqual(self.review.check_lazy_status(rv), [] if skip else ["full"])

    def test_protect_capped_recovery(self):
        self.bypass(protect_long_onset=True)
        for value in [False, None, "true", 1]:
            rv, *_ = self.probe.inspect_join(**self.args(), protect_long_onset=value)
            self.assertEqual(self.review.check_lazy_status(rv), ["full"])
        self.wave[..., 3200:3840] = 0
        rv, *_ = self.probe.inspect_join(**self.args(), protect_long_onset=True)
        self.assertEqual(self.review.check_lazy_status(rv), ["full"])

    def test_preserve_timing_and_onset_isolation(self):
        for channels in [2, 1]:
            self.wave = self.wave[:, :channels]
            self.prev = self.prev[:, :channels]
            before = self.wave.clone()
            rv, orig, one, two, preview = self.probe.inspect_join(**self.args())
            self.assertEqual(
                [x["waveform"].shape[-1] for x in (orig, one, two, preview)],
                [32000, 25920, 24000, 32000],
            )
            out, flag = self.review.choose(
                rv, **dict.fromkeys(self.review.keys, "我们继续出发")
            )
            self.assertTrue(flag)
            self.assertIs(out, preview)
            self.assertTrue(torch.equal(before, self.wave))
            self.assertTrue(
                torch.equal(before[..., 5760:], out["waveform"][..., 5760:])
            )
            self.assertLess(out["waveform"][..., 640:3840].abs().max().item(), 0.006)

    def test_reject_each_mismatch_and_missing(self):
        rv, *_ = self.probe.inspect_join(**self.args())
        values = {}
        for key in self.review.keys:
            self.assertEqual(self.review.check_lazy_status(rv, **values), [key])
            for bad in ["我们出发", "我们继续出发啊", "", None]:
                test = values | {key: bad}
                if bad is not None:
                    self.assertEqual(self.review.check_lazy_status(rv, **test), [])
                out, flag = self.review.choose(rv, **test)
                self.assertFalse(flag)
                self.assertIs(out, rv[1])
            values[key] = self.b["text"]

    def test_protected_routes(self):
        self.bypass(enabled=False)
        for key in ("special", "visual", "mixed", "narration"):
            self.bypass(**{key: True})
        for key in ("state", "plan", "clock", "live"):
            self.bypass(**{key: "{"})
        self.b["speaker_units"][0]["voice"] = 2
        self.bypass()

    def test_timing(self):
        for key, bad in {
            "segment_index": 0,
            "output_start": 25,
            "native_samples": 30000,
            "clock": "unknown",
            "pad_samples": 1,
        }.items():
            self.bypass(clock=json.dumps(self.clock | {key: bad}))
        self.state["records"][0]["keep_start"] = 1
        self.bypass()

    def test_effects(self):
        for key in ("header", "tail"):
            self.setUp()
            self.b["source_metadata"][key] = (
                "Bell ringing. " + self.b["source_metadata"][key]
            )
            self.bypass()
        self.setUp()
        self.b["prompt"] += " A door slams."
        self.bypass()
        self.setUp()
        self.a["source_metadata"]["tail"] = "Quiet ambience. non_diegetic_music: piano"
        self.bypass()

    def test_protect_requested_sounds_at_both_sides(self):
        for side in ("a", "b"):
            for cue in ("clapping", "clapped", "handclaps", "applause", "taps",
                        "tapping", "knocked", "coughing", "敲门", "鼓掌", "咳嗽"):
                for field in ("header", "tail", "original_action", "prompt"):
                    with self.subTest(side=side, cue=cue, field=field):
                        self.setUp()
                        segment = getattr(self, side)
                        target = segment["source_metadata"]
                        if field == "original_action":
                            target = segment["action_provenance"][0]
                        elif field == "prompt":
                            target = segment
                        target[field] = cue + ". " + target[field] if field == "tail" else target[field] + " " + cue
                        self.bypass()

    def return_fixture(self):
        for row, mode in (
            (self.a, "says in an off-screen voiceover"),
            (self.b, "speaks"),
        ):
            row["source_metadata"]["tail"] = "Quiet room tone. non_diegetic_music: None."
            action = row["action_provenance"][0]
            action["original_action"] = "<Subject 1> (S1) " + mode + ": "
            row["prompt"] = "[Shot 1] " + action["original_action"] + action["raw_dialogue"]
        self.wave[..., 640:3840] *= 0.08

    def test_quiet_return_is_reviewed_without_changing_dialogue_gain(self):
        self.return_fixture()
        original = self.wave.clone()
        review, *clips = self.probe.inspect_join(**self.args())
        self.assertEqual(self.review.check_lazy_status(review), ["full"])
        values = {k: self.b["text"] for k in self.review.keys}
        out, ok = self.review.choose(review, **values)
        self.assertTrue(ok)
        self.assertTrue(torch.equal(self.wave, original))
        self.assertTrue(torch.equal(out["waveform"][..., 5760:], original[..., 5760:]))
        self.assertLess(out["waveform"][..., 640:3840].abs().max(), 0.001)
        for key in values:
            fallback, ok = self.review.choose(review, **(values | {key: "缺字"}))
            self.assertFalse(ok)
            self.assertIs(fallback["waveform"], self.wave)

    def test_voiceover_return_scope(self):
        self.return_fixture()
        self.bypass(enabled=False)
        for key in ("mixed", "visual", "special", "narration"):
            self.bypass(**{key: True})
        self.prev[..., -320:] = 0.05
        self.bypass()
        for side in ("a", "b"):
            for key, value in (("subject", "2"), ("voice", 3), ("voice", True)):
                self.setUp()
                self.return_fixture()
                getattr(self, side)["speaker_units"][0][key] = value
                self.bypass()
            for key in ("continuation", "guide_enabled", "carry_image", "visual_only"):
                self.setUp()
                self.return_fixture()
                getattr(self, side)[key] = True
                self.bypass()
            for cue in ("foley", "overlapping voices", "clapping", "原声", "咳嗽"):
                for field in ("prompt", "header", "tail", "original_action"):
                    self.setUp()
                    self.return_fixture()
                    row = getattr(self, side)
                    if field == "prompt":
                        row[field] += " " + cue
                    elif field == "original_action":
                        row["action_provenance"][0][field] += " " + cue
                    else:
                        row["source_metadata"][field] += " " + cue
                    self.bypass()
        self.setUp()
        self.return_fixture()
        self.b["prompt"] += " off-camera narration"
        self.bypass()
        self.setUp()
        self.return_fixture()
        self.b["prompt"] += " overall_soundscape: tapping. Quiet room tone. non_diegetic_music: None."
        self.bypass()

    def test_conflicting_references_or_speakers(self):
        for prefix in ("<Audio 2> ", "overlapping voices ", "foley "):
            self.setUp()
            self.return_fixture()
            self.a["prompt"] = prefix + self.a["prompt"]
            self.bypass()
        self.setUp()
        self.return_fixture()
        self.b["prompt"] += " <Subject 2> interrupts."
        self.bypass()

    def test_natural_onsets(self):
        self.prev[..., -100:] = 0.5
        self.bypass()
        self.prev.zero_()
        self.wave[:] = self.signal
        self.bypass()
        self.wave.zero_()
        self.bypass()
        self.setUp()
        self.b = segment(1, "啊，我们继续出发。")
        self.plan["segments"][1] = self.b
        self.bypass()

    def test_short_transient_followed_by_late_speech(self):
        self.wave.zero_()
        self.wave[..., 640:2240] = self.signal[640:2240]
        self.wave[..., 20800:] = self.signal[20800:]
        before = self.wave.clone()
        rv, *_, candidate = self.probe.inspect_join(**self.args())
        checks = dict.fromkeys(self.review.keys, self.b["text"])
        out, flag = self.review.choose(rv, **checks)
        self.assertTrue(flag)
        self.assertIs(out, candidate)
        self.assertTrue(torch.equal(before, self.wave))
        self.assertTrue(torch.equal(before[..., 5760:], out["waveform"][..., 5760:]))
        self.assertLess(out["waveform"][..., 640:2240].abs().max().item(), 0.002)
        for key in checks:
            result, flag = self.review.choose(rv, **{**checks, key: "different"})
            self.assertFalse(flag)
            self.assertIs(result, rv[1])
        self.bypass(enabled=False)
        self.bypass(narration=True)
        self.bypass(mixed=True)
        self.bypass(special=True)

    def test_late_window_rejects_long_onset_and_isolated_spike(self):
        self.wave[..., 11520:20800] = 0
        self.bypass()
        self.wave[..., 2240:] = 0
        self.wave[..., 20800:20960] = self.signal[20800:20960]
        self.bypass()
        self.wave[:, 0, 20800:] = self.signal[20800:]
        self.bypass()
        self.wave[..., 20800] = float("nan")
        self.bypass()

    def test_delayed_edge_only_with_sustained_quiet(self):
        for start, end, accept in [(20, 95, True), (20, 100, True),
                                   (15, 100, False), (25, 105, False)]:
            with self.subTest(start=start, end=end):
                self.wave.zero_()
                sl = slice(start * 32, end * 32)
                self.wave[..., sl] = self.signal[sl]
                self.wave[..., 20800:] = self.signal[20800:]
                if not accept:
                    self.bypass()
                    continue
                rv, before, _, _, after = self.probe.inspect_join(**self.args())
                self.assertEqual(self.review.check_lazy_status(rv), ["full"])
                self.assertTrue(torch.equal(before["waveform"][..., 5760:],
                                            after["waveform"][..., 5760:]))
                for key in self.review.keys:
                    values = dict.fromkeys(self.review.keys, self.b["text"])
                    values[key] = "我们出发"
                    out, ok = self.review.choose(rv, **values)
                    self.assertFalse(ok)
                    self.assertIs(out, before)
                self.wave[..., 8480:8640] = self.signal[8480:8640] * 0.1
                self.bypass()

    def test_requested_join_sounds_are_preserved(self):
        for side in ("a", "b"):
            for cue in ("快门声", "咔哒", "轻响", "脚步声", "shutter", "click", "chimes"):
                for field in ("header", "tail", "original_action", "prompt"):
                    with self.subTest(side=side, cue=cue, field=field):
                        self.setUp()
                        row = getattr(self, side)
                        target = row["source_metadata"]
                        if field == "original_action":
                            target = row["action_provenance"][0]
                        elif field == "prompt":
                            target = row
                        target[field] = cue + ". " + target[field] if field == "tail" else target[field] + " " + cue
                        self.bypass()


class LocalReviewTests(unittest.TestCase):
    def setUp(self):
        self.base = JoinTests()
        self.base.setUp()
        self.base.wave[..., 2400:3840] = 0
        self.args = self.base.args() | dict(protect_long_onset=True, local_text_review=True)
        self.review = self.base.review
        self.probe = self.base.probe
        self.text = self.base.b["text"]
        self.good = dict(text=self.text, segments=[dict(text=self.text, temperature=0,
                         avg_logprob=-0.15, compression_ratio=1.0, no_speech_prob=0.02)])

    def run_mock(self, replies):
        model = Mock()
        model.transcribe.side_effect = replies
        deps = {"folder_paths": types.SimpleNamespace(get_temp_directory=lambda: "."),
                "soundfile": types.SimpleNamespace(write=Mock())}
        with patch.dict(sys.modules, deps), patch.object(join, "_local_medium", return_value=model) as loader:
            rv, *clips = self.probe.inspect_join(**self.args)
            self.assertEqual(loader.call_count, 1)
        return rv, clips, model

    def test_four_readings_one_load(self):
        rv, clips, model = self.run_mock([self.good]*4)
        self.assertEqual(model.transcribe.call_count, 4)
        self.assertTrue(all(c.kwargs["word_timestamps"] is False for c in model.transcribe.call_args_list))
        self.assertEqual(self.review.check_lazy_status(rv), [])
        result, applied = self.review.choose(rv)
        self.assertIs(result, clips[-1])
        self.assertIs(applied, True)

    def test_reject_each_uncertain_reading(self):
        for i in range(4):
            for bad in [dict(self.good, text="额外"+self.text), dict(self.good,segments=[]),
                        dict(self.good,segments=[dict(self.good["segments"][0],avg_logprob=-1)]),
                        dict(self.good,segments=[dict(self.good["segments"][0],no_speech_prob=float("nan"))]),
                        RuntimeError("unavailable")]:
                replies = [self.good]*4
                replies[i] = bad
                rv, clips, model = self.run_mock(replies)
                self.assertEqual(model.transcribe.call_count, i+1)
                self.assertEqual(self.review.check_lazy_status(rv), ["full"])
                self.assertIs(self.review.choose(rv)[0], self.args["current"])
                self.assertIs(self.review.choose(rv, **dict.fromkeys(self.review.keys,self.text))[0], clips[-1])

    def test_opt_in_and_prior_protections(self):
        port = self.probe.INPUT_TYPES()["optional"]["local_text_review"]
        self.assertIs(port[1]["default"], False)
        with patch.object(join,"_confirm_text") as call:
            for value in (False, None, 1, "true"):
                self.probe.inspect_join(**dict(self.args,local_text_review=value))
            self.probe.inspect_join(**dict(self.args,protect_long_onset=False))
            for name in ("mixed","narration","visual","special"):
                self.probe.inspect_join(**dict(self.args,**{name:True}))
            call.assert_not_called()

    def test_missing_model_falls_back(self):
        with patch.object(join, "_confirm_text",side_effect=ImportError()):
            rv,*_ = self.probe.inspect_join(**self.args)
        self.assertEqual(self.review.check_lazy_status(rv),["full"])
        self.assertIs(self.review.choose(rv)[1],False)
