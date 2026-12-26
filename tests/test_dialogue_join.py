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

class IsolatedPrefixTests(unittest.TestCase):
    def setUp(self):
        self.base = JoinTests()
        self.base.setUp()
        self.base.wave[..., 3840:11520] = .001
        self.base.wave[..., 11520:12800] = .001
        self.args = self.base.args() | dict(
            protect_long_onset=True, review_isolated_prefix=True,
            delivered_text=self.base.b["prompt"])
        self.probe = self.base.probe
        self.check = self.base.review
        self.line = self.base.b["text"]
        self.readings = dict.fromkeys(self.check.keys, self.line)
        self.readings["full"] = "很" + self.line

    def reject(self, **updates):
        args = self.args | updates
        review, *clips = self.probe.inspect_join(**args)
        self.assertFalse(self.check.check_lazy_status(review))
        audio, ok = self.check.choose(review, **self.readings)
        self.assertFalse(ok)
        self.assertIs(audio, args["current"])
        self.assertTrue(all(c is audio for c in clips))

    def test_prefix_is_opt_in(self):
        port = self.probe.INPUT_TYPES()["optional"]["review_isolated_prefix"]
        self.assertEqual(port, ("BOOLEAN", {"default": False}))
        for v in (False, 1, None, "true"):
            self.reject(review_isolated_prefix=v)
        for k in ("special", "visual", "narration", "mixed"):
            self.reject(**{k: True})
        self.reject(enabled=False)
        for value in (None, False, 1):
            args = self.args | dict(protect_long_onset=value)
            ref = args | dict(review_isolated_prefix=False)
            result = self.probe.inspect_join(**args)
            before = self.probe.inspect_join(**ref)
            self.assertEqual(result[0][0], before[0][0])
            for a, b in zip(result[1:], before[1:]):
                self.assertTrue(torch.equal(a["waveform"], b["waveform"]))

    def test_prefix_evidence_order(self):
        original = self.base.wave.clone()
        rv, full, s1, s2, preview = self.probe.inspect_join(**self.args)
        data = {}
        for k in self.check.keys:
            self.assertEqual(self.check.check_lazy_status(rv, **data), [k])
            self.assertFalse(self.check.choose(rv, **data)[1])
            data[k] = self.readings[k]
        self.assertEqual(self.check.check_lazy_status(rv, **data), [])
        out, ok = self.check.choose(rv, **data)
        self.assertTrue(ok)
        self.assertIs(out, preview)
        self.assertTrue(torch.equal(original, full["waveform"]))
        self.assertTrue(torch.equal(original[..., 6080:], s1["waveform"]))
        self.assertTrue(torch.equal(original[..., 8000:], s2["waveform"]))
        z = out["waveform"]
        self.assertEqual(z.shape, original.shape)
        self.assertTrue(torch.equal(z[..., :480], original[..., :480]))
        self.assertTrue(torch.equal(z[..., 5760:], original[..., 5760:]))
        self.assertLess(float(z[..., 640:3840].abs().max()), .002)

    def test_uncertain_transcript_preserves_input(self):
        rv, full, *_ = self.probe.inspect_join(**self.args)
        for key in self.check.keys:
            for v in (None, "", 4, self.line[1:], self.line + "错", "多出三个字" + self.line):
                out, ok = self.check.choose(rv, **(self.readings | {key: v}))
                self.assertFalse(ok)
                self.assertIs(out, full)
        for prefix in ("", "前" + self.line[0], self.line[0], self.line[:2], "嗯", "唉", "a"):
            data = dict(self.readings, full=prefix + self.line)
            self.assertFalse(self.check.choose(rv, **data)[1])
            self.assertFalse(self.check.check_lazy_status(rv, full=data["full"]))

    def test_requested_effect_or_pause(self):
        for item in ("Take a breath.", "She hesitates.", "Pause.", "He laughs.",
                     "保留换气", "停顿", "气口", "拟音", "旁白"):
            for idx in (0, 1):
                plan = json.loads(self.args["plan"])
                plan["segments"][idx]["action_provenance"][0]["original_action"] += " " + item
                self.reject(plan=json.dumps(plan), live=json.dumps(plan["segments"][1]))

    def test_no_clean_interval(self):
        for value in (0., .014, float("nan")):
            a = self.base.wave.clone()
            a[..., 6400:8000] = value
            if not value:
                a[..., 3840:11520] = 0
            self.reject(current={"sample_rate": 32000, "waveform": a})
        a = self.base.wave.clone()
        a[..., 9600:] = .1
        self.reject(current={"sample_rate": 32000, "waveform": a})

    def test_extra_sound_and_mapped_instruction(self):
        for k, value in (("header", "Keep the original audio."),
                         ("tail", "Only a ticking clock."), ("reference_mapped_action", "保留换气。")):
            plan = json.loads(self.args["plan"])
            row = plan["segments"][1]
            if k == "reference_mapped_action":
                row["action_provenance"][0][k] = value
            else:
                row["source_metadata"][k] = value + " " + row["source_metadata"][k]
            self.reject(plan=json.dumps(plan), live=json.dumps(row))

    def test_alternate_phrase_and_speed(self):
        wave = self.base.wave.clone()
        wave[..., 3840:4480] = self.base.signal[3840:4480]
        new = segment(1, "今天去公园散步！")
        plan = self.base.plan | dict(segments=[self.base.a, new])
        args = self.args | dict(plan=json.dumps(plan), live=json.dumps(new), delivered_text=new["prompt"],
                                current={"waveform": wave, "sample_rate": 32000})
        rv, *_ = self.probe.inspect_join(**args)
        values = dict.fromkeys(self.check.keys, new["text"])
        values["full"] = "就在" + new["text"]
        self.assertTrue(self.check.choose(rv, **values)[1])
        wave[..., 4480:5280] = self.base.signal[4480:5280]
        rv, *_ = self.probe.inspect_join(**args)
        self.assertFalse(self.check.choose(rv, **values)[1])

    def test_protect_authored_lead_in_at_every_stage(self):
        for instruction in ("先说一个好字，再开始正文。", "先轻声说好，再说台词。", "先说一声好的。",
                            "Say OK first.", "She starts with hello.", "Whisper yes.",
                            "Begin with a quick interjection.", "开头要留一声嗯。"):
            for place in ("original_action", "reference_mapped_action", "prompt",
                          "header", "tail", "delivered_text"):
                plan = json.loads(self.args["plan"])
                row = plan["segments"][1]
                sent = self.args["delivered_text"]
                if place == "delivered_text":
                    sent = instruction + " " + sent
                elif place == "prompt":
                    row["prompt"] = instruction + " " + row["prompt"]
                elif place in ("header", "tail"):
                    row["source_metadata"][place] += " " + instruction
                else:
                    act = row["action_provenance"][0]
                    act[place] = act["original_action"] + " " + instruction
                self.reject(plan=json.dumps(plan), live=json.dumps(row), delivered_text=sent)

    def test_protect_changed_or_missing_final_prompt(self):
        for text in (None, False, "", "No prompt.", self.args["delivered_text"] * 2,
                     self.args["delivered_text"].replace(self.line, "好的" + self.line)):
            self.reject(delivered_text=text)

    def test_requested_lead_in_also_protected_for_short_event(self):
        self.base.wave[..., 1600:3840] = .001
        self.reject(delivered_text="先说好。" + self.args["delivered_text"])

    def test_protect_all_instruction_sources(self):
        for command in ("Take a breath.", "She laughs before the line.", "Pause.",
                        "Keep the original audio.", "She opens with hao before the line.",
                        "She coughs once before the line.", "She begins with hao.",
                        "Clap.", "She makes a grunt."):
            for k in ("prompt", "delivered_text", "original_action", "header",
                      "tail", "reference_mapped_action"):
                plan = json.loads(self.args["plan"])
                r = plan["segments"][1]
                extra = {}
                if k == "delivered_text":
                    extra[k] = command + " " + r["prompt"]
                elif k == "prompt":
                    r[k] = command + " " + r[k]
                elif k in ("header", "tail"):
                    r["source_metadata"][k] = command + " " + r["source_metadata"][k]
                else:
                    a = r["action_provenance"][0]
                    a[k] = command + " " + a["original_action"]
                self.reject(plan=json.dumps(plan), live=json.dumps(r), **extra)
            mid = self.base.b["prompt"].replace("<d>", command + " <d>")
            self.reject(delivered_text=mid)
        for command in ("Unrecognized directive.", "Keep this.", "First hao."):
            self.reject(delivered_text=command + " " + self.base.b["prompt"])
            self.reject(delivered_text=self.base.b["prompt"] + " " + command)

    def test_plan_matches_delivered_instruction_order(self):
        for item in ("Do not remove the initial sound.", "Preserve all original audio.",
                     "Keep all original audio.", "Leave the original audio unchanged.",
                     "Keep the initial hao intact.", "Keep the opening hao.",
                     "Never discard the greeting."):
            plan = json.loads(self.args["plan"])
            r = plan["segments"][1]
            sent = r["prompt"].replace("<d>", item + " <d>")
            self.reject(delivered_text=sent)
            r["prompt"] = sent
            self.reject(plan=json.dumps(plan), live=json.dumps(r), delivered_text=sent)
        for unknown in ("Orange instruction.", "Custom text.", "ZZZ."):
            sent = self.args["delivered_text"].replace("<d>", unknown + " <d>")
            self.reject(delivered_text=sent)
        self.assertTrue(join._same_script(self.args["delivered_text"],
                                         self.args["delivered_text"],
                                         self.base.b["action_provenance"][0]["raw_dialogue"]))


class PrefixLocalReviewTests(unittest.TestCase):
    def setUp(self):
        case = IsolatedPrefixTests()
        case.setUp()
        self.args = case.args | dict(local_text_review=True)
        self.probe, self.review = case.probe, case.check
        self.line, self.readings = case.line, case.readings

    @staticmethod
    def result(text):
        return dict(text=text, segments=[dict(text=text, temperature=0,
                    avg_logprob=-0.15, compression_ratio=1.0, no_speech_prob=0.02)])

    def test_one_load_preserves_four_checks_and_wired_result(self):
        original = self.args["current"]["waveform"].clone()
        for prefix in ("很", "这样"):
            readings = self.readings | dict(full=prefix + self.line)
            wired, *_ = self.probe.inspect_join(**dict(self.args, local_text_review=False))
            baseline, ok = self.review.choose(wired, **readings)
            self.assertIs(ok, True)
            rv, clips, model = LocalReviewTests.run_mock(
                self, [self.result(readings[k]) for k in self.review.keys])
            self.assertEqual(4, model.transcribe.call_count)
            self.assertEqual(self.review.check_lazy_status(rv), [])
            audio, applied = self.review.choose(rv)
            self.assertIs(applied, True)
            self.assertIs(audio, clips[-1])
            self.assertTrue(audio["waveform"].equal(baseline["waveform"]))
            self.assertTrue(original.equal(self.args["current"]["waveform"]))

    def test_fail_back_to_wired_on_any_uncertainty(self):
        for i, key in enumerate(self.review.keys):
            good = self.result(self.readings[key])
            alternate = self.line if i == 0 else "很" + self.line
            bad_values = [self.result(alternate), self.result("额外内容"),
                          dict(good, segments=[]), dict(good, segments=good["segments"] * 2),
                          self.result(None), {},
                          dict(good, segments=[dict(good["segments"][0], temperature=1)]),
                          dict(good, segments=[dict(good["segments"][0], avg_logprob=-5)]),
                          RuntimeError("unavailable")]
            if not i:
                bad_values.append(dict(good, text="这样" + self.line))
            for bad in bad_values:
                replies = [self.result(self.readings[k]) for k in self.review.keys]
                replies[i] = bad
                rv, clips, model = LocalReviewTests.run_mock(self, replies)
                self.assertEqual(i + 1, model.transcribe.call_count)
                self.assertEqual(self.review.check_lazy_status(rv), ["full"])
                self.assertIs(self.review.choose(rv)[0], self.args["current"])
                self.assertIs(self.review.choose(rv, **self.readings)[0], clips[-1])

    def test_only_load_for_authorized_prefix(self):
        with patch.object(join, "_local_medium") as load:
            for key in ("review_isolated_prefix", "local_text_review", "protect_long_onset"):
                for value in (False, None, 1, "true"):
                    self.probe.inspect_join(**(self.args | {key: value}))
            for cue in ("保留换气。", "Keep the initial sound.", "Pause."):
                rv, *_ = self.probe.inspect_join(**dict(
                    self.args, delivered_text=cue + " " + self.args["delivered_text"]))
                self.assertIs(self.review.choose(rv, **self.readings)[0], self.args["current"])
            load.assert_not_called()

    def test_checkpoint_missing(self):
        with patch.dict(sys.modules, {"folder_paths": types.SimpleNamespace()}), \
                patch.object(join, "_local_medium", return_value=None) as loader:
            rv, *_ = self.probe.inspect_join(**self.args)
            loader.assert_called_once()
        self.assertEqual(self.review.check_lazy_status(rv), ["full"])
        self.assertIs(self.review.choose(rv)[1], False)


class OnsetWindowTests(unittest.TestCase):
    def setUp(self):
        case = PrefixLocalReviewTests()
        case.setUp()
        self.probe, self.review = case.probe, case.review
        self.line = case.line
        self.args = case.args | dict(verify_onset_context=True)
        self.reply = case.result
        self.clean = self.reply(self.line)
        self.more = self.reply("很" + self.line)
        self.sequence = [self.clean, self.more, self.more] + [self.clean] * 5

    def run_reads(self, replies):
        return LocalReviewTests.run_mock(self, replies)

    def check_unchanged(self, replies):
        rv, clips, model = self.run_reads(replies)
        self.assertEqual(self.review.check_lazy_status(rv), ["full"])
        audio, applied = self.review.choose(rv, full=self.line)
        self.assertIs(applied, False)
        self.assertIs(audio, self.args["current"])
        return model.transcribe.call_count

    def test_offsets_are_verification_only(self):
        original = self.args["current"]["waveform"].clone()
        rv, clips, model = self.run_reads(self.sequence)
        audio, applied = self.review.choose(rv)
        self.assertTrue(applied)
        self.assertEqual(model.transcribe.call_count, 8)
        self.assertEqual(self.review.check_lazy_status(rv), [])
        self.assertIs(audio, clips[-1])
        self.assertTrue(torch.equal(self.args["current"]["waveform"], original))
        w = audio["waveform"]
        self.assertEqual(w.shape, original.shape)
        self.assertTrue(torch.equal(w[..., 5760:], original[..., 5760:]))
        self.assertLess(w[..., 640:3840].abs().max().item(), .002)

    def test_opt_in_and_unambiguous_old_path(self):
        optional = self.probe.INPUT_TYPES()["optional"]
        self.assertEqual(list(optional)[-4:], ["verify_onset_context", "prefer_cuda_review", "shape_join_release", "verify_scoped_framing"])
        self.assertEqual(optional["verify_onset_context"], ("BOOLEAN", {"default": False}))
        rv, _, model = self.run_reads([self.more] + [self.clean] * 3)
        self.assertEqual(model.transcribe.call_count, 4)
        self.assertTrue(self.review.choose(rv)[1])
        for flag in (False, 1, None, "true"):
            self.args["verify_onset_context"] = flag
            self.assertEqual(self.check_unchanged([self.clean]), 1)

    def test_independent_windows_and_corrected_audio_must_agree(self):
        for j in range(8):
            for bad in (self.reply("走" + self.line), self.reply("啊" + self.line),
                        self.reply(self.line[:1] + self.line), self.reply("不确定"),
                        dict(self.clean, segments=[]), dict(self.clean, text=None),
                        dict(self.clean, segments=[dict(self.clean["segments"][0],
                             no_speech_prob=float("nan"))]), RuntimeError("failed")):
                if j == 0 and bad == self.reply("走" + self.line):
                    continue
                reads = self.sequence.copy()
                reads[j] = bad
                self.check_unchanged(reads)
        for j in (1, 2):
            reads = self.sequence.copy()
            reads[j] = self.clean
            self.assertEqual(self.check_unchanged(reads), j + 1)
        for j in (3, 4, 5, 6, 7):
            reads = self.sequence.copy()
            reads[j] = self.more
            self.assertEqual(self.check_unchanged(reads), j + 1)

    def test_no_processing_protected_lines(self):
        with patch.object(join, "_local_medium") as load:
            for k in ("mixed", "narration", "visual", "special"):
                rv, *_ = self.probe.inspect_join(**(self.args | {k: True}))
                self.assertIs(self.review.choose(rv)[0], self.args["current"])
            for cue in ("Keep the opening sound.", "停顿，换气。", "Pause.", "She coughs."):
                args = self.args | dict(delivered_text=cue + " " + self.args["delivered_text"])
                rv, *_ = self.probe.inspect_join(**args)
                self.assertIs(self.review.choose(rv)[0], self.args["current"])
            load.assert_not_called()

    def test_contexts_use_only_quiet_tail_and_silence_for_review(self):
        model = Mock()
        model.transcribe.side_effect = self.sequence
        sf = types.SimpleNamespace(write=Mock())
        deps = {"folder_paths": types.SimpleNamespace(get_temp_directory=lambda: "."),
                "soundfile": sf}
        prev = self.args["previous"]["waveform"]
        prev[..., -1280:] = .001
        with patch.dict(sys.modules, deps), patch.object(join, "_local_medium", return_value=model):
            rv, *clips = self.probe.inspect_join(**self.args)
        self.assertTrue(self.review.choose(rv)[1])
        writes = [c.args[1] for c in sf.write.call_args_list]
        for n, offset in ((0, 1), (5, 6)):
            self.assertTrue((writes[offset][:1280] == .001).all())
            self.assertFalse(writes[offset+1][:16000].any())
            self.assertTrue((writes[offset][1280:] == writes[n]).all())
            self.assertTrue((writes[offset+1][16000:] == writes[n]).all())
        self.assertTrue(torch.all(prev[..., -1280:] == .001))

    def test_tail_transient_or_inconsistent_local_readings(self):
        p = self.args["previous"]["waveform"]
        p[..., -20] = .02
        self.assertEqual(self.check_unchanged([self.clean]), 1)
        p.zero_()
        for j in range(8):
            for k, v in (("no_speech_prob", .5), ("avg_logprob", -.61),
                         ("compression_ratio", 2.1), ("temperature", .1),
                         ("text", "意外" + self.line)):
                replies = self.sequence.copy()
                value = replies[j]
                replies[j] = dict(value, segments=[dict(value["segments"][0], **{k: v})])
                self.assertEqual(self.check_unchanged(replies), j + 1)

    def test_no_extra_passes_on_regular_short_transient(self):
        case = LocalReviewTests()
        case.setUp()
        case.args["verify_onset_context"] = True
        rv, clips, model = case.run_mock([case.good] * 4)
        self.assertEqual(model.transcribe.call_count, 4)
        self.assertTrue(case.review.choose(rv)[1])


class ReviewDeviceTests(unittest.TestCase):
    def setUp(self):
        self.base = PrefixLocalReviewTests()
        self.base.setUp()
        self.args = self.base.args | dict(prefer_cuda_review=True, verify_onset_context=True)
        self.probe = self.base.probe
        self.review = self.base.review

    def test_only_initialized_full_precision_device_with_headroom(self):
        def target(free, total=16 << 30, initialized=True, cast=False, precision="highest", tf=False,
                   cudnn_tf=False, conv="ieee", mm="ieee", missing=False):
            with patch.object(torch.cuda, "is_initialized", return_value=initialized), \
                    patch.object(torch.cuda, "current_device", return_value=2), \
                    patch.object(torch.cuda, "mem_get_info", return_value=(free, total)) as query, \
                    patch.object(torch, "is_autocast_enabled", return_value=cast), \
                    patch.object(torch, "get_float32_matmul_precision", return_value=precision):
                # Do not modify process-wide precision settings, even in tests.
                backend = Mock()
                backend.cuda.matmul.allow_tf32 = tf
                backend.cuda.matmul.fp32_precision = mm
                backend.cudnn.allow_tf32 = cudnn_tf
                backend.cudnn.conv.fp32_precision = conv
                if missing:
                    del backend.cudnn.allow_tf32
                with patch.object(torch, "backends", backend):
                    picked = join._review_device()
                if query.called:
                    query.assert_called_once_with(2)
                if not initialized:
                    query.assert_not_called()
                return picked
        edge = 13 << 29
        self.assertEqual(target(edge), torch.device("cuda", 2))
        self.assertIsNone(target(edge-1))
        self.assertIsNone(target(edge, total=edge-1))
        for kwargs in (dict(initialized=False), dict(cast=True), dict(tf=True),
                       dict(precision="high"), dict(precision="medium"),
                       dict(cudnn_tf=True), dict(cudnn_tf=None), dict(cudnn_tf=0),
                       dict(tf=0), dict(tf=None), dict(conv="tf32"), dict(conv=None),
                       dict(mm="tf32"), dict(mm="none"), dict(mm=None), dict(missing=True)):
            self.assertIsNone(target(edge, **kwargs))

    def test_default_and_other_modes_do_not_query_device(self):
        ports = self.probe.INPUT_TYPES()["optional"]
        self.assertEqual(ports["prefer_cuda_review"], ("BOOLEAN", {"default": False}))
        with patch.object(join, "_review_device") as device, \
                patch.object(join, "_local_medium", return_value=None):
            for flag in (False, None, 0, 1, "true"):
                self.probe.inspect_join(**dict(self.args, prefer_cuda_review=flag))
            for field in ("enabled", "local_text_review", "protect_long_onset"):
                self.probe.inspect_join(**(self.args | {field: False}))
            for field in ("mixed", "narration", "visual", "special"):
                self.probe.inspect_join(**(self.args | {field: True}))
            device.assert_not_called()

    def run_review(self, device, fail=None, disagreement=False, flag=True):
        model = Mock()
        model.to.return_value = model
        if fail:
            model.to.side_effect = fail
        clean = self.base.result(self.base.line)
        extra = self.base.result(self.base.readings["full"])
        model.transcribe.side_effect = [clean, extra, clean if disagreement else extra] + [clean]*5
        deps = {"folder_paths": types.SimpleNamespace(get_temp_directory=lambda: "."),
                "soundfile": types.SimpleNamespace(write=Mock())}
        with patch.dict(sys.modules, deps), patch.object(join, "_local_medium", return_value=model), \
                patch.object(join, "_review_device", return_value=device) as select:
            rv, *clips = self.probe.inspect_join(**dict(self.args, prefer_cuda_review=flag))
        if flag is True:
            select.assert_called_once()
        else:
            select.assert_not_called()
        return rv, clips, model

    def test_eight_checks_and_same_candidate_on_both_devices(self):
        cuda = torch.device("cuda", 1)
        for device, flag in ((cuda, True), (None, True), (cuda, 1), (cuda, "true")):
            rv, clips, model = self.run_review(device, flag=flag)
            self.assertEqual(model.transcribe.call_count, 8)
            self.assertTrue(all(c.kwargs["fp16"] is False for c in model.transcribe.call_args_list))
            if device is not None and flag is True:
                model.to.assert_called_once_with(device)
            else:
                model.to.assert_not_called()
            self.assertTrue(self.review.choose(rv)[1])
            self.assertIs(self.review.choose(rv)[0], clips[-1])

    def test_transfer_failure_and_disagreement_request_existing_review(self):
        for fail in (RuntimeError("out of memory"), None):
            rv, _, model = self.run_review(torch.device("cuda", 1), fail=fail, disagreement=True)
            self.assertEqual(model.transcribe.call_count, 0 if fail else 3)
            self.assertEqual(self.review.check_lazy_status(rv), ["full"])
            self.assertFalse(self.review.choose(rv)[1])
            self.assertIs(self.review.choose(rv)[0], self.args["current"])

    def test_unknown_precision_and_query_errors_use_cpu(self):
        with patch.object(torch.cuda, "is_initialized", return_value=True), \
                patch.object(torch, "is_autocast_enabled", return_value=False), \
                patch.object(torch, "get_float32_matmul_precision", return_value="highest"):
            backend = types.SimpleNamespace(
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                cudnn=types.SimpleNamespace(allow_tf32=False))
            with patch.object(torch, "backends", backend), \
                    patch.object(torch.cuda, "current_device", return_value=0), \
                    patch.object(torch.cuda, "mem_get_info") as query:
                query.return_value = (7 << 30, 16 << 30)
                self.assertEqual(join._review_device(), torch.device("cuda", 0))
                for exc in (RuntimeError, OSError, AssertionError):
                    query.side_effect = exc("no device information")
                    self.assertIsNone(join._review_device())
                del backend.cudnn
                query.reset_mock()
                self.assertIsNone(join._review_device())
                query.assert_not_called()

    def test_only_legacy_or_complete_ieee_pair_can_query_memory(self):
        absent = object()
        modes = (absent, None, "none", "tf32", "ieee", False)
        ns = types.SimpleNamespace
        with patch.object(torch.cuda, "is_initialized", return_value=True), \
                patch.object(torch, "is_autocast_enabled", return_value=False), \
                patch.object(torch, "get_float32_matmul_precision", return_value="highest"), \
                patch.object(torch.cuda, "current_device", return_value=1), \
                patch.object(torch.cuda, "mem_get_info", return_value=(13 << 29, 16 << 30)) as query:
            for mm in modes:
                for conv in modes:
                    matmul = ns(allow_tf32=False)
                    cudnn = ns(allow_tf32=False)
                    if mm is not absent:
                        matmul.fp32_precision = mm
                    if conv is not absent:
                        cudnn.conv = ns(fp32_precision=conv)
                    backend = ns(cuda=ns(matmul=matmul), cudnn=cudnn)
                    with patch.object(torch, "backends", backend), self.subTest(mm=mm, conv=conv):
                        query.reset_mock()
                        if (mm is conv is absent) or (mm == conv == "ieee"):
                            self.assertEqual(join._review_device(), torch.device("cuda", 1))
                            query.assert_called_once_with(1)
                        else:
                            self.assertIsNone(join._review_device())
                            query.assert_not_called()
                        if conv is absent:
                            cudnn.conv = ns()
                            self.assertIsNone(join._review_device())

class ShortReleaseTests(unittest.TestCase):
    def setUp(self):
        self.base = JoinTests()
        self.base.setUp()
        self.wave = self.base.wave
        self.wave.zero_()
        self.wave[..., 640:2240] = self.base.signal[640:2240]
        self.wave[..., 20800:] = self.base.signal[20800:]
        self.end, self.hi = 2240, 4320
        self.kw = self.base.args() | dict(
            protect_long_onset=True, review_isolated_prefix=True,
            delivered_text=self.base.b["prompt"])
        self.probe = self.base.probe
        self.review = self.base.review
        self.texts = dict.fromkeys(self.review.keys, self.base.b["text"])
        g = torch.Generator().manual_seed(44)
        noise = torch.rand((1, 2, 32000), generator=g)*2-1
        self.wave[..., 2240:3360] = noise[..., 2240:3360]*.0065
        self.wave[..., 3360:4320] = noise[..., 3360:4320]*.003
        self.wave[..., 4320:18000] = noise[..., 4320:18000]*.0015

    def pair(self, **updates):
        kw = self.kw | updates
        return self.probe.inspect_join(**kw), self.probe.inspect_join(**kw, shape_join_release=True)

    def test_release_only_monotone_per_sample_and_strict_review(self):
        self.assertEqual(self.probe.INPUT_TYPES()["optional"]["shape_join_release"],
                         ("BOOLEAN", {"default": False}))
        original = self.wave.clone()
        old, new = self.pair()
        for a, b in zip(old[1:4], new[1:4]):
            self.assertTrue(torch.equal(a["waveform"], b["waveform"]))
        chosen, ok = self.review.choose(new[0], **self.texts)
        self.assertTrue(ok)
        x, y = old[-1]["waveform"], chosen["waveform"]
        self.assertFalse(torch.equal(x, y))
        self.assertTrue(torch.equal(self.wave, original))
        self.assertTrue(torch.equal(x[..., :self.end+1], y[..., :self.end+1]))
        self.assertTrue(torch.equal(x[..., self.hi-1:], y[..., self.hi-1:]))
        self.assertTrue(torch.all(y.abs() <= x.abs()))
        gain = y[..., self.end:self.hi]/original[..., self.end:self.hi]
        self.assertTrue(torch.all(torch.diff(gain) >= -1e-7))
        self.assertTrue(torch.allclose(gain[:,0], gain[:,1]))
        self.assertGreater(float(gain.min()), .01)
        for key in self.review.keys:
            for value in (None, "另一句话。"):
                got, used = self.review.choose(new[0], **(self.texts | {key: value}))
                self.assertFalse(used)
                self.assertIs(got, self.kw["current"])

    def test_no_transfer_of_tones_or_background_to_join(self):
        import math

        baseline = self.pair()[1][-1]["waveform"].clone()
        saved = self.wave.clone()
        for n in (160, 320, 640, 960, 1280):
            a = torch.arange(n, dtype=torch.float64)/32000
            signals = (.0002*sum(torch.sin(2*math.pi*k*200*a) for k in range(1,6)),
                       .00055*torch.sin(2*math.pi*(300*a+16000*a*a)),
                       .0005*torch.sin(2*math.pi*1000*a))
            for x in signals:
                for scale in (0, .05, .2, 1):
                    self.wave.copy_(saved)
                    self.wave[..., 10080:10080+n] *= scale
                    self.wave[..., 10080:10080+n] += x
                    old, new = self.pair()
                    y, used = self.review.choose(new[0], **self.texts)
                    self.assertTrue(used)
                    self.assertTrue(torch.equal(y["waveform"][..., :self.hi],
                                                baseline[..., :self.hi]))
                    self.assertTrue(torch.equal(y["waveform"][..., self.hi:],
                                                self.wave[..., self.hi:]))

    def test_early_phrase_silence_impulses_and_channel_conflicts(self):
        saved = self.wave.clone()
        for mode in ("silence", "later", "early", "pulse", "rising", "channel", "flat"):
            self.wave.copy_(saved)
            if mode == "silence":
                self.wave[..., self.hi:18000] = 0
            elif mode == "later":
                self.wave[..., 20800:] = 0
            elif mode == "early":
                self.wave[..., 8000:9600] = self.base.signal[8000:9600]
            elif mode == "pulse":
                self.wave[..., 3450] = .022
            elif mode == "rising":
                self.wave[..., 3900:4200] *= 3
            elif mode == "channel":
                self.wave[:, 0, 3360:4320] *= .1
            elif mode == "flat":
                self.wave[..., 2240:3360] *= .45
            old, new = self.pair()
            self.assertTrue(torch.equal(old[-1]["waveform"], new[-1]["waveform"]), mode)

    def test_opt_in_and_instruction_protection(self):
        old = self.probe.inspect_join(**self.kw)[-1]["waveform"]
        for flag in (1, 0, None, "true", False):
            out = self.probe.inspect_join(**self.kw, shape_join_release=flag)
            self.assertTrue(torch.equal(old, out[-1]["waveform"]))
        for key in ("protect_long_onset", "review_isolated_prefix", "enabled"):
            for flag in (False, 1, "true"):
                a, b = self.pair(**{key:flag})
                self.assertTrue(torch.equal(a[-1]["waveform"], b[-1]["waveform"]))
        for key in ("mixed", "special", "narration", "visual"):
            self.assertIs(self.pair(**{key:True})[1][-1], self.kw["current"])
        for extra in ("Take a breath.", "Keep the original audio.", "先说好。"):
            self.assertIs(self.pair(delivered_text=extra+self.kw["delivered_text"])[1][-1],
                          self.kw["current"])
        self.wave[..., 640:3840] = self.base.signal[640:3840]
        self.wave[..., 3840:12800] = .001
        self.wave[..., 12800:] = self.base.signal[12800:]
        with patch.object(join, "_join_release_power", side_effect=AssertionError):
            a, b = self.pair()
        self.assertIsInstance(b[0], join._PrefixReview)
        self.assertTrue(torch.equal(a[-1]["waveform"], b[-1]["waveform"]))

class FramingProjectionTests(unittest.TestCase):
    def setUp(self):
        self.base = JoinTests()
        self.base.setUp()
        self.base.wave[..., 2240:3840] = 0
        self.kept = "A portrait study. The speaking shots stay frontal."
        self.suffix = ", while the final scenes show a wide view and a still portrait"
        self.title = "subject_definitions:\n<Subject 1> is the presenter. Voice timbre only."
        self.text = self.base.b["action_provenance"][0]["raw_dialogue"]

    def sample(self, *, extra="", on=True, kept=None, removed=None):
        kept = kept or self.kept
        full = kept[:-1] + (removed or self.suffix) + "."
        body = ("\nretention_analysis:\nOnly the product.\ndetailed_description:\n"
                "[Shot 1]\n<Subject 1> (S1) speaks softly: " + self.text +
                "\nnon_diegetic_music:\nNone.")
        start = self.title + "\nsummary:\n"
        self.base.b["source_metadata"]["header"] = start + full
        self.base.b["prompt"] = start + full + body
        return self.base.args() | dict(
            review_isolated_prefix=True, protect_long_onset=True,
            verify_scoped_framing=on, delivered_text=start + kept + extra + body)

    def unchanged(self, args):
        review, *clips = self.base.probe.inspect_join(**args)
        self.assertFalse(self.base.review.check_lazy_status(review))
        self.assertTrue(all(x is args["current"] for x in clips))

    def test_opt_in(self):
        ports = self.base.probe.INPUT_TYPES()["optional"]
        self.assertEqual(ports["verify_scoped_framing"], ("BOOLEAN", {"default": False}))
        args = self.sample()
        args.pop("verify_scoped_framing")
        self.unchanged(args)
        for flag in (False, None, 0, 1, "true", []):
            self.unchanged(self.sample(on=flag))

    def test_only_reaches_review(self):
        for suffix in (self.suffix, "; the ending views include a side view",
                       ", and the closing shots move to a garden angle before a brief close-up"):
            args = self.sample(removed=suffix)
            r, *_ = self.base.probe.inspect_join(**args)
            self.assertTrue(self.base.review.check_lazy_status(r))
            reads = dict.fromkeys(self.base.review.keys, self.base.b["text"])
            self.assertTrue(self.base.review.choose(r, **reads)[1])
            for k in reads:
                v, ok = self.base.review.choose(r, **(reads | {k: "完全不同"}))
                self.assertFalse(ok)
                self.assertIs(v, args["current"])

    def test_unrecognized_direction(self):
        for cue in (" Keep the first syllable.", " Then he sighs.", " Wait.",
                    " A bell rings.", "\n[Shot 2]", " 请保留原声。", " <Audio 2>",
                    " and a singer", " and another line", " in silence"):
            self.unchanged(self.sample(removed=self.suffix+cue))
            self.unchanged(self.sample(extra=cue))
        for head in ("He may sing.", "Do not omit a word.", "A series of wide shots."):
            self.unchanged(self.sample(kept=head))

    def test_cross_source(self):
        for edit in ("plan", "live", "both"):
            args = self.sample()
            for k in ("plan", "live"):
                if edit not in ("both", k):
                    continue
                data = json.loads(args[k])
                row = data if k == "live" else data["segments"][1]
                row["source_metadata"]["header"] = self.title
                args[k] = json.dumps(data)
            self.unchanged(args)
        for before, after in (("[Shot 1]", "[Shot 2]"), ("summary:", "summary:\nsummary:"),
                              ("speaks softly", "speaks now"), ("<Subject 1>", "<Subject 2>"),
                              ("Only the product.", "Wait before speaking.")):
            args = self.sample()
            args["delivered_text"] = args["delivered_text"].replace(before, after)
            self.unchanged(args)

    def test_summary_scope_and_sound(self):
        for cue in ("The current shot is the final shot.", "The ending views start with this shot.",
                    "The final scenes include this speaking shot.", "Let the opening breath remain audible.",
                    "The first sound is a short chime.", "Preserve the opening gasp.",
                    "A flute note precedes each line.", "He sighs before every sentence.",
                    "Start with a whispered word.", "A bell rings.", "A new instruction.",
                    "A note.", "Keep the pause.", "先轻声说好。"):
            self.unchanged(self.sample(kept=cue + " The speaking shots stay frontal."))
            args = self.sample()
            for where in ("header", "prompt"):
                altered = args.copy()
                for k in ("plan", "live"):
                    data = json.loads(args[k])
                    row = data if k == "live" else data["segments"][1]
                    target = row["source_metadata"] if where == "header" else row
                    target[where] = target[where].replace("summary:\n", "summary:\n"+cue+"\n")
                    altered[k] = json.dumps(data)
                if where == "prompt":
                    altered["delivered_text"] = args["delivered_text"].replace(
                        "summary:\n", "summary:\n"+cue+"\n")
                self.unchanged(altered)

    def test_general_visual_language(self):
        for head in ("A portrait study.", "One man in a brown jacket at a desk.",
                     "An outdoor terrace with a garden. Framing stays medium close;"):
            a = self.sample(kept=head+" The dialogue scenes are direct-address pieces.")
            if "Framing stays" in head:
                # The current shot has no scale with which to check this claim.
                self.unchanged(a)
                continue
            r, *_ = self.base.probe.inspect_join(**a)
            self.assertTrue(self.base.review.check_lazy_status(r))

    def test_directives_outside_the_synopsis(self):
        for cue in ("A flute note precedes each line.", "The current shot is the final shot.",
                    "The final scenes include this speaking shot.", "A horn sounds.",
                    "She holds a long A-flat as the line begins.",
                    "Her fixed speaking source is (S2), with voice identity referenced by <Audio 2>.",
                    "This shot is a back view.", "A back view throughout.", "All shots are wide shots.",
                    "A soft A-flat as the line begins.", "A single shot as the line begins.",
                    "All scenes must begin with a chime.", "Unknown cue.", "钟声。"):
            for where in ("retention", "header", "duplicate", "action", "tail"):
                def change(text):
                    if where == "retention":
                        return text.replace("Only the product.", cue)
                    if where == "header":
                        return text.replace("summary:", cue+"\nsummary:")
                    if where == "duplicate":
                        frame = "Medium shot. " + cue + "\n"
                        added = "One continuous shot, already established from the first frame. "
                        return text.replace("summary:\n", "summary:\n"+added+frame).replace(
                            "[Shot 1]\n", "[Shot 1]\n"+frame)
                    return text

                args = self.sample()
                for k in ("plan", "live"):
                    data = json.loads(args[k])
                    row = data if k == "live" else data["segments"][1]
                    row["prompt"] = change(row["prompt"])
                    meta = row["source_metadata"]
                    if where == "header":
                        meta["header"] = change(meta["header"])
                    if where == "action":
                        row["action_provenance"][0]["original_action"] += " "+cue
                    if where == "tail":
                        meta["tail"] = cue+" "+meta["tail"]
                    args[k] = json.dumps(data)
                args["delivered_text"] = change(args["delivered_text"])
                with self.subTest(cue=cue, where=where):
                    self.unchanged(args)

    def test_typed_speaker_and_block(self):
        for key in ("voice", "source_block"):
            for value in (True, 1.0, "1", None, False):
                args = self.sample()
                live = json.loads(args["live"])
                live["speaker_units"][0][key] = value
                args["live"] = json.dumps(live)
                self.unchanged(args)

    def test_camera_direction(self):
        for cue in ("The camera stays behind the presenter throughout.",
                    "Only the presenter from behind.", "Medium shot from behind the presenter.",
                    "Medium shot from the side.", "Medium shot from the back."):
            self.unchanged(self.sample(kept=cue + " The speaking shots stay frontal."))
            for key in ("Only the product.", "[Shot 1]\n"):
                args = self.sample()

                def apply(text):
                    return text.replace(key, (key if key.startswith("[") else "") + cue + "\n")

                for k in ("plan", "live"):
                    data = json.loads(args[k])
                    row = data if k == "live" else data["segments"][1]
                    row["prompt"] = apply(row["prompt"])
                    args[k] = json.dumps(data)
                args["delivered_text"] = apply(args["delivered_text"])
                self.unchanged(args)

    def test_positive_camera_clauses(self):
        for pose in ("frontal view", "frontal", "facing the camera", "front-facing view",
                     "no frontal view", "never frontal", "without a frontal view",
                     "no longer frontal", "frontal at first", "not frontal", "non-frontal"):
            for camera in ("fixed camera", "static camera", "no fixed camera",
                           "never static camera", "no longer a fixed camera"):
                args = self.sample()
                cue = f"Medium shot, {pose}, {camera}."

                def insert(text):
                    return text.replace("[Shot 1]\n", "[Shot 1]\n"+cue+"\n")

                for k in ("plan", "live"):
                    data = json.loads(args[k])
                    row = data if k == "live" else data["segments"][1]
                    row["prompt"] = insert(row["prompt"])
                    args[k] = json.dumps(data)
                args["delivered_text"] = insert(args["delivered_text"])
                if (pose in ("frontal view", "frontal", "facing the camera", "front-facing view")
                        and camera in ("fixed camera", "static camera")):
                    review, *_ = self.base.probe.inspect_join(**args)
                    self.assertTrue(self.base.review.check_lazy_status(review), cue)
                else:
                    self.unchanged(args)

    def test_global_camera_scope(self):
        for cue in ("A wide view throughout.", "A handheld camera throughout.",
                    "The camera stays on the product throughout.", "A fixed camera throughout.",
                    "A woman appears throughout in a wide view.", "A close view.",
                    "Framing stays mostly medium close with fixed camera and slow push-ins.",
                    "A portrait study."):
            args = self.sample(kept=cue+" The speaking shots stay frontal.")

            def insert(text):
                return text.replace("[Shot 1]\n", "[Shot 1]\nMedium shot, frontal view, fixed camera.\n")

            for k in ("plan", "live"):
                data = json.loads(args[k])
                row = data if k == "live" else data["segments"][1]
                row["prompt"] = insert(row["prompt"])
                args[k] = json.dumps(data)
            args["delivered_text"] = insert(args["delivered_text"])
            if cue == "A portrait study.":
                review, *_ = self.base.probe.inspect_join(**args)
                self.assertTrue(self.base.review.check_lazy_status(review))
            else:
                self.unchanged(args)

    def test_single_consistent_camera_across_projections(self):
        good = "Medium shot, frontal view, fixed camera with a slow push-in."
        other = "Close-up shot, frontal view, locked camera."
        for preferred in (True, False):
            for sep in (" ", "\n", "\n\n"):
                for lines in ((good, other), (other, good), (good, good), (good,)):
                    for source in ("", "original_action", "reference_mapped_action"):
                        kept = "A portrait study. "
                        if preferred:
                            kept += "Framing stays mostly medium with fixed camera and slow push-ins. "
                        args = self.sample(kept=kept+"The speaking shots stay frontal.")

                        def insert(text):
                            return text.replace("[Shot 1]\n", "[Shot 1]\n"+sep.join(lines)+"\n")

                        for key in ("plan", "live"):
                            data = json.loads(args[key])
                            row = data if key == "live" else data["segments"][1]
                            row["prompt"] = insert(row["prompt"])
                            if source:
                                row["action_provenance"][0][source] = other+" The subject speaks."
                            args[key] = json.dumps(data)
                        args["delivered_text"] = insert(args["delivered_text"])
                        if len(lines) == 1 and not source:
                            review, *_ = self.base.probe.inspect_join(**args)
                            self.assertTrue(self.base.review.check_lazy_status(review))
                        else:
                            self.unchanged(args)
