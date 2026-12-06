import json
from types import SimpleNamespace
import unittest

from yunlu_nodes.drama_exchange import NODE_CLASS_MAPPINGS
from yunlu_nodes.drama_exchange.terminal_speech_policy import (
    PPCTerminalSpeechPolicy,
    PPCNativeTailAllocation,
)


class VerifiedFinalCutReasonTest(unittest.TestCase):
    def test_paired_boundary_proposal_needs_exact_post_cut_transcripts(self):
        import torch

        proposer = NODE_CLASS_MAPPINGS["PPCSpeechBoundaryProposal"]()
        guard = NODE_CLASS_MAPPINGS["PPCVerifySpeechBoundary"]()
        source = "[Shot 1]\n<d>看看我</d>\nCut on the final syllable."
        primary = {"text": "哎看看我嗯", "timestamp": [[40, 360], [390, 550], [580, 685], [710, 9700], [9800, 10700]]}
        secondary = dict(primary, timestamp=[[150, 440], [700, 850], [900, 950], [970, 9850], [10300, 10640]])
        images = SimpleNamespace(shape=(266,))
        audio = {"waveform": torch.zeros(1, 2, 354304), "sample_rate": 32000}

        def run(script=source, first=primary, second=secondary, actual=audio, automatic=True):
            return proposer.evaluate(script, json.dumps(first), json.dumps(second), actual, images, 20, automatic)

        proposed, start, frames, expected = run()
        self.assertTrue(proposed)
        self.assertEqual((start, frames, expected), (20, 229, "看看我"))
        pcm = audio["waveform"][..., round(start * 32000 / 24):round((start + frames) * 32000 / 24)]
        cropped = {"waveform": pcm, "sample_rate": 32000}
        exact = json.dumps({"text": expected, "timestamp": [[80, 120], [130, 170], [190, 8000]]})
        for first, second, count, ok in ((exact, exact, frames, True),
                                         (exact, json.dumps(primary), frames, False),
                                         (exact, exact, frames + 1, False)):
            self.assertEqual(guard.verify(proposed, expected, first, second, cropped,
                                          SimpleNamespace(shape=(frames,)), count), (ok,))
        self.assertFalse(run(automatic=False)[0])
        self.assertFalse(run(script="<d>看看我</d>")[0])
        self.assertFalse(run(second=dict(secondary, text="哎看见我嗯"))[0])
        loud = dict(audio, waveform=audio["waveform"].clone())
        loud["waveform"][0, 0, round(20 * 32000 / 24)] = 0.1
        self.assertFalse(run(actual=loud)[0])

    def test_detail_is_opt_in_and_preserves_delivery_and_timing(self):
        node = NODE_CLASS_MAPPINGS["PPCVerifiedFinalCut"]()
        frames = SimpleNamespace(shape=(60,))
        audio = {"waveform": SimpleNamespace(shape=(80000,)), "sample_rate": 32000}
        self.assertFalse(node.INPUT_TYPES()["optional"]["detailed_reason"][1]["default"])
        self.assertEqual(node.RETURN_NAMES, ("delivery_ready", "cut_frame", "reason"))

        def evaluate(script, text, timestamps, *, detail=False):
            return node.evaluate(script, json.dumps({"text": text, "timestamp": timestamps}),
                                 audio, frames, 24, 0.5, 0, detailed_reason=detail)

        script = "握紧雨伞。\n小心台阶。"
        stamps = [[0, 300], [350, 500]]
        for expected, heard, reason in (
            (script, "握好雨伞。小心台阶。", "transcript differs at line 1; final line matches"),
            ("aa\nab", "aaxab", "transcript differs at line 1; final line matches"),
            (script, "握紧雨伞。小心台阶。再见。", "additional transcription after scripted ending"),
            (script, "握紧雨伞。小心。", "transcription ends before scripted ending"),
            (script, "握紧雨伞。小心石块。", "transcript mismatch including scripted ending"),
            (script, "！", "script or recognition empty"),
        ):
            with self.subTest(heard=heard):
                self.assertEqual(evaluate(expected, heard, stamps), (False, 0, "final line unconfirmed"))
                self.assertEqual(evaluate(expected, heard, stamps, detail=True), (False, 0, reason))

        for detail in (False, True):
            self.assertEqual(evaluate(script, script, stamps, detail=detail),
                             (True, 24, "verified window fits"))
            self.assertEqual(evaluate(script, script, [[0, 300], [250, 500]], detail=detail),
                             (False, 0, "invalid timestamp order"))


    def test_strict_leading_suffix_and_timestamp_mapping_are_report_only(self):
        node = NODE_CLASS_MAPPINGS["PPCVerifiedFinalCut"]()
        audio = {"waveform": SimpleNamespace(shape=(64000,)), "sample_rate": 32000}
        frames = SimpleNamespace(shape=(48,))
        opening = "additional transcription before scripted opening; full script and ending match"

        def evaluate(expected, text, stamps, detail=True, **fields):
            record = {"text": text, "timestamp": stamps, **fields}
            return node.evaluate(expected, json.dumps(record), audio, frames, 24, 0.5, 0, detail)

        clock = [[320, 525], [530, 600], [610, 680], [690, 750]]
        for script in ("灯亮了。", "灯亮。\n了。"):
            self.assertEqual(evaluate(script, "嗯，灯亮了。", clock),
                             (False, 0, opening + " (leading span 320–525 ms)"))
            self.assertEqual(evaluate(script, "嗯，灯亮了。", clock, detail=False),
                             (False, 0, "final line unconfirmed"))
        self.assertEqual(evaluate("灯亮了", "灯灯亮了", clock),
                         (False, 0, opening + " (leading span 320–525 ms)"))
        self.assertEqual(evaluate("灯亮", "灯亮灯亮", clock),
                         (False, 0, "additional transcription; full script matches at both ends, placement ambiguous"))
        self.assertEqual(evaluate("灯亮了", "灯亮", clock[:2]),
                         (False, 0, "transcription ends before scripted ending"))
        self.assertEqual(evaluate("灯亮了", "嗯灯亮了啊", clock),
                         (False, 0, "transcript mismatch including scripted ending"))
        self.assertEqual(evaluate("灯亮了", "灯亮了啊", clock),
                         (False, 0, "additional transcription after scripted ending"))
        self.assertEqual(evaluate("灯亮了", "嗯灯亮了", clock[:2]), (False, 0, opening))
        self.assertEqual(evaluate("灯亮了", "嗯灯亮了", clock[:2], tokens=["嗯", "灯亮了"]),
                         (False, 0, opening + " (leading span 320–525 ms)"))
        self.assertEqual(evaluate("灯亮了", "嗯灯亮了", clock[:2], tokens=["嗯灯", "亮了"]),
                         (False, 0, opening))
        self.assertEqual(evaluate("灯亮了", "嗯灯亮了", clock[:3] + [[680, 2250]]), (False, 0, opening))
        self.assertEqual(evaluate("灯亮了", "嗯灯亮了", [[320, 525], [500, 600]]),
                         (False, 0, "invalid timestamp order"))


    def test_isolated_filler_cut_requires_an_opt_in_and_a_quiet_gap(self):
        import torch
        node = NODE_CLASS_MAPPINGS["PPCVerifiedFinalCut"]()
        frames = SimpleNamespace(shape=(72,))
        rate = 32000
        waveform = torch.zeros(1, 2, 3 * rate)
        audio = {"waveform": waveform, "sample_rate": rate}
        stamps = [[100, 280], [290, 480], [500, 1000], [1750, 1950]]

        def evaluate(text="灯亮了嗯", clock=stamps, allow=True, fixed=0, tail=0.5, **fields):
            data = {"text": text, "timestamp": clock, **fields}
            return node.evaluate("灯亮了", json.dumps(data), audio, frames, 24, tail, fixed,
                                 detailed_reason=True, allow_isolated_filler_cut=allow)

        self.assertFalse(node.INPUT_TYPES()["optional"]["allow_isolated_filler_cut"][1]["default"])
        self.assertEqual(evaluate(), (True, 36, "verified isolated closing filler excluded"))
        rejected = False, 0, "additional transcription after scripted ending"
        self.assertEqual(evaluate(allow=False), rejected)
        self.assertEqual(evaluate(fixed=72), rejected)
        self.assertEqual(evaluate(tail=0), rejected)
        self.assertEqual(evaluate(tail=0.25), rejected)
        self.assertEqual(evaluate(text="灯亮了啊"), rejected)
        self.assertEqual(evaluate(clock=stamps[:3] + [[1520, 1700]]), rejected)
        self.assertEqual(evaluate(clock=stamps[:2] + [[500, 1950]], tokens=["灯", "亮", "了嗯"]), rejected)
        self.assertEqual(evaluate(text="灯亮了", clock=stamps[:3]), (True, 36, "verified window fits"))
        waveform[0, 1, round(1.47 * rate):round(1.53 * rate)] = 0.2
        self.assertEqual(evaluate(), rejected)

    def test_immediate_filler_cut_requires_authored_end_and_two_clocks(self):
        import torch
        node = NODE_CLASS_MAPPINGS["PPCVerifiedFinalCut"]()
        rate = 24000
        audio = {"waveform": torch.zeros(1, 2, 3 * rate), "sample_rate": rate}
        frames = SimpleNamespace(shape=(72,))
        script = "灯亮了"
        source = "[Shot 1]\n<d>灯亮了</d>\nThe image ends on that same frame immediately, with no extra hold."

        def record(word_end, filler_start=1600, text="灯亮了嗯"):
            return json.dumps({"text": text, "timestamp": [[100, 300], [310, 550],
                               [600, word_end], [filler_start, 1830]]})

        def evaluate(authored=source, alternate=record(1240), fixed=0):
            return node.evaluate(script, record(1600), audio, frames, 24, 0, fixed,
                                 detailed_reason=True, allow_isolated_filler_cut=True,
                                 authored_source=authored, corroborating_asr_json=alternate)

        self.assertEqual(evaluate(), (True, 36, "verified immediate close before isolated filler"))
        rejected = False, 0, "additional transcription after scripted ending"
        self.assertEqual(evaluate(authored="<d>灯亮了</d>"), rejected)
        self.assertEqual(evaluate(authored=source + "\nThen hold another 0.5 seconds."), rejected)
        self.assertEqual(evaluate(alternate=""), rejected)
        self.assertEqual(evaluate(alternate=record(1240, 1650)), rejected)
        self.assertEqual(evaluate(alternate=record(1240, text="灯亮了啊")), rejected)
        self.assertEqual(evaluate(fixed=72), rejected)
        audio["waveform"][0, 1, round(1.56 * rate)] = 0.04
        self.assertEqual(evaluate(), rejected)

    def test_immediate_close_trial_cannot_deliver_without_exact_retained_speech(self):
        import torch
        rate = 24000
        source = "<d>灯亮了</d>\nThe image ends on that same frame immediately."
        raw = json.dumps({"text": "灯亮了嗯", "timestamp": [[100, 300], [310, 550], [600, 1240], [1600, 1830]]})
        audio = {"waveform": torch.zeros(1, 2, 2 * rate), "sample_rate": rate}
        proposer = NODE_CLASS_MAPPINGS["PPCProposeImmediateClose"]()
        trial, frames, _ = proposer.propose("灯亮了", source, raw, audio, SimpleNamespace(shape=(48,)), 24, 0)
        self.assertEqual((trial, frames), (True, 36))
        self.assertFalse(proposer.propose("灯亮了", source, raw, audio, SimpleNamespace(shape=(48,)), 24, 48)[0])
        review = NODE_CLASS_MAPPINGS["PPCReviewImmediateClose"]()
        trial_audio = {"waveform": audio["waveform"][..., :round(frames / 24 * rate)], "sample_rate": rate}
        kept = {"text": "灯亮了"}
        inputs = (trial, frames, SimpleNamespace(shape=(frames,)), trial_audio, 24, "灯亮了", json.dumps(kept))
        self.assertTrue(review.review(*inputs, "灯亮了。 ")[0])
        self.assertFalse(review.review(*inputs, "灯亮")[0])
        self.assertFalse(review.review(*inputs[:-1], raw, "灯亮了")[0])
        self.assertFalse(review.review(*inputs[:2], SimpleNamespace(shape=(frames-1,)), *inputs[3:], "灯亮了")[0])


class TerminalSpeechPolicyTest(unittest.TestCase):
    def compile(
        self,
        action,
        index=1,
        count=2,
        fixed=False,
        previous=48,
        visual=False,
        text="雨停了",
    ):
        # An unrelated earlier shot intentionally contains a conflicting hold and a timecode.
        script = (
            "[Shot 1]\nAt 00:00.000 hold for 1.5 seconds.\n[Shot 2]\nA says <d>雨停了</d>. "
            + action
        )
        value = PPCTerminalSpeechPolicy().compile(
            script,
            json.dumps({"segment_index": index, "text": text, "visual_only": visual}),
            count,
            not fixed,
            144,
            previous,
            24.0,
        )
        return (*value[:3], json.loads(value[3])["action"])

    def test_default_and_explicit(self):
        for action, frames in (
            ("Close the lips.", 12),
            ("Hold for 0.2 seconds.", 5),
            ("Hold for 0.8 seconds.", 19),
            ("Hold for 1.5 seconds.", 36),
            ("Hold for half a second.", 12),
            ("末字后留零点八秒。", 19),
            ("保持250 milliseconds。", 6),
            ("Hold from 00:30.000 to 00:30.800.", 19),
        ):
            with self.subTest(action=action):
                self.assertEqual(self.compile(action), (True, frames, -1, "continue"))
        self.assertEqual(self.compile("说完就切。"), (True, 0, -1, "immediate"))
        self.assertEqual(self.compile("Cut immediately."), (True, 0, -1, "immediate"))

    def test_mixed_shots_and_fixed_total(self):
        self.assertEqual(
            self.compile("Hold for .8 seconds.", count=1, index=0),
            (True, 19, -1, "continue"),
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", fixed=True), (True, 19, 96, "continue")
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", fixed=True, previous=130),
            (False, 19, 14, "timing_conflict"),
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", index=0), (False, 0, -1, "original")
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", visual=True),
            (False, 0, -1, "original"),
        )
        self.assertEqual(
            self.compile("Hold for .8 seconds.", text=""), (False, 0, -1, "original")
        )

    def test_preserve_unspecified_or_ambiguous_contracts(self):
        for action in (
            "Hold until 00:05.000.",
            "Hold for 2–3 seconds.",
            "Do not cut immediately.",
            "Hold for some seconds.",
            "Hold for 40 frames.",
            "Hold for .2 seconds; then hold for 1.5 seconds.",
        ):
            with self.subTest(action=action):
                self.assertEqual(
                    self.compile(action), (False, 0, -1, "authored_timing")
                )

    def test_global_end_before_shot_and_dialogue_literal(self):
        src = "summary:\nAfter the final word hold for 1.5 seconds.\ndetailed_description:\n[Shot 1]\nA says <d>hold for five seconds</d>.\noverall_soundscape:\nHold for 3 seconds."
        value = PPCTerminalSpeechPolicy().compile(
            src,
            '{"segment_index":0,"text":"hold for five seconds"}',
            1,
            True,
            0,
            0,
            24.0,
        )
        self.assertEqual(value[:3], (True, 36, -1))

    def test_named_dialogue_does_not_supply_terminal_direction(self):
        speech = "你说完留三秒，我才好接话。"

        def compile_line(script, text=speech):
            result = PPCTerminalSpeechPolicy().compile(
                script, json.dumps({"segment_index": 0, "text": text}),
                1, True, 0, 0, 24.0,
            )
            return result[:3], json.loads(result[3])["action"]

        for authored in (
            f"小许：{speech}",
            f"小许：“{speech}”",
            f"小许：「{speech}」",
            f"[Shot 1] 小许：{speech}",
            "小许：说完直接结束。",
            "小许：<d>\n小许：你说完留三秒。\n</d>",
            "summary:\n小许：你说完留三秒。\ndetailed_description:\n[Shot 1] 小许：雨停了。",
        ):
            with self.subTest(authored=authored):
                self.assertEqual(compile_line(authored), ((True, 12, -1), "continue"))

        for authored, tail, action in (
            (f"小许：“{speech}” 说完后留一秒。", 24, "continue"),
            (f"小许：{speech}；动作：末字后留一秒。", 24, "continue"),
            (f"小许：{speech} 说完后留一秒。", 24, "continue"),
            (f"小许：{speech}\n导演指令：说完直接结束。", 0, "immediate"),
            ("说完直接结束", 0, "immediate"),
            ("收尾要求：末字后留一秒。", 24, "continue"),
        ):
            with self.subTest(authored=authored):
                self.assertEqual(compile_line(authored), ((True, tail, -1), action))

    def test_registered_without_replacing_existing_nodes(self):
        for key in (
            "PPCVerifiedFinalCut",
            "PPCNativeHoldWindow",
            "PPCVerifyNativeExport",
            "PPCTerminalSpeechPolicy",
            "PPCNativeTailAllocation",
        ):
            self.assertEqual(NODE_CLASS_MAPPINGS[key].__name__, key)


class NativeTailAllocationTest(unittest.TestCase):
    line = "雨停了"

    def check(self, stamp=9985, frames=243, hold=12, fixed=-1, rec=None):
        if rec is None:
            rec = {"text": self.line, "timestamp": [[0, stamp]]}
        return PPCNativeTailAllocation().allocate(
            self.line,
            json.dumps(rec),
            frames,
            round(frames / 24 * 32000),
            32000,
            24.0,
            hold,
            fixed,
        )[:4]

    def test_native_and_shortfall(self):
        self.assertEqual(self.check(stamp=7000), (True, 180, 0, 0))
        self.assertEqual(self.check(), (True, 243, 9, 22))
        self.assertEqual(self.check(stamp=7000, hold=0), (True, 168, 0, 0))
        self.assertEqual(self.check(stamp=9985, hold=36), (True, 243, 33, 39))

    def test_fixed_duration(self):
        self.assertEqual(
            self.check(stamp=3000, frames=150, hold=19, fixed=96), (True, 96, 0, 0)
        )
        self.assertEqual(
            self.check(stamp=3950, frames=150, hold=19, fixed=96), (False, 150, 0, 0)
        )

    def test_no_trims_without_complete_content_and_monotone_clock(self):
        for rec in (
            {},
            {"text": "雨停", "timestamp": [[0, 9985]]},
            {"text": "雨停了好", "timestamp": [[0, 9985]]},
            {"text": self.line, "timestamp": [[12, 10]]},
            {"text": self.line, "timestamp": [[0, 100], [80, 200]]},
            {"text": self.line, "timestamp": [[0, False]]},
            {"text": self.line, "timestamp": [[0, float("nan")]]},
        ):
            with self.subTest(rec=rec):
                self.assertEqual(self.check(rec=rec), (False, 243, 0, 0))

    def test_full_asr_list(self):
        self.assertEqual(
            self.check(
                rec=[
                    {"text": "雨停", "timestamp": [[0, 6000]]},
                    {"text": "了", "timestamp": [[6000, 7000]]},
                ]
            ),
            (True, 180, 0, 0),
        )


class NativeTailSuffixAllocationTest(unittest.TestCase):
    line = "起风了"
    transcript = {"text": "先关窗。起风了。",
                  "timestamp": [[100, 200], [200, 300], [300, 400],
                                [600, 700], [700, 800], [800, 1000]]}

    def allocate(self, record=None, *, tail=24, frames=48, samples=64000, fixed=-1, **media):
        return PPCNativeTailAllocation().allocate(
            self.line, json.dumps(self.transcript if record is None else record),
            frames, samples, 32000, 24, tail, fixed, align_final_line=True, **media,
        )

    def test_exact_suffix_uses_original_media_and_only_allocates_continuation(self):
        allocation = self.allocate()
        self.assertEqual(allocation[:4], (True, 48, 0, 0))
        self.assertIn("allocation only", allocation[-1])
        late = {**self.transcript, "timestamp": self.transcript["timestamp"][:-1] + [[800, 1340]]}
        self.assertEqual(self.allocate(late)[:4], (True, 48, 9, 22))
        more_frames = SimpleNamespace(shape=(48, 24, 16, 3))
        short_audio = {"waveform": SimpleNamespace(shape=(1, 2, 63680)), "sample_rate": 32000}
        self.assertEqual(self.allocate(tail=23, frames=16, samples=1, images=more_frames,
                                       audio=short_audio)[:4], (True, 48, 0, 0))
        self.assertEqual(self.allocate(tail=24, images=more_frames, audio=short_audio)[:4],
                         (True, 48, 1, 22))
        self.assertEqual(self.allocate(fixed=47)[:4], (False, 48, 0, 0))

    def test_rejects_missing_or_extra_tokens_and_bad_timing_without_trimming(self):
        clock = self.transcript["timestamp"]
        for record in (
            {"text": "先关窗。起风。", "timestamp": clock[:-1]},
            {"text": "先关窗。起风了好。", "timestamp": clock + [[1000, 1100]]},
            {**self.transcript, "timestamp": clock[:-1]},
            {**self.transcript, "timestamp": clock[:-1] + [[500, 1000]]},
            {**self.transcript, "timestamp": clock[:-1] + [[800, 3000]]},
            {**self.transcript, "tokens": ["先", "关", "窗", "起", "风", "好"]},
            {**self.transcript, "tokens": None},
            [{"text": "先关窗", "timestamp": clock[:3]},
             {"text": "起风了", "timestamp": [[0, 100], [100, 200], [200, 300]]}],
        ):
            with self.subTest(record=record):
                self.assertEqual(self.allocate(record, samples=63680)[:4], (False, 48, 0, 0))
        self.assertEqual(self.allocate(audio={"waveform": None, "sample_rate": 32000})[:4],
                         (False, 48, 0, 0))

    def test_absolute_multirow_tokens_and_word_boundaries(self):
        rows = [{"text": "先关窗", "timestamp": self.transcript["timestamp"][:3]},
                {"text": "起风了", "tokens": ["起风", "了"],
                 "timestamp": [[600, 800], [800, 1000]]}]
        self.assertEqual(self.allocate(rows)[:4], (True, 48, 0, 0))
        node = PPCNativeTailAllocation()
        self.assertFalse(node.INPUT_TYPES()["optional"]["align_final_line"][1]["default"])
        english = {"text": "Look at a night", "timestamp": [[0, 300], [300, 500], [500, 600], [600, 1000]]}
        self.assertEqual(node.allocate("a night", json.dumps(english), 48, 64000, 32000, 24, 24,
                                       -1, align_final_line=True)[:4], (True, 48, 0, 0))
        self.assertEqual(node.allocate("an ight", json.dumps(english), 48, 64000, 32000, 24, 24,
                                       -1, align_final_line=True)[:4], (False, 48, 0, 0))


if __name__ == "__main__":
    unittest.main()
