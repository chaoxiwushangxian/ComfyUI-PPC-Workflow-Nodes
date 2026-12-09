import json
import unittest
from fractions import Fraction

import torch

from yunlu_nodes.decoded_speech_clock import decoded_speech_clock
from yunlu_nodes.spoken_cut_timing import plan_spoken_cut_timing


def shots(edges, has_line):
    return [{"start_frame": left, "end_frame": right, "dialogue": ["line"] if spoken else []}
            for left, right, spoken in zip(edges, edges[1:], has_line)]


def frames(seconds):
    return float(Fraction(str(seconds)) * 24)


class SpokenCutTimingTest(unittest.TestCase):
    def test_existing_twenty_second_clip_preserves_speech_and_moves_its_two_cuts(self):
        speech = [(frames(start), frames(end)) for start, end in (
            (2.624, 3.552), (4.128, 4.640), (10.368, 11.136), (13.088, 13.952),
            (16.480, 17.152), (17.760, 18.720), (18.880, 19.520))]
        edits = plan_spoken_cut_timing(shots([0, 120, 312, 480], [True, True, True]),
                                       [118, 340], speech, 480)
        self.assertIsNotNone(edits)
        self.assertIn((118, 120), [(source_start, start) for source_start, _, start, _ in edits])
        self.assertIn((340, 312), [(source_start, start) for source_start, _, start, _ in edits])
        self.assertEqual(edits[-1][1::2], (480, 480))
        for start, end in speech:
            [(src_start, src_end, dst_start, dst_end)] = [
                interval for interval in edits if interval[0] <= start < end <= interval[1]]
            self.assertEqual(src_end - src_start, dst_end - dst_start)


    def test_authored_word_clock_accepts_exact_timing_and_rejects_uncertain_dialogue(self):
        audio = {"sample_rate": 32000, "waveform": torch.zeros(1, 2, 160000)}
        authored = [{"dialogue": [{"text": "静观花开。"}]}, {"dialogue": [{"text": "听见风来。"}]}]
        stamps = [[300, 450], [455, 580], [590, 750], [760, 900],
                  [2300, 2440], [2450, 2600], [2610, 2800], [2810, 2950]]
        result = {"text": "静 观 花 开 听 见 风 来", "timestamp": stamps}

        def decode(payload, shots=authored):
            return decoded_speech_clock(audio, json.dumps(payload), 120, 24, authored_shots=shots)

        self.assertEqual(decode(result)[2], [(7, 22), (55, 71)])
        self.assertEqual(decode({**result, "text": "静 观 花 开 听 见 风 莱"})[2], [(7, 22), (55, 71)])
        self.assertIsNone(decode(result, None))
        for change in (
            {"text": "静 观 花 开"},
            {"text": "听 见 风 来 静 观 花 开"},
            {"text": "静 观 花 开 听 见 海 浪"},
            {"timestamp": [*stamps[:-1], [2799, 2951]]},
            {"timestamp": [*stamps[:-1], [2810, 5099]]},
            {"timestamp": [*stamps[:-1], [True, 2950]]},
        ):
            with self.subTest(change=change):
                self.assertIsNone(decode({**result, **change}))

    def test_decline_unsafe_or_unproven_cuts(self):
        timeline = shots([0, 120, 312, 480, 720], [True, True, True, False])
        speech = [(66, 103), (267, 332), (405, 456)]
        for cuts, voice in (
                ([112, 340, 707], speech),
                ([112, 340, 480], [*speech, (630, 671)]),
                ([112, 340, 480], [(66, 112), *speech[1:]]),
                ([112, 340], speech)):
            with self.subTest(cuts=cuts, speech=voice):
                self.assertIsNone(plan_spoken_cut_timing(timeline, cuts, voice, 720))
