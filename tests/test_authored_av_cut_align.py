import json
import unittest
from unittest.mock import patch

import torch

from yunlu_nodes.authored_av_cut_align import (
    PPCAuthoredAVCutAlign, requested_boundaries, verified_intervals, verified_prefix_intervals,
)


class AuthoredAVCutAlignTest(unittest.TestCase):
    def setUp(self):
        shot = {
            "visual_only": True, "speaker_units": [], "source_blocks": [], "text": "",
            "guide_enabled": False, "continuation": False, "original_slots": [1],
            "prompt": "detailed_description:\n[Shot 1] A stationary product display.\n"
                      "overall_soundscape:\nQuiet room tone.",
        }
        self.metadata = {
            "submitted_authored_cut_group": True, "keep_count": 120, "local_cut_frames": [0, 39, 78],
            "prompt": "detailed_description:\n[Shot 1] A stationary product display.",
            "authored_shot_windows": [
                {"start": start, "end": end, "metadata": dict(shot)}
                for start, end in ((0, 39), (39, 78), (78, 120))
            ],
        }
        self.video = torch.arange(120, dtype=torch.float32).reshape(120, 1, 1, 1).expand(-1, 2, 2, 3)
        self.audio = {"sample_rate": 32000, "waveform": torch.ones(1, 2, 159744) * 0.05}
        self.node = PPCAuthoredAVCutAlign()

    @staticmethod
    def tempo(samples, rate, speed):
        count = round(samples.shape[-1] / float(speed)) - 100
        return samples[:, :count].clone() if count < samples.shape[-1] else samples[:, :1].expand(-1, count)

    def test_four_second_silent_group_enters_the_existing_alignment_checks(self):
        for count, eligible in ((95, False), (96, True), (119, True), (120, True)):
            with self.subTest(count=count):
                self.metadata["keep_count"] = count
                self.metadata["authored_shot_windows"][-1]["end"] = count
                self.assertEqual(requested_boundaries(self.metadata, count),
                                 [0, 39, 78, count] if eligible else [])

    def test_empty_audio_inventory_allows_cut_detection_but_keeps_sync_protection(self):
        self.metadata["prompt"] += " No speech, and no <Audio N> exists in the uploaded materials."
        self.assertEqual(requested_boundaries(self.metadata, 120), [0, 39, 78, 120])
        for cue in ("Use <Audio 1>.", "<d>Hello</d>", "Follow <Audio N>.", "保留口播。"):
            with self.subTest(cue=cue):
                group = {**self.metadata, "prompt": self.metadata["prompt"] + " " + cue}
                self.assertEqual(requested_boundaries(group, 120), [])

    def test_aligns_the_three_views_and_their_audio_to_the_exact_same_clock(self):
        with patch("yunlu_nodes.authored_av_cut_align.detected_cuts", return_value=[44, 82]), patch(
            "yunlu_nodes.authored_av_cut_align.tempo", side_effect=self.tempo,
        ):
            images, sound, report = self.node.apply(self.video, self.audio, json.dumps(self.metadata), True)
        self.assertEqual(images[:, 0, 0, 0][[0, 38, 39, 77, 78, 119]].tolist(), [0, 43, 44, 81, 82, 119])
        self.assertEqual(sound["waveform"].shape, (1, 2, 160000))
        self.assertTrue(torch.allclose(sound["waveform"], torch.full((1, 2, 160000), 0.05)))
        self.assertTrue(json.loads(report)["applied"])

    def test_protected_shots_pass_through_before_running_a_detector(self):
        for flag, value in (("speaker_units", [{"voice": 2}]), ("authored_insert_windows", [{"start": 39}]),
                            ("first_frame_enabled", True), ("continuation", True)):
            with self.subTest(flag=flag), patch("yunlu_nodes.authored_av_cut_align.detected_cuts") as detector:
                metadata = {**self.metadata, flag: value}
                images, sound, report = self.node.apply(self.video, self.audio, json.dumps(metadata), True)
                detector.assert_not_called()
                self.assertIs(images, self.video)
                self.assertIs(sound, self.audio)
                self.assertFalse(json.loads(report)["applied"])

    def test_rejects_competing_cuts_and_excessive_segment_speed(self):
        for detected, planned in (([44, 53, 82], [0, 39, 78, 120]), ([46, 82], [0, 39, 78, 120]),
                                  ([19, 37, 58, 74, 90, 104], [0, 19, 38, 58, 77, 96, 110, 120])):
            self.assertFalse(verified_intervals(detected, planned))

    def test_prefix_preserves_fade_and_exact_audio_suffix(self):
        from yunlu_nodes.authored_av_cut_align import align
        target = [0, 48, 96, 144, 192, 240]
        intervals = verified_prefix_intervals([46, 91, 155], target)
        self.assertEqual(intervals[-1], (91, 132, 96, 132))
        for observed in ([46], [46, 91, 94], [48, 96, 155], [46, 91, 125]):
            self.assertEqual(verified_prefix_intervals(observed, target), [])
        video = torch.arange(240).reshape(-1, 1, 1, 1)
        wave = torch.linspace(-0.4, 0.4, 319500, dtype=torch.float64).reshape(1, 1, -1)
        with patch("yunlu_nodes.authored_av_cut_align.tempo", side_effect=self.tempo):
            frames, sound, _ = align(video, {"sample_rate": 32000, "waveform": wave}, intervals)
        self.assertEqual(frames[[48, 96], 0, 0, 0].tolist(), [46, 91])
        self.assertTrue(torch.equal(video[132:], frames[132:]))
        self.assertTrue(torch.equal(wave[:, :, 176000:], sound["waveform"][:, :, 176000:]))

    def test_exact_hard_cut_anchors_the_wider_silent_prefix(self):
        target = [0, 48, 96, 144, 192, 240]
        self.assertEqual(
            verified_prefix_intervals([46, 102, 144], target),
            [(0, 46, 0, 48), (46, 102, 48, 96), (102, 144, 96, 144)],
        )
        for observed in ([46, 102, 143], [45, 102, 144], [46, 102, 104, 144]):
            with self.subTest(observed=observed):
                self.assertEqual(verified_prefix_intervals(observed, target), [])

    def test_short_audio_block_retries_from_original_with_bounded_tempo(self):
        from yunlu_nodes.authored_av_cut_align import align
        video = self.video[:17]
        audio = {"sample_rate": 32000, "waveform": self.audio["waveform"][:, :, :22667]}
        intervals = [(0, 17, 0, 18)]
        for retry_length, accepted in ((23861, True), (23475, False)):
            with self.subTest(retry_length=retry_length), patch(
                "yunlu_nodes.authored_av_cut_align.tempo",
                side_effect=[torch.zeros(2, 23475), torch.zeros(2, retry_length)],
            ) as apply_tempo:
                result = align(video, audio, intervals)
                self.assertEqual(result is not None, accepted)
                first, second = apply_tempo.call_args_list
                self.assertIs(first.args[0], second.args[0])
                self.assertLess(second.args[2], first.args[2])
                if accepted:
                    self.assertEqual(result[1]["waveform"].shape[-1], 24000)


    def test_last_two_frames_can_hold_only_after_verified_quiet_speech(self):
        edges = [0, 120, 312, 480]
        group = {
            "text_only_authored_take": True, "keep_count": 480, "keep_start": 0, "raw_passthrough": True,
            "authored_shots": [
                {"start_frame": a, "end_frame": b, "dialogue": ["line"]}
                for a, b in zip(edges, edges[1:])
            ],
        }
        video = torch.zeros(480, 8, 8, 3)
        video[118:340] = 0.2
        video[340:] = 0.4
        waveform = torch.linspace(0.001, 0.01, 640000).reshape(1, 1, -1)
        audio = {"sample_rate": 32000, "waveform": waveform}
        clock = "2.560-3.460,3.980-4.705,10.280-11.165,13.030-13.975,16.270-17.110,17.630-18.530,18.770-19.675"
        detector = "yunlu_nodes.authored_av_cut_align.detected_cuts"
        quiet_tempo = "yunlu_nodes.authored_av_cut_align.tempo_between_lines"

        def stretch_quiet(wave, rate, speed, count):
            self.assertGreaterEqual(float(speed), 2 / 3)
            return wave[:, :1].expand(-1, count)

        with patch(detector, return_value=[118, 340]), patch(quiet_tempo, side_effect=stretch_quiet):
            frames, sound, raw = self.node.apply(video, audio, json.dumps(group), True, align_spoken=True,
                                                   spoken_vad=clock)
        report = json.loads(raw)
        self.assertEqual(report["final_quiet_hold_frames"], 2)
        self.assertEqual(frames.shape[0], 480)
        self.assertEqual(sound["waveform"].shape[-1], 640000)
        self.assertTrue(torch.equal(frames[-3:], video[-1:].expand(3, -1, -1, -1)))
        self.assertTrue(torch.equal(sound["waveform"][..., -2667:],
                                    sound["waveform"][..., -5334:-2667].flip(-1)))
        marker = waveform[..., 521000:521400]
        # This protected word is shifted earlier, with its original PCM. It is not stretched.
        pos = 521000 + round(384 * 32000 / 24) - round(388 * 32000 / 24)
        self.assertTrue(torch.equal(sound["waveform"][..., pos:pos + 400], marker))

        loud_tail = waveform.clone()
        loud_tail[..., 635000:] = 0.03
        visible_tail_action = video.clone()
        visible_tail_action[478:] = 0.7
        for picture, track, timing in (
            (video, {"sample_rate": 32000, "waveform": loud_tail}, clock),
            (visible_tail_action, audio, clock),
            (video, audio, clock.replace("19.675", "19.951")),
        ):
            with self.subTest(clock=timing), patch(detector, return_value=[118, 340]):
                images, sound, raw = self.node.apply(picture, track, json.dumps(group), True, align_spoken=True,
                                                       spoken_vad=timing)
            self.assertFalse(json.loads(raw)["applied"])
            self.assertIs(images, picture)
            self.assertIs(sound, track)

    def test_missing_encoder_does_not_retime_just_the_video(self):
        with patch("yunlu_nodes.authored_av_cut_align.detected_cuts", side_effect=FileNotFoundError):
            images, sound, audit = self.node.apply(self.video, self.audio, json.dumps(self.metadata), True)
        self.assertIs(images, self.video)
        self.assertIs(sound, self.audio)
        self.assertEqual(json.loads(audit)["reason"], "alignment_unavailable")
