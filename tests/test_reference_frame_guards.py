import json
import unittest

import torch

from yunlu_nodes.spoken_reference_guard import PPCSpokenReferenceFrameGuard
from yunlu_nodes.visual_opening_guard import PPCVisualOnlyOpeningGuard


def visual_metadata(body="Continue walking."):
    return {
        "visual_only": True, "speaker_units": [], "text": "", "source_blocks": [],
        "guide_enabled": False, "continuation": False, "original_slots": [1],
        "prompt": "[Shot 1] " + body,
    }


class ReferenceFrameGuardsTest(unittest.TestCase):
    def test_short_prefix_respects_authored_stills(self):
        images = torch.zeros(24, 48, 32, 3)
        images[:4, :, :16] = 1
        images[4:, :24] = 1
        guard = PPCVisualOnlyOpeningGuard()
        for body, expected in (("Continue walking.", 4),
                               ("Show the player interface.", 0),
                               ("Use Picture 1 as the first frame.", 0),
                               ("首帧展示图1。", 0),
                               ("Do not use Picture 1 as the first frame.", 4)):
            with self.subTest(body=body):
                out, count = guard.apply(images, json.dumps(visual_metadata(body)), 24)
                self.assertEqual(count, expected)
                if expected == 0:
                    self.assertIs(out, images)

    def test_legacy_ports_preserved(self):
        silent = PPCVisualOnlyOpeningGuard
        spoken = PPCSpokenReferenceFrameGuard
        self.assertEqual(tuple(silent.INPUT_TYPES()["required"]), ("images", "segment_json", "fps"))
        self.assertEqual(tuple(spoken.INPUT_TYPES()["required"]), ("images", "segment_json", "authored_shot", "fps"))
        self.assertEqual(tuple(spoken.INPUT_TYPES()["optional"]),
                         tuple(f"ref_{i}" for i in range(1, 10)) + ("preserve_on_ambiguity",))
        self.assertEqual(silent.RETURN_NAMES, ("images", "removed_prefix_frames"))
        self.assertEqual(spoken.RETURN_NAMES, ("images", "replaced_frames"))

    def test_player_prefix_and_authored_protections(self):
        player = self.player()
        images = torch.cat((player.repeat(8, 1, 1, 1), torch.full((18, 96, 54, 3), .8)))
        guard = PPCVisualOnlyOpeningGuard()
        fixed, count = guard.apply(images, json.dumps(visual_metadata()), 24)
        self.assertEqual(count, 8)
        self.assertEqual(fixed.shape, images.shape)
        self.assertTrue(torch.equal(fixed[:8], images[8:9].expand_as(fixed[:8])))
        self.assertTrue(torch.equal(fixed[8:], images[8:]))
        for meta in (visual_metadata("Show the player interface."),
                     {**visual_metadata(), "first_frame_enabled": True},
                     {**visual_metadata(), "text": "Dialogue."}):
            got, count = guard.apply(images, json.dumps(meta), 24)
            self.assertIs(got, images)
            self.assertEqual(count, 0)

    def test_authored_cut_repairs_only_cut_window(self):
        player = self.player()
        guard = PPCVisualOnlyOpeningGuard()
        for cut in (19, 24, 29):
            with self.subTest(cut=cut):
                images = torch.cat((torch.full((cut, 96, 54, 3), .15),
                                    player.repeat(8, 1, 1, 1),
                                    torch.full((56-cut-8, 96, 54, 3), .8)))
                windows = [{"start": 0, "end": 24, "metadata": visual_metadata()},
                           {"start": 24, "end": 56, "metadata": visual_metadata()}]
                result, count = guard.apply(images, json.dumps({"authored_shot_windows": windows}), 24)
                self.assertEqual(count, 8)
                self.assertTrue(torch.equal(result[:cut], images[:cut]))
                self.assertTrue(torch.equal(result[cut+8:], images[cut+8:]))
                windows[0]["metadata"]["text"] = "Speech before cut."
                got, count = guard.apply(images, json.dumps({"authored_shot_windows": windows}), 24)
                self.assertIs(got, images)
                self.assertEqual(count, 0)

    def test_spoken_cut_uses_decoded_clock_and_preserves_mouth_frames(self):
        ref = torch.zeros(1, 48, 32, 3)
        ref[:, :, :16] = 1
        images = torch.cat((ref.repeat(4, 1, 1, 1), torch.full((12, 48, 32, 3), .25)))
        guard = PPCSpokenReferenceFrameGuard()
        good = {"clock": "decoded_video_frames", "intervals": [[7, 14]]}
        shot = {"text": "Hello.", "check_cut_only": True, "locked_speech_windows": good}
        fixed, n = guard.apply(images, json.dumps(shot), "Continue talking.", 24, ref_1=ref)
        self.assertEqual(n, 4)
        self.assertTrue(torch.equal(images[4:], fixed[4:]))
        self.assertTrue(torch.equal(fixed[:4], images[4:5].expand_as(fixed[:4])))
        for timing in (None, {**good, "intervals": [[3, 13]]}, {"clock": "seconds", "intervals": [[7, 14]]}):
            got, n = guard.apply(images, json.dumps({**shot, "locked_speech_windows": timing}),
                                 "Continue talking.", 24, ref_1=ref)
            self.assertIs(got, images)
            self.assertEqual(n, 0)
        got, n = guard.apply(images, json.dumps(shot), "Use Picture 1 as the first frame.", 24, ref_1=ref)
        self.assertIs(got, images)
        self.assertEqual(n, 0)
        legacy, n = guard.apply(images, '{"text":"Hello."}', "Continue talking.", 24, ref_1=ref)
        self.assertEqual(n, 4)
        self.assertTrue(torch.equal(legacy, fixed))

    def test_spoken_ambiguity_option_preserves_original(self):
        images = torch.zeros(2, 10, 10, 3)
        guard = PPCSpokenReferenceFrameGuard()
        with self.assertRaises(ValueError):
            guard.apply(images, '{"text":"Hello."}', "", 24)
        got, n = guard.apply(images, '{"text":"Hello."}', "", 24, preserve_on_ambiguity=True)
        self.assertIs(got, images)
        self.assertEqual(n, 0)

    @staticmethod
    def player():
        frame = torch.full((1, 96, 54, 3), .45)
        frame[:, :3] = 0
        frame[:, -3:] = 0
        frame[:, 1, 6:10] = .9
        frame[:, -2, 6:10] = .9
        return frame
