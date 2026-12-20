import json
import unittest

import torch

from yunlu_nodes.spoken_reference_guard import PPCSpokenReferenceFrameGuard, permitted_slots
from yunlu_nodes.visual_opening_guard import PPCVisualOnlyOpeningGuard


def visual_metadata(body="Continue walking."):
    return {
        "visual_only": True, "speaker_units": [], "text": "", "source_blocks": [],
        "guide_enabled": False, "continuation": False, "original_slots": [1],
        "prompt": "[Shot 1] " + body,
    }


class ReferenceFrameGuardsTest(unittest.TestCase):
    def test_authored_full_page_and_detail_stay_with_their_own_shots(self):
        source = (
            "[Shot 1]\nUse <Picture 2> as the product reference.\n"
            "[Shot 2]\nHard cut. <Picture 3> is the sole image source, shown as the "
            "complete original certificate page with a very light push-in.\n"
            "[Shot 3]\nReturn to the presenter with <Picture 3> as reference.\n"
            "[Shot 4]\nHard cut. <Picture 4> remains the sole source, shown as a "
            "same-source local enlargement only, without redrawing.\n"
            "[Shot 5]\nDo not use <Picture 5> as the complete original image."
        )
        for shot, slots in enumerate((set(), {3}, set(), {4}, set())):
            self.assertEqual(permitted_slots(source, {"shot": shot})["shot"], slots)

    def test_short_prefix_respects_authored_stills(self):
        images = torch.zeros(24, 48, 32, 3)
        images[:4, :, :16] = 1
        images[4:, :24] = 1
        guard = PPCVisualOnlyOpeningGuard()
        for body, expected in (("Continue walking.", 4),
                               ("Show the player interface.", 0),
                               ("Use Picture 1 as the first frame.", 0),
                               ("首帧展示图1。", 0),
                               ("<Picture 6> is the only image source, displayed as the full original product photo.", 0),
                               ("<Picture 2> remains the sole source, shown as a same-source local enlargement only, without redrawing.", 0),
                               ("Use <Picture 6> as the product reference.", 4),
                               ("Do not use Picture 1 as the first frame.", 4)):
            with self.subTest(body=body):
                out, count = guard.apply(images, json.dumps(visual_metadata(body)), 24)
                self.assertEqual(count, expected)
                if expected == 0:
                    self.assertIs(out, images)

    def test_previous_portrait_only_at_the_next_wide_shot_start(self):
        node = PPCSpokenReferenceFrameGuard()
        first = "[Shot 1] <Picture 4> medium-close framing stays stable.\n"
        second = "[Shot 2] A cut to <Picture 2>. The framing begins from behind the crowd."
        meta = dict(shot=1, text="Hello", visual_only=False)
        y, x = torch.meshgrid(torch.arange(256), torch.arange(144), indexing="ij")
        ref = (.5 + .26*torch.sin(x*.17) + .21*torch.cos(y*.13))[None,:,:,None].expand(-1,-1,-1,3)
        target = torch.rand((1,256,144,3), generator=torch.Generator().manual_seed(94))
        gy, gx = torch.meshgrid(torch.arange(28), torch.arange(16), indexing="ij")
        grid = torch.stack((((gx+.5)/8-1)/3, ((gy+.5)/14-1)/3-.015), -1)
        tiny = torch.nn.functional.grid_sample(ref.permute(0,3,1,2), grid[None], align_corners=False)
        crop = tiny.permute(0,2,3,1).repeat_interleave(4,1).repeat_interleave(4,2)
        wide = (.2 + .6*((gx + gy) % 2))[None,:,:,None].repeat_interleave(4,1).repeat_interleave(4,2)
        images = torch.cat((crop.expand(3,-1,-1,-1), wide.expand(30,-1,-1,3)))
        def apply(src=first+second, frames=images, **extra):
            options = dict(ref_4=ref, ref_2=target, portrait_crop_only=True)
            return node.apply(frames, json.dumps(meta), src, 24, **{**options, **extra})
        out, n = apply()
        self.assertEqual(n, 3)
        self.assertTrue(torch.equal(out[:3], images[3:4].expand(3,-1,-1,-1)))
        self.assertTrue(torch.equal(out[3:], images[3:]))
        for src in (first+second+" Flash frame.", first+second+" Insert a certificate.",
                    first+second.replace("begins from behind", "faces"),
                    first+second.replace("Picture 2", "Picture 4"),
                    first+second.replace("A cut to", "Continue on"),
                    first+second+" Show the original photo as the first frame."):
            self.assertEqual(apply(src)[1], 0)
        self.assertEqual(apply(ref_4=None)[1], 0)
        self.assertEqual(apply(ref_2=ref)[1], 0)
        self.assertEqual(apply(frames=torch.cat((images[:3], (.9-crop*.8).expand(30,-1,-1,-1))))[1], 0)
        self.assertEqual(apply(frames=images[2:])[1], 0)
        self.assertEqual(apply(frames=torch.cat((images[:2], images)))[1], 0)

    def test_portrait_crop_requires_explicit_single_shot(self):
        guard = PPCSpokenReferenceFrameGuard()
        frames = torch.zeros(48, 64, 36, 3)
        frames[:3] = 1
        source = "[Shot 1] <Picture 1> medium-close framing stays stable."
        for changed in ({"first_frame_enabled": True}, {"visual_only": True},
                        {"continuation": True}, {"authored_shot_windows": [1]}, {"shot": 1}):
            meta = {"shot": 0, "text": "line", "visual_only": False, **changed}
            result, count = guard.apply(frames, json.dumps(meta), source, 24,
                                        portrait_crop_only=True, ref_1=frames[:1])
            self.assertIs(result, frames)
            self.assertEqual(count, 0)

    def test_legacy_ports_preserved(self):
        silent = PPCVisualOnlyOpeningGuard
        spoken = PPCSpokenReferenceFrameGuard
        self.assertEqual(tuple(silent.INPUT_TYPES()["required"]), ("images", "segment_json", "fps"))
        self.assertEqual(tuple(spoken.INPUT_TYPES()["required"]), ("images", "segment_json", "authored_shot", "fps"))
        self.assertEqual(tuple(spoken.INPUT_TYPES()["optional"]),
                         tuple(f"ref_{i}" for i in range(1, 10))
                         + ("preserve_on_ambiguity", "decoded_audio", "decoded_vad", "portrait_crop_only"))
        self.assertIs(spoken.INPUT_TYPES()["optional"]["portrait_crop_only"][1]["default"], False)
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

    def test_fading_device_repair_is_opt_in_and_only_changes_the_opening(self):
        clean = torch.full((20, 288, 160, 3), .55)
        device = clean[:12].clone()
        device[:, :10] = 0
        device[:, -6:] = 0
        for start in (10, 63, 116):
            device[:10, :10, start:start + 3] = .85
        images = torch.cat((device, clean))
        node = PPCVisualOnlyOpeningGuard()
        flag = {"repair_fading_device_prefix": True}
        plain = visual_metadata("The product slowly brightens.")
        fixed, count = node.apply(images, json.dumps(plain), 24, **flag)
        self.assertEqual(count, 12)
        self.assertTrue(torch.equal(fixed[:12], clean[:1].expand_as(fixed[:12])))
        self.assertTrue(torch.equal(fixed[12:], clean))
        self.assertFalse(node.INPUT_TYPES()["optional"]["repair_fading_device_prefix"][1]["default"])

        hard_device = device.clone()
        hard_device[-2:] = hard_device[0]
        for case, frames, meta, opts in (
            ("default", images, plain, {}),
            ("hard cut", torch.cat((hard_device, clean)), plain, flag),
            ("interior", torch.cat((clean[:9], device, clean)), plain, flag),
            ("authored title", images, visual_metadata("Open on a title card."), flag),
            ("authored recording", images, visual_metadata("Show the player interface."), flag),
            ("speech", images, {**plain, "visual_only": False, "text": "Hello."}, flag),
        ):
            with self.subTest(case=case):
                unchanged, count = node.apply(frames, json.dumps(meta), 24, **opts)
                self.assertIs(unchanged, frames)
                self.assertEqual(count, 0)

    def test_short_player_overlay_requires_same_scene_and_controls(self):
        # A persistent textured subject with a brief player UI, no cut.
        node = PPCVisualOnlyOpeningGuard()
        meta = visual_metadata("The light grows brighter to reveal the illustration.")
        clean = torch.full((24, 288, 160, 3), .47)
        clean[:, 75:175, 33:62] = .72
        clean[:, 95:121, 70:127] = .15
        frames = clean.clone()
        frames[:5, :10] = frames[:5, -6:] = 0
        for col in (12, 143):
            frames[:5, :10, col:col+3] = .88
        for col in (10, 74, 126):
            frames[:5, -6:, col:col+2] = .52
        frames[:5, 253:269, 23:142] = .94
        flag = {"repair_fading_device_prefix": True}
        original = frames.clone()
        fixed, n = node.apply(frames, json.dumps(meta), 24, **flag)
        self.assertEqual(n, 5)
        self.assertTrue(torch.equal(original, frames))
        self.assertTrue(torch.equal(fixed, clean))
        cut = frames.clone()
        cut[5:] = clean[5:].flip(2)
        no_bar = frames.clone()
        no_bar[:5, 253:269] = clean[:5, 253:269]
        no_icons = frames.clone()
        no_icons[:5, -6:] = 0
        flicker = frames.clone()
        flicker[7] = frames[0]
        for reason, sample, request, opts in (
            ("off", frames, meta, {}),
            ("unrelated next shot", cut, meta, flag),
            ("plain bars", no_bar, meta, flag),
            ("missing buttons", no_icons, meta, flag),
            ("not a prefix", flicker, meta, flag),
            ("speech", frames, {**meta, "text": "A"}, flag),
            ("continuation", frames, {**meta, "continuation": True}, flag),
            ("authored UI", frames, visual_metadata("Show playback controls."), flag),
            ("authored cut", frames, visual_metadata("A hard cut to the logo."), flag),
            ("document", frames, visual_metadata("A certificate."), flag),
            ("intentional card", frames, visual_metadata("A title card."), flag),
        ):
            with self.subTest(reason=reason):
                same, n = node.apply(sample, json.dumps(request), 24, **opts)
                self.assertIs(same, sample)
                self.assertEqual(n, 0)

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

    def test_authored_cut_repairs_only_matching_optional_photo(self):
        height, width, cut, count = 96, 64, 24, 5
        rows = torch.arange(height)[:, None]
        columns = torch.arange(width)[None, :]
        photo = torch.where(columns % 16 < 8, .83, .25).expand(height, width)
        photo = photo.unsqueeze(-1).repeat(1, 1, 3)
        after = torch.where(rows % 16 < 8, .66, .17).expand(height, width)
        after = after.unsqueeze(-1).repeat(1, 1, 3)
        images = torch.cat((torch.full((cut, height, width, 3), .58),
                            photo.repeat(count, 1, 1, 1),
                            after.repeat(31, 1, 1, 1)))
        guard = PPCVisualOnlyOpeningGuard()
        self.assertEqual(tuple(guard.INPUT_TYPES()["optional"]),
                         tuple(f"ref_{i}" for i in range(1, 10)) + ("confirm_reference_page", "repair_fading_device_prefix", "preserve_device_motion", "repair_offscreen_portrait", "repair_return_panel", "smooth_confirmed_prefix", "repair_single_flash"))
        self.assertFalse(guard.INPUT_TYPES()["optional"]["preserve_device_motion"][1]["default"])
        self.assertFalse(guard.INPUT_TYPES()["optional"]["confirm_reference_page"][1]["default"])

        def request(metadata):
            return json.dumps({"authored_shot_windows": [
                {"start": 0, "end": cut, "metadata": visual_metadata()},
                {"start": cut, "end": len(images), "metadata": metadata},
            ]})

        normal = visual_metadata()
        for field, value in (("check_cut_only", True), ("protected_frames", [0]),
                             ("locked_first_frame", True), ("authored_insert_enabled", True),
                             ("local_cut_frames", [1])):
            for i in (0, 1):
                packet = json.loads(request(normal))
                packet["authored_shot_windows"][i]["metadata"][field] = value
                untouched, removed = guard.apply(images, json.dumps(packet), 24, ref_3=photo.unsqueeze(0))
                self.assertIs(untouched, images)
                self.assertEqual(removed, 0)
        fixed, replaced = guard.apply(images, request(normal), 24, ref_3=photo.unsqueeze(0))
        self.assertEqual(replaced, count)
        self.assertEqual(fixed.shape, images.shape)
        self.assertTrue(torch.equal(fixed[:cut], images[:cut]))
        self.assertTrue(torch.equal(fixed[cut:cut + count], after.expand_as(fixed[cut:cut + count])))
        self.assertTrue(torch.equal(fixed[cut + count:], images[cut + count:]))
        for metadata, refs in (
            (normal, {}),
            (normal, {"ref_3": after.unsqueeze(0)}),
            (visual_metadata("Keep an intentional split-screen."), {"ref_3": photo.unsqueeze(0)}),
            ({**normal, "text": "Speaking at the cut."}, {"ref_3": photo.unsqueeze(0)}),
        ):
            with self.subTest(metadata=metadata, supplied=bool(refs)):
                out, replaced = guard.apply(images, request(metadata), 24, **refs)
                self.assertEqual(replaced, 0)
                self.assertIs(out, images)

    def test_optional_page_confirmation_needs_two_distinct_references(self):
        generator = torch.Generator().manual_seed(22)
        refs = [torch.rand((1, 48, 64, 3), generator=generator) for _ in range(2)]
        page = torch.cat(refs, dim=1)
        after = torch.rand((1, 96, 64, 3), generator=generator)
        # A weak preceding boundary should leave the legacy route untouched.
        images = torch.cat(((page * .96).repeat(24, 1, 1, 1),
                            page.repeat(5, 1, 1, 1), after.repeat(31, 1, 1, 1)))
        meta = visual_metadata()
        windows = [{"start": 0, "end": 24, "metadata": meta},
                   {"start": 24, "end": 60, "metadata": meta}]
        guard = PPCVisualOnlyOpeningGuard()
        prompt = json.dumps({"authored_shot_windows": windows})
        opts = {"ref_1": refs[0], "ref_2": refs[1]}
        fixed, count = guard.apply(images, prompt, 24, confirm_reference_page=True, **opts)
        self.assertEqual(count, 5)
        self.assertTrue(torch.equal(fixed[:24], images[:24]))
        self.assertTrue(torch.equal(fixed[24:29], after.expand_as(fixed[24:29])))
        self.assertTrue(torch.equal(fixed[29:], images[29:]))
        for flags in (opts, {"confirm_reference_page": True, "ref_1": refs[0], "ref_2": refs[0]},
                      {"confirm_reference_page": True, "ref_1": refs[0], "ref_2": after}):
            self.assertEqual(guard.apply(images, prompt, 24, **flags)[1], 0)
        for blocked in (visual_metadata("Keep an intentional split-screen."),
                        {**meta, "text": "A spoken line."}):
            windows[1]["metadata"] = blocked
            self.assertEqual(guard.apply(images, json.dumps({"authored_shot_windows": windows}), 24,
                                         confirm_reference_page=True, **opts)[1], 0)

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

    def test_group_spoken_prefix_requires_paired_silent_decoded_frames(self):
        ref = torch.zeros(1, 48, 32, 3)
        ref[:, :, :16] = 1
        images = torch.cat((torch.full((24, 48, 32, 3), .75), ref.repeat(3, 1, 1, 1),
                            torch.full((21, 48, 32, 3), .25)))
        group = {
            "submitted_authored_cut_group": True, "keep_start": 0, "keep_count": 48,
            "local_cut_frames": [0, 24], "authored_shot_windows": [
                {"start": 0, "end": 24, "metadata": {"shot": 0, "visual_only": True}},
                {"start": 24, "end": 48, "metadata": {"shot": 1, "text": "Hello.", "route_slot_1": 8}},
            ],
        }
        source = "[Shot 1]\nWalk outside.\n[Shot 2]\nTurn toward the camera."
        audio = {"waveform": torch.zeros(1, 2, 64000), "sample_rate": 32000}
        guard = PPCSpokenReferenceFrameGuard()

        def apply(*, frames=images, plan=group, script=source, pcm=audio, vad="1.4-1.8"):
            return guard.apply(frames, json.dumps(plan), script, 24,
                               decoded_audio=pcm, decoded_vad=vad, ref_1=ref)

        result, count = apply()
        self.assertEqual(count, 3)
        self.assertTrue(torch.equal(images[:24], result[:24]))
        self.assertTrue(torch.equal(images[27:], result[27:]))
        self.assertTrue(torch.equal(result[24:27], images[27:28].expand(3, -1, -1, -1)))
        noisy = dict(audio, waveform=audio["waveform"].clone())
        noisy["waveform"][:, 1, 32100] = .06
        cases = (
            {"vad": "0.95-1.02,1.4-1.8"}, {"vad": "1.15-1.8"}, {"vad": ""},
            {"pcm": noisy}, {"pcm": dict(audio, waveform=audio["waveform"][..., :48000])},
            {"script": source + " Use Picture 1 as the first frame."},
            {"plan": dict(group, authored_insert_windows=[{"shot": 1}])},
            {"plan": dict(group, keep_start=1)},
            {"frames": torch.cat((images[:23], ref, images[24:]))},
        )
        for case in cases:
            with self.subTest(kind=next(iter(case))):
                result, count = apply(**case)
                self.assertEqual(count, 0)
                self.assertIs(result, case.get("frames", images))

    @staticmethod
    def player():
        frame = torch.full((1, 96, 54, 3), .45)
        frame[:, :3] = 0
        frame[:, -3:] = 0
        frame[:, 1, 6:10] = .9
        frame[:, -2, 6:10] = .9
        return frame
