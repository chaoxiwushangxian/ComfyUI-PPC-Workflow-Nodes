import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from yunlu_nodes import offscreen_portrait as guard
from yunlu_nodes.visual_opening_guard import PPCVisualOnlyOpeningGuard


class TestPortrait(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seg = dict(visual_only=False, first_frame_enabled=False, carry_image=False,
                       continuation=False, guide_enabled=False, c1_authored_cut_v1=True,
                       text="Narration", source_blocks=[1], keep_count=56, keep_start=0,
                       output_start=60, prompt="[Shot 1] Close-up. Off-screen voiceover. Face stays out of frame.")
        a, b = np.random.default_rng(123).integers(0, 256, (2, 12, 12, 3), dtype=np.uint8)
        cls.frames = np.repeat(np.stack([a]*4+[b]*52), 8, axis=1).repeat(8, axis=2)
        cls.images = torch.from_numpy(cls.frames).float()/255

    def test_source_guidance_and_transition(self):
        for key in ("reference_video", "source_video", "guide_video", "guide_image", "transition"):
            with self.subTest(key=key):
                for value in (True, "fade", [1]):
                    self.assertFalse(guard.eligible(dict(self.seg, **{key: value}), 24, 56))
                for value in (None, False, ""):
                    self.assertTrue(guard.eligible(dict(self.seg, **{key: value}), 24, 56))

    def test_opt_in(self):
        node = PPCVisualOnlyOpeningGuard()
        self.assertFalse(node.INPUT_TYPES()['optional']['repair_offscreen_portrait'][1]['default'])
        with patch.object(guard, '_face_sizes', return_value=[.6]*4+[0]*6) as detect:
            for flag in [False, 1, 'true', None]:
                out, k = node.apply(self.images, json.dumps(self.seg), 24, repair_offscreen_portrait=flag)
                self.assertIs(out, self.images)
                self.assertEqual(k, 0)
            detect.assert_not_called()
            out, k = node.apply(self.images, json.dumps(self.seg), 24, repair_offscreen_portrait=True)
            self.assertEqual(k, 4)
            self.assertEqual(out.shape, self.images.shape)
            self.assertTrue(torch.equal(out[0], self.images[4]))
            self.assertTrue(torch.equal(out[-1], self.images[-1]))
            self.assertEqual(guard.repair(out, self.seg, 24)[1], 0)

    def test_scope(self):
        for key in ('first_frame_enabled','guide_enabled','continuation','visual_only','carry_image',
                    'last_frame_enabled','boundary_image_inherit','authored_insert_windows',
                    'authored_shot_windows','raw_passthrough','internal_split_origin'):
            self.assertFalse(guard.eligible(dict(self.seg, **{key:True}), 24, 56))
        for key in self.seg:
            self.assertFalse(guard.eligible({k:v for k,v in self.seg.items() if k!=key},24,56))
        self.assertFalse(guard.eligible(self.seg,24,55))

    def test_authored(self):
        for phrase in ('certificate','portrait','first frame','illustration','reflection',
                       'picture-in-picture','[Shot 2]','定格','<d>'):
            self.assertFalse(guard.eligible(dict(self.seg,prompt=self.seg['prompt']+' '+phrase),24,56))

    def test_speech_not_instruction(self):
        text = '[Shot 1] <d>Close-up. Off-screen voiceover. Face remains out of frame.</d>'
        self.assertFalse(guard.eligible(dict(self.seg,prompt=text),24,56))

    def test_no_detection(self):
        for result in ([], [.2]*4+[0]*6, [.6]*10, [.6]*3+[0]*7):
            with patch.object(guard,'_face_sizes',return_value=result):
                self.assertEqual(guard.detect_prefix(self.frames,24),0)

    def test_missing_classifier(self):
        with patch.object(guard,'_face_sizes',side_effect=AttributeError):
            self.assertIs(guard.repair(self.images,self.seg,24)[0],self.images)

    def test_motion_and_long_or_single_frame(self):
        a, b = self.frames[0], self.frames[-1]
        with patch.object(guard,'_face_sizes') as detect:
            for frames in ([a]+[b]*55, [a]*6+[b]*50, [a,b]*28, [a]*56,
                           [a]*4+[b,a]+[b]*50, [a]*4+[(a/2+b/2).astype(np.uint8)]+[b]*51):
                self.assertEqual(guard.detect_prefix(np.stack(frames),24),0)
            detect.assert_not_called()

    def test_single_flash_requires_confirmation_and_opt_in(self):
        node = PPCVisualOnlyOpeningGuard()
        self.assertIs(node.INPUT_TYPES()["optional"]["repair_single_flash"][1]["default"], False)
        arr = self.images.clone()
        arr[1:] = self.images[-1]
        with patch.object(guard, "detect_prefix", return_value=0) as detect:
            for flag in (False, None, 1, "true", True):
                node.apply(arr, json.dumps(self.seg), 24, repair_offscreen_portrait=True,
                           smooth_confirmed_prefix=True, repair_single_flash=flag)
                self.assertIs(detect.call_args.kwargs["single"], flag is True)
            for key in ("locked_first_frame", "protected_frames", "authored_insert", "source_video",
                        "transition", "guide_image", "action_provenance"):
                guard.repair(arr, dict(self.seg, **{key: True}), 24, single=True)
                self.assertIs(detect.call_args.kwargs["single"], False)

    def test_action_provenance(self):
        valid = "Close-up. Off-screen voiceover."
        with patch.object(guard, "detect_prefix", return_value=0) as detect:
            for original, ok in [(valid, True), ("Close-up of a host.", False),
                                 (valid+" A portrait.", False), (None, False)]:
                row = dict(source_block=1, original_action=original, reference_mapped_action=valid)
                guard.repair(self.images, dict(self.seg, action_provenance=[row]), 24, single=True)
                self.assertEqual(bool(detect.call_args.kwargs["single"]), ok)

    def test_single_preserves_original_when_motion_rejected(self):
        node = PPCVisualOnlyOpeningGuard()
        with patch.object(guard, "detect_prefix", return_value=1), patch(
                "yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.images):
            result, n = node.apply(self.images, json.dumps(self.seg), 24, repair_offscreen_portrait=True,
                                   smooth_confirmed_prefix=True, repair_single_flash=True)
            self.assertIs(self.images, result)
            self.assertEqual(n, 0)

    def test_single_two_cascades(self):
        import cv2
        a = self.frames[0].copy()
        b = self.frames[-1].copy()
        frames = np.stack([a]+[b]*55)
        with patch.object(guard, "_face_sizes", return_value=[.6]+[0]*6), patch.object(
            cv2, "CascadeClassifier"
        ) as classifier:
            detect = classifier.return_value.detectMultiScale
            detect.side_effect = [[(1, 1, 56, 56)]] + [[]]*12
            self.assertEqual(guard.detect_prefix(frames, 24, single=True), 1)
            for hits in ([], [(1, 1, 29, 29)], [(1, 1, 56, 56)]*2):
                detect.side_effect = [hits]
                self.assertEqual(guard.detect_prefix(frames, 24, single=True), 0)
            detect.side_effect = [[(1, 1, 56, 56)]]*2
            self.assertEqual(guard.detect_prefix(frames, 24, single=True), 0)

    def test_hand_scope_requires_both_actions(self):
        action = "Both hands hold the item in close-up."
        row = dict(original_action=action, reference_mapped_action=action)
        s = dict(prompt="[Shot 1] " + action, action_provenance=[row])
        self.assertTrue(guard._two_hand_closeup(s))
        for bad in ("<d>Both hands</d>", "Two hands show a portrait.", "A speaker.", None):
            for key in row:
                self.assertFalse(guard._two_hand_closeup(dict(s, action_provenance=[dict(row, **{key:bad})])))
        self.assertFalse(guard._two_hand_closeup(dict(s, prompt="[Shot 1] A speaker.")))

    def test_medium_return_veto(self):
        import cv2
        with patch.object(cv2, "CascadeClassifier") as classifier:
            detect = classifier.return_value.detectMultiScale
            detect.side_effect = [[], [(7, 9, 30, 30)]]
            self.assertFalse(guard._clear_following(self.frames[:7], (0,0,60,60), [[]]*6, True))
            self.assertEqual(detect.call_count, 2)

    def test_texture_needs_overlay_paired_eyes_and_stable_track(self):
        import cv2
        seq = np.full((7, 320, 200, 3), 110, dtype=np.uint8)
        box = (40, 70, 120, 120)
        track = [[(69, 55, 62, 62)]]*6
        with patch.object(cv2, "CascadeClassifier") as classifier:
            detect = classifier.return_value.detectMultiScale
            self.assertFalse(guard._confirm_texture(seq, box, track))
            seq[:, 72:83, 76:126] = 0
            seq[:, 74:81, 78:124:3] = 240
            self.assertFalse(guard._clear_following(seq,box,track,False))
            self.assertFalse(guard._confirm_texture(seq, box, track[:-1]+[[(100, 55, 62, 62)]]))
            self.assertFalse(guard._confirm_texture(seq, box, [[box]]*6))
            detect.assert_not_called()
            pair = [(62, 100, 20, 20), (110, 100, 20, 20)]
            detect.side_effect = [pair]+[[]]*6
            self.assertTrue(guard._clear_following(seq, box, track, True))
            for bad in ([pair[:1]], [pair,[],pair], [[]], [pair+pair]):
                detect.side_effect = bad
                self.assertFalse(guard._confirm_texture(seq, box, track))

    def test_secondary_face_veto(self):
        import cv2
        frames = np.full((7, 320, 200, 3), 110, dtype=np.uint8)
        base = (69, 55, 62, 62)
        for ids in (range(6), [1]):
            tracks = [[base] for i in range(6)]
            for i in ids:
                tracks[i].append((5+22*i, 195, 32, 32))
            self.assertFalse(guard._secondary_clear(frames, tracks))
        near = (84, 130, 28, 28)
        for ids in ([2], [0,1,2,4], [0,1,2]):
            tracks = [[base, near] if i in ids else [base] for i in range(6)]
            self.assertFalse(guard._secondary_clear(frames, tracks))
        with patch.object(cv2, "CascadeClassifier") as classifier:
            detector = classifier.return_value.detectMultiScale
            detector.return_value = []
            tracks = [[base, near] for i in range(6)]
            self.assertTrue(guard._secondary_clear(frames, tracks))
            tracks[-1][1] = (89, 130, 28, 28)
            self.assertFalse(guard._secondary_clear(frames, tracks))
            tracks[-1][1] = near
            detector.return_value = [(51, 53, 68, 68)]
            self.assertFalse(guard._secondary_clear(frames, tracks))

    def test_reject_moving_or_transient_second_face_end_to_end(self):
        seq = np.full((7, 320, 200, 3), 110, dtype=np.uint8)
        seq[:, 72:83, 76:126] = 0
        seq[:, 74:81, 78:124:3] = 240
        for ids in ([1], range(6)):
            for x, y in ((5, 195), (73, 125)):
                tracks = [[(69, 55, 62, 62)] for _ in range(6)]
                for i in ids:
                    tracks[i].append((x+4*i, y, 28, 28))
                self.assertFalse(guard._clear_following(seq, (40,70,120,120), tracks, True))

    def test_authored_intro_is_preserved_before_detection(self):
        node = PPCVisualOnlyOpeningGuard()
        intros = (
            '开场保留人物照片。', '以模特照开头。', '片头闪过一张照片。',
            '先展示讲述人的脸再切商品。', '闪切到商品。',
            'Start with a photo of the host.', 'Beginning with a headshot.',
            'Show the speaker’s face first.', 'Cut from her face to the product.',
            'Do not zoom. Open on the presenter.',
        )
        with patch.object(guard, '_face_sizes') as detect:
            for intro in intros:
                seg = dict(self.seg, prompt=self.seg['prompt'] + ' ' + intro)
                with self.subTest(intro=intro):
                    self.assertFalse(guard.eligible(seg, 24, 56))
                    result, count = node.apply(self.images, json.dumps(seg), 24,
                                               repair_offscreen_portrait=True)
                    self.assertIs(result, self.images)
                    self.assertEqual(count, 0)
            detect.assert_not_called()

    def test_negative_intro_and_quoted_dialogue_still_allow_detection(self):
        for text in ('开头禁止露脸。', '不要先放人物照。', '包装盒有照片。', '先生递来一张照片。',
                     'Do not start with a photo of the host.', 'Never open on the host.',
                     'Avoid showing the speaker’s face.', 'Don’t open on the host.',
                     '<d>开场保留人物照片。</d>', '<d>Start with a photo of the host.</d>'):
            seg = dict(self.seg, prompt=self.seg['prompt'] + ' ' + text)
            with self.subTest(text=text), patch.object(guard, '_face_sizes',
                                                       return_value=[.6]*4+[0]*6):
                self.assertTrue(guard.eligible(seg, 24, 56))
                self.assertEqual(guard.repair(self.images, seg, 24)[1], 4)
