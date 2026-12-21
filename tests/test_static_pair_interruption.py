"""Synthetic static pairs. Test scope and timing without external assets."""
import json
import unittest
from unittest.mock import patch

import torch

from yunlu_nodes.silent_boundary_portrait import PPCStaticPairInterruption


class InterruptionTests(unittest.TestCase):
    def setUp(self):
        self.story = (
            "<Picture 1> depicts a glass jar.\nretention_analysis: No people or hands.\n"
            "[Shot 1] Medium view of <Picture 1>. Off-screen voiceover: <d>[Chinese]透明。</d>\n"
            "[Shot 2] Close-up of <Picture 1> from the same angle. No dialogue.\n"
            "overall_soundscape: room tone."
        )
        self.plan = json.dumps(dict(count=2, output_frames=96, segments=[
            dict(shot=i, segment_index=i, output_start=i * 48, keep_start=0, keep_count=48,
                 visual_only=bool(i), guide_enabled=False, continuation=False,
                 source_blocks=[] if i else [0], text="" if i else "透明。")
            for i in range(2)
        ]))
        self.node = PPCStaticPairInterruption()
        self.base = torch.rand(1, 96, 96, 3, generator=torch.Generator().manual_seed(8)) * .4
        self.clean = self.base.repeat(48, 1, 1, 1)
        self.shot = self.clean.clone()
        self.shot[17] += .5
        self.confirm = "yunlu_nodes.silent_boundary_portrait._isolated_face"

    def apply(self, a, b, enabled=True, story=None):
        return self.node.apply(b, a, story or self.story, self.plan, 24, enabled)


    def test_short_runs_static_only(self):
        options = dict(enabled=True, repair_pair_start=True, repair_both_interiors=True,
                       repair_edge_portraits=True, verify_close_portraits=True,
                       product_reference=self.base)
        self.assertIs(self.node.INPUT_TYPES()["optional"]["verify_short_runs"][1]["default"], False)
        def run(length, flag=True, story=None, plan=None):
            first = self.clean.clone()
            first[17:17+length] += .5
            return self.node.apply(self.clean, first, story or self.story, plan or self.plan, 24,
                                   verify_short_runs=flag, **options)

        def boxes(batch):
            side = min(batch.shape[1:3])
            return [[(.16*side,.11*side,.48*side)] if x.mean() > .5 else [] for x in batch]

        with patch('yunlu_nodes.silent_boundary_portrait._opening_portrait', return_value=True), \
                patch('yunlu_nodes.hand_opening.boxes', side_effect=boxes), \
                patch(self.confirm, return_value=False):
            for length in (2,3,4,5):
                a,b,n = run(length)
                self.assertEqual(n,length)
                self.assertTrue(torch.allclose(a,self.clean))
                self.assertIs(b,self.clean)
            for flag in (False, None, 1, 'true'):
                self.assertEqual(run(4,flag)[2],0)
            for length in (6,7,12):
                self.assertEqual(run(length)[2],0)
            for word in ('poster','flashback','insert','portrait','moving','transition','logo','label with artwork','label featuring a child'):
                self.assertEqual(run(4,story=self.story+' '+word)[2],0)
            for key in ('protected_frames','first_frame_enabled','last_frame_enabled','locked_first_frame',
                        'locked_last_frame','protected_ranges','authored_insert','reference_video'):
                for idx in (0,1):
                    plan = json.loads(self.plan)
                    plan['segments'][idx][key] = True
                    self.assertEqual(run(4,plan=json.dumps(plan))[2],0)
            with patch('yunlu_nodes.hand_opening.boxes',return_value=[]):
                self.assertEqual(run(4)[2],0)
            with patch('yunlu_nodes.silent_boundary_portrait._opening_portrait',return_value=False):
                self.assertEqual(run(4)[2],0)


    def test_disjoint_tail_detections(self):
        from yunlu_nodes.silent_boundary_portrait import _disjoint_print_hits
        def eligible(hits):
            with patch('cv2.CascadeClassifier') as mock:
                mock.return_value.detectMultiScale.side_effect = hits
                return _disjoint_print_hits(self.clean[:2])
        left = [(36, 40, 48, 48)]
        right = [(240, 172, 80, 80)]
        self.assertTrue(eligible([left, [], [], right, [], []]))
        self.assertTrue(eligible([[], left, [], [], right, []]))
        for seq in ([[], [], [], [], [], []], [left, [], [], [], [], []],
                    [left, [], [], left, [], []], [left, right, [], [], [], []],
                    [left, [], right, [], [], []], [left, [], [], right, [], right],
                    [left, [], [], right*2, [], []], [left, [], [], [(0, 0, 220, 220)], [], []]):
            self.assertFalse(eligible(seq))

    def test_static_history_required(self):
        from yunlu_nodes.silent_boundary_portrait import _stable_tail_witness
        def eligible(x):
            return _stable_tail_witness(self.shot[17:19], x, self.base, self.clean[0])
        with patch("yunlu_nodes.silent_boundary_portrait._opening_portrait", return_value=True) as clear, \
                patch("yunlu_nodes.silent_boundary_portrait._disjoint_print_hits", return_value=True) as flicker:
            self.assertTrue(eligible(self.clean))
            self.assertFalse(eligible(self.clean[:4]))
            for value in (1., float("nan"), float("inf")):
                changed = self.clean.clone()
                changed[-1, 10:15, 10:15] = value
                self.assertFalse(eligible(changed))
            flicker.return_value = False
            self.assertFalse(eligible(self.clean))
            flicker.return_value = True
            clear.side_effect = [True, False]
            self.assertFalse(eligible(self.clean))

    def test_two_detector_votes_and_margins(self):
        from yunlu_nodes.silent_boundary_portrait import _distant_votes
        sample = self.clean[:4].movedim(-1,1)
        def check(mode, prior=()):
            step = 0
            def detect(im, *args, **kwargs):
                nonlocal step
                index = step % 4
                step += 1
                w = im.shape[1]
                def box(x):
                    return (int(w*x), int(w*.25), int(w*.25), int(w*.25))
                if index >= 2:
                    return [box(.4)] if mode == 'margin' else []
                if mode == 'missing' and step > 12:
                    return []
                if mode == 'two':
                    return [box(.2), box(.6)]
                if mode == 'jump' and index:
                    return [box(.55)]
                return [box(.3)]
            with patch('cv2.CascadeClassifier') as mock:
                mock.return_value.detectMultiScale.side_effect = detect
                return _distant_votes(sample, 2, prior)
        self.assertTrue(check('clean'))
        self.assertTrue(check('clean', [(.3, .25, .25)]*6))
        self.assertFalse(check('clean', [(.4, .25, .25)]*6))
        for mode in ('margin', 'missing', 'two', 'jump'):
            self.assertFalse(check(mode))

    def test_distant_scope_and_quiet_skip(self):
        settings = dict(enabled=True, repair_pair_start=True, repair_both_interiors=True,
                        repair_edge_portraits=True, verify_close_portraits=True,
                        product_reference=self.base, verify_short_runs=True)
        self.assertIs(self.node.INPUT_TYPES()['optional']['verify_distant_runs'][1]['default'], False)
        def apply(x, flag, story=None):
            return self.node.apply(self.clean, x, story or self.story, self.plan, 24,
                                   verify_distant_runs=flag, **settings)
        with patch('yunlu_nodes.silent_boundary_portrait._short_portrait_run') as branch:
            self.assertEqual(apply(self.clean, True)[2], 0)
            branch.assert_not_called()
        shot = self.clean.clone()
        shot[18:22] += .55
        with patch('yunlu_nodes.silent_boundary_portrait._opening_portrait',return_value=True), \
                patch('yunlu_nodes.hand_opening.boxes',return_value=[[]]*10), \
                patch('yunlu_nodes.silent_boundary_portrait._distant_votes',return_value=True) as verify:
            for flag in (1, None, False, 'true'):
                self.assertEqual(apply(shot, flag)[2], 0)
            for text in (' portrait', ' flashback', ' person', ' first frame', ' tilt', ' zoom'):
                self.assertEqual(apply(shot, True, self.story + text)[2], 0)
            verify.assert_not_called()
            first, second, count = apply(shot, True)
            self.assertEqual(count, 4)
            self.assertIs(second, self.clean)
            self.assertTrue(torch.allclose(first,self.clean))
            verify.assert_called_once()

    def test_opt_in_only(self):
        self.assertIs(self.node.INPUT_TYPES()["required"]["enabled"][1]["default"], False)
        for flag in (1, 0, False, "true", None):
            self.assertIs(self.apply(self.shot, self.clean, flag)[0], self.shot)

    def test_each_shot(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV required")
        with patch(self.confirm, return_value=True):
            for slot in (0, 1):
                for count in (1, 2, 3):
                    pair = [self.clean, self.clean]
                    pair[slot] = self.clean.clone()
                    pair[slot][17:17+count] += .5
                    outcome = self.apply(*pair)
                    self.assertEqual(outcome[2], count)
                    self.assertTrue(torch.equal(outcome[slot], self.clean))
                    self.assertIs(outcome[1-slot], self.clean)
                    self.assertFalse(torch.equal(pair[slot], self.clean))

    def test_independent_interiors_require_explicit_opt_in(self):
        self.assertIs(self.node.INPUT_TYPES()["optional"]["repair_both_interiors"][1]["default"], False)

        def run(flag, story=self.story):
            return self.node.apply(other, self.shot, story, self.plan, 24,
                                   enabled=True, repair_both_interiors=flag)

        other = self.clean.clone()
        other[29:32] += .5
        with patch(self.confirm, return_value=True):
            for flag in (False, 1, "true", None):
                self.assertEqual(run(flag)[2], 0)
            first, second, count = run(True)
            self.assertEqual(count, 4)
            self.assertTrue(torch.equal(first, self.clean))
            self.assertTrue(torch.equal(second, self.clean))
            self.assertFalse(torch.equal(other, self.clean))
            self.assertFalse(torch.equal(self.shot, self.clean))
            for item in ("poster", "jump cut", "mirror", "fast pan", "title card"):
                self.assertEqual(run(True, self.story.replace("jar", item))[2], 0)
        with patch(self.confirm, return_value=False):
            self.assertEqual(run(True)[2], 0)

    def test_protected(self):
        with patch(self.confirm, return_value=True):
            for term in ("poster", "zoom", "photograph", "mirror", "push", "title card",
                         "fast pan", "jump cut", "picture in picture", "flashback", "first frame"):
                story = self.story.replace("jar", term)
                self.assertIs(self.apply(self.shot, self.clean, story=story)[0], self.shot)

    def test_no_confirmation_and_multiple(self):
        with patch(self.confirm, return_value=False):
            self.assertEqual(self.apply(self.shot, self.clean)[2], 0)
        with patch(self.confirm, return_value=True):
            for x in (self.shot, self.clean):
                self.assertEqual(self.apply(x, x)[2], 0)
            burst = self.shot.clone()
            burst[30] += .5
            self.assertIs(self.apply(burst, self.clean)[0], burst)

    def test_edges_and_motion(self):
        with patch(self.confirm, return_value=True):
            for a, b in ((0, 1), (46, 47), (12, 16), (22, 48)):
                x = self.clean.clone()
                x[a:b] += .5
                self.assertIs(self.apply(x, self.clean)[0], x)
            x = self.shot.clone()
            x[18:] += .1
            self.assertIs(self.apply(x, self.clean)[0], x)

    def test_two_interior_portraits_are_checked_independently(self):
        self.assertIs(self.node.INPUT_TYPES()["optional"]["repair_repeated_portraits"][1]["default"], False)
        pair = self.shot.clone()
        pair[32:34] += .5
        def run(x, flag=True, story=None, plan=None):
            return self.node.apply(self.clean, x, story or self.story, plan or self.plan, 24, enabled=True,
                                   repair_both_interiors=True, repair_repeated_portraits=flag,
                                   product_reference=self.base)
        with patch(self.confirm, return_value=True):
            for flag in (False, 1, None, "true"):
                self.assertIs(run(pair, flag)[0], pair)
            first, second, n = run(pair)
            self.assertEqual(n, 3)
            self.assertTrue(torch.equal(first, self.clean))
            self.assertIs(second, self.clean)
            self.assertFalse(torch.equal(first, pair))
            for word in ("tracking", "portrait", "flash", "printed", "zoom"):
                self.assertIs(run(pair, story=self.story + " " + word)[0], pair)
            for protect in ("locked_first_frame", "protected_ranges", "last_frame_enabled", "guide_video"):
                plan = json.loads(self.plan)
                plan["segments"][0][protect] = True
                self.assertIs(run(pair, plan=json.dumps(plan))[0], pair)
            near = self.shot.clone()
            near[23] += .5
            self.assertIs(run(near)[0], near)
            head = self.shot.clone()
            head[0] += .5
            self.assertIs(run(head)[0], head)
        with patch(self.confirm, side_effect=[True, False]):
            self.assertIs(run(pair)[0], pair)

    def test_static_edges_require_independent_confirmation(self):
        self.assertIs(self.node.INPUT_TYPES()["optional"]["repair_edge_portraits"][1]["default"], False)
        def run(x, flag=True, story=None, plan=None, ref=None):
            return self.node.apply(self.clean, x, story or self.story, plan or self.plan, 24, enabled=True,
                                   product_reference=self.base if ref is None else ref, repair_edge_portraits=flag)
        target = "yunlu_nodes.silent_boundary_portrait._opening_portrait"
        with patch(target, return_value=True), patch("yunlu_nodes.prefix_motion.smooth_prefix",
                                                    side_effect=lambda x, n, fallback, **kw: fallback):
            for pos in (1, 46, 47):
                x = self.clean.clone()
                x[pos] += .5
                for flag in (False, "true", 1, None):
                    self.assertIs(run(x, flag)[0], x)
                a, b, count = run(x)
                self.assertEqual(count, 1)
                self.assertTrue(torch.equal(a, self.clean))
                self.assertIs(b, self.clean)
                self.assertFalse(torch.equal(a, x))
                for word in ("zoom", "printed", "last", "closing", "transition", "fade", "portrait"):
                    self.assertIs(run(x, story=self.story + " " + word)[0], x)
                for key in ("locked_first_frame", "last_frame_enabled", "protected_frames", "guide_image",
                            "locked_last_frame", "reference_video", "authored_insert"):
                    plan = json.loads(self.plan)
                    plan["segments"][1][key] = True
                    self.assertIs(run(x, plan=json.dumps(plan))[0], x)
                self.assertIs(run(x, ref=self.clean)[0], x)
            x[-3] += .015
            self.assertIs(run(x)[0], x)
            cut = self.clean.clone()
            cut[-2:] += .5
            self.assertIs(run(cut)[0], cut)
        x = self.clean.clone()
        x[-1] += .5
        with patch(target, return_value=False):
            self.assertIs(run(x)[0], x)

    def test_edge_does_not_hide_other_interior_or_retime_clean_frames(self):
        edge = self.clean.clone()
        edge[-2] += .5
        with patch("yunlu_nodes.silent_boundary_portrait._opening_portrait", return_value=True), \
                patch(self.confirm, return_value=True):
            first, second, n = self.node.apply(self.shot, edge, self.story, self.plan, 24,
                                               enabled=True, product_reference=self.base,
                                               repair_edge_portraits=True)
            self.assertEqual(n, 2)
            self.assertTrue(torch.equal(first, self.clean))
            self.assertTrue(torch.equal(second, self.clean))
            self.assertTrue(torch.equal(first[-1], edge[-1]))
            self.assertFalse(torch.equal(edge, first))
            self.assertFalse(torch.equal(self.shot, second))

    def test_close_face_requires_two_extra_matching_scales(self):
        from yunlu_nodes.silent_boundary_portrait import _isolated_face
        self.assertIs(self.node.INPUT_TYPES()["optional"]["verify_close_portraits"][1]["default"], False)
        empty = [[], [], [], [], []]
        def hit(size):
            return [[], [], [(round(.21*size), round(.2*size), round(.56*size))], [], []]
        def run(flag, a, b):
            with patch("yunlu_nodes.hand_opening.boxes", side_effect=[empty, hit(384), empty, a, b]):
                return _isolated_face(self.shot, 17, 18, flag)
        self.assertTrue(run(True, hit(512), hit(640)))
        for flag in (False, None, 1, "true"):
            self.assertFalse(run(flag, hit(512), hit(640)))
        self.assertFalse(run(True, empty, hit(640)))
        self.assertFalse(run(True, hit(512), empty))
        shifted = hit(640)
        shifted[2] = [(256, 130, 358)]
        self.assertFalse(run(True, hit(512), shifted))
        neighbor = hit(512)
        neighbor[3] = neighbor[2]
        self.assertFalse(run(True, neighbor, hit(640)))

    def test_reference_texture_requires_stable_source_match(self):
        import numpy as np
        from yunlu_nodes.silent_boundary_portrait import _reference_texture
        image = np.random.default_rng(734).integers(0, 256, (512, 320, 3), dtype=np.uint8)
        one = (10, 25, image[25:66, 10:51])
        two = (10, 25, image[25:65, 10:50])
        self.assertTrue(_reference_texture([one, two], image))
        self.assertFalse(_reference_texture([one, two], 255-image))
        self.assertFalse(_reference_texture([one], image))
        for other in ((15, 25, two[2]), (10, 25, two[2][:-2]), (10, 25, 255-two[2])):
            self.assertFalse(_reference_texture([one, other], image))
        flat = (0, 0, image[:40, :40]*0)
        self.assertFalse(_reference_texture([flat, flat], image*0))

    def test_protected_faces_still_block_texture_exception(self):
        from yunlu_nodes.silent_boundary_portrait import _opening_portrait
        frames = torch.rand(4, 128, 128, 3)
        hit = [(42, 42, 48, 48)]
        def run(flag, detections):
            with patch("cv2.CascadeClassifier") as detector, patch(
                    "yunlu_nodes.silent_boundary_portrait._reference_texture", return_value=True
            ), patch("yunlu_nodes.hand_opening.boxes", return_value=[[(80, 90, 82)]]):
                detector.return_value.detectMultiScale.side_effect = detections+[[]]*12
                return _opening_portrait(frames, frames[:1], 1, texture=flag)
        self.assertTrue(run(True, [[], hit, hit]))
        for flag in (False, 1, "true", None):
            self.assertFalse(run(flag, [[], hit, hit]))
        for idx in (0, 3, 4, 5, 6, 7, 8, 9):
            sequence = [[], hit, hit]+[[]]*7
            sequence[idx] = hit
            self.assertFalse(run(True, sequence))
        self.assertFalse(run(True, [[], hit*2, hit]))
        self.assertFalse(run(True, [[], [(42, 42, 144, 144)], hit]))
