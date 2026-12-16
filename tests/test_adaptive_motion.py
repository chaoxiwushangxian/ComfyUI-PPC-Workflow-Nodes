import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch
from yunlu_nodes import adaptive_motion as am
from yunlu_nodes import reference_fragment as rf


class Adaptive(unittest.TestCase):
    def setUp(self):
        self.reason = {'local_error': 124}
        rng = np.random.default_rng(18)
        texture = cv2.GaussianBlur(rng.integers(35, 220, (160, 192, 3), np.uint8), (7, 7), 1.3)
        self.x = torch.tensor(np.stack([np.roll(texture, j*2, 1) for j in range(31)])).float()/255

    def test_scope(self):
        for n in (1, 4):
            self.assertIsNone(am.recover(self.x, n, self.reason)[0])
        for x in (self.x[:23], self.x[..., :2], self.x*0, self.x+1, self.x*float('nan')):
            self.assertIsNone(am.recover(x, 2, self.reason)[0])
        for reason in ('static_or_cut', 'range', 'motion', []):
            self.assertIsNone(am.recover(self.x, 2, reason)[0])

    def test_cut_fade_and_flash(self):
        for mode in range(3):
            x = self.x.clone()
            if mode == 0:
                x[13:] = 0
            elif mode == 1:
                x = x*.6 + torch.linspace(0, .35, len(x))[:, None, None, None]
            else:
                x[15, :32, :32] = 0
            with patch.object(am, 'pair', side_effect=AssertionError):
                self.assertIsNone(am.recover(x, 3, self.reason)[0])

    def test_default_off(self):
        self.assertFalse(rf.PPCFragmentStage.INPUT_TYPES()['optional']['adaptive_motion'][1]['default'])
        for protected, enabled in ((False, False), (True, True)):
            p = rf.Pending(self.x, None, {'segment_index': 1}, '', [(0,2,2,'hand_opening')],
                           protected, motion=True, adaptive_motion=enabled)
            with patch('yunlu_nodes.motion.prefix', return_value=(None, self.reason)), patch.object(am,'recover',side_effect=AssertionError):
                y = rf.render(p, [], {'fixed': []})
                self.assertTrue(torch.equal(y[2:], self.x[2:]))

    def test_smooth(self):
        for n in (2,3):
            x = self.x + .0001
            orig = x.clone()
            frames, report = am.recover(x, n, self.reason)
            self.assertIsNotNone(frames)
            self.assertEqual(len(report['pairs']), n)
            self.assertLessEqual(len(frames),24)
            self.assertTrue(torch.equal(orig,x))
            keep = [k for k in range(len(frames)) if k not in
                    [j+i+1 for i,j in enumerate(report['pairs'])]]
            self.assertTrue(torch.equal(frames[keep], orig[n:len(frames)]))

    def test_caption(self):
        v = np.full((23, 240, 240, 3), 125, np.uint8)
        v[2:, 180:192, 80:160] = 0
        v[2:, 181:191, 81:159:2] = 255
        x = torch.tensor(np.concatenate([v[:2],v])).float()/255
        out = x[2:14].clone()
        self.assertTrue(am._pin_onset(out,x,v,2))
        self.assertTrue(torch.equal(out[:5],x[:5]))
        v[9:] = 125
        self.assertFalse(am._pin_onset(out,x,v,2))

    def test_error_uses_original_repair(self):
        p = rf.Pending(self.x, None, {'segment_index': 1}, '', [(0,2,2,'hand_opening')],
                       False, motion=True, adaptive_motion=True)
        report = {'fixed': []}
        with patch('yunlu_nodes.motion.prefix',return_value=(None,self.reason)), patch.object(am,'recover',side_effect=RuntimeError):
            y = rf.render(p, [], report)
        self.assertEqual(report['adaptive_skipped'], 'RuntimeError')
        self.assertTrue(torch.equal(y[2:],self.x[2:]))
        self.assertTrue(torch.equal(y[:2],self.x[2:3].expand_as(y[:2])))

    def test_short(self):
        for k in range(24,30):
            for n in (2,3):
                x=self.x[:k].clone()
                frames, report=am.recover(x,n,self.reason)
                self.assertIsNotNone(frames)
                self.assertLess(len(frames),k)
                self.assertTrue(torch.equal(x,self.x[:k]))
                self.assertEqual(len(report['pairs']),n)
                for i in (0,1,2):
                    v=x.clone()
                    if i==0:v[12:]=0
                    elif i==1:v[14,:32,:32]=0
                    else:v=v*.6+torch.linspace(0,.35,k)[:,None,None,None]
                    self.assertIsNone(am.recover(v,n,self.reason)[0])

    def test_short_stays_inside_opt_in_and_preserves_timeline(self):
        for length in (24, 29):
            original = self.x[:length].clone()
            for n in (2, 3):
                for enabled, protected in ((True, False), (False, False), (True, True)):
                    p = rf.Pending(original, None, {'segment_index': 1}, '',
                                   [(0, n, n, 'hand_opening')], protected,
                                   motion=True, adaptive_motion=enabled)
                    report = {'fixed': []}
                    with patch('yunlu_nodes.motion.prefix', return_value=(None, self.reason)):
                        y = rf.render(p, [], report)
                    self.assertEqual(y.shape, original.shape)
                    self.assertTrue(torch.equal(original, self.x[:length]))
                    if not enabled or protected:
                        self.assertTrue(torch.equal(y[n:], original[n:]))
                        self.assertTrue(torch.equal(y[:n], original[n:n+1].expand_as(y[:n])))
                        continue
                    indices = report['motion'][1]['pairs']
                    inserted = {j+i+1 for i, j in enumerate(indices)}
                    retained = [k for k in range(length) if k not in inserted]
                    self.assertEqual(len(inserted), n)
                    self.assertTrue(torch.equal(y[retained], original[n:]))
                    self.assertTrue(torch.equal(y[-1], original[-1]))

    def test_long_path_never_uses_short_interpolator(self):
        with patch.object(am, 'short_pair', side_effect=AssertionError):
            for length in (30, 31):
                self.assertIsNotNone(am.recover(self.x[:length], 3, self.reason)[0])

    def test_untrustworthy_short_frames_reject_before_flow(self):
        with patch.object(am, 'short_pair', side_effect=AssertionError):
            for length in (24, 29):
                x = self.x[:length]
                for bad in (x*0, x*float('nan'), x+1, x[:, :80], x[..., :2]):
                    self.assertIsNone(am.recover(bad, 3, self.reason)[0])
