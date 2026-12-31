"""Synthetic contract tests. No network, checkpoints or external media."""
import json
import math
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from test_native_pause_anchor import Model, VAE
from test_refine_turn_isolation import fixture, seal
from yunlu_nodes.native_speaker_windows import pause_feedback as fb
from yunlu_nodes.native_speaker_windows.pause_anchor import PPCNativePauseAnchor, PPCNativePauseReport


class High(Model):
    def add_wrapper_with_key(self, where, key, fn):
        assert where == 'outer'
        self.run = fn


class Decoder(VAE):
    def decode(self, x):
        assert x.shape == (1, 32, 2, 802) and (x == .5).all()
        torch.rand(4)
        wave = torch.zeros((1, 641600, 2))
        for a, b in ((19, 110), (184, 264), (367, 425), (535, 680)):
            wave[:, a*800:b*800] = .08
        return wave


class Feedback(unittest.TestCase):
    def setUp(self):
        self.shape = (1, 32, 2, 802)
        self.x = torch.ones(1, 1, 96 + math.prod(self.shape))
        self.lat = dict(samples=NS(is_nested=True, unbind=lambda: (None, torch.zeros(self.shape))))
        net = NS(latent_shapes=[(1, 24, 1, 1, 4), self.shape],
                 process_latent_in=lambda x: 2*x, process_latent_out=lambda x: x/2)
        self.args = dict(denoised=self.x, model=net)

    def setup_models(self, mode='dual_gaps_v1', guard='[]', **kw):
        plan, _, _ = fixture()
        del plan['plan_hash']
        one, _, two = [e['local_prompt'] for e in plan['events']]
        silence = 'Silence.'
        edges = [0, 10, 84, 106, 170, 216, 270, 319, 431, 481]
        lines = [silence, one, silence, two, silence, one, silence, two, silence]
        plan.update(frame_count=481, events=[
            dict(event_index=i+1, start_frame=a, end_frame=b, end_frame_exclusive=b,
                 local_prompt=lines[i]) for i, (a, b) in enumerate(zip(edges, edges[1:]))])
        seal(plan, 'plan_hash')
        binding = seal(dict(task='ref2va', plan_hash=plan['plan_hash'], text_len=18,
                            query_route=plan['query_route'], layout_contract=dict(
                                segments=[(0, 2, 'ref_audio'), (2, 6, 'ref_audio')]),
                            events=[dict(event_index=i+1, text_key_start=2*i,
                                         text_key_end=2*i+2) for i in range(9)]), 'binding_hash')
        with patch.dict(sys.modules, {'comfy': NS(), 'comfy.patcher_extension':
                                     NS(WrappersMP=NS(OUTER_SAMPLE='outer'))}):
            return PPCNativePauseAnchor().apply(Model(binding), High(binding), plan, self.lat,
                                                 Decoder(), 'both', guard, feedback_mode=mode, **kw)

    def test_full_cycle_and_opt_out(self):
        padding = '[[0,3.5],[4.4,7.4],[8.4,11.5],[12.5,18]]'
        a, b, baseline = self.setup_models('off', padding)
        _, rolled_back, off = self.setup_models('off', plan_padding_seconds=padding)
        self.assertFalse(hasattr(rolled_back, 'run'))
        self.assertEqual(off['mask40Hz'], baseline['mask40Hz'])
        self.assertFalse(hasattr(b, 'run'))
        self.assertNotIn('feedback', baseline)
        l, h, tr = self.setup_models(plan_padding_seconds=padding)
        self.assertEqual(tr['mask40Hz'], baseline['mask40Hz'])
        for _ in range(9):
            self.assertTrue(torch.equal(l.hooks[0](self.args), a.hooks[0](self.args)))
        rng = torch.random.get_rng_state()
        def execute(val):
            for _ in range(3):
                y = h.hooks[0](self.args)
                self.assertTrue(torch.equal(y[..., :96], self.x[..., :96]))
                self.assertTrue((y[..., 96:].view(self.shape)[..., 450:458] == .5).all())
            return val
        self.assertEqual(h.run(execute, val=17), 17)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue((self.x == 1).all())
        doc = json.loads(PPCNativePauseReport().report(tr, self.lat)[0])
        self.assertEqual(doc['feedback']['state'], 'applied')
        self.assertEqual(doc['mask40Hz'][450:458], [0.]*8)
        self.assertNotIn('local_prompt', str(doc))
        with self.assertRaises(RuntimeError):
            h.run(execute, 3)

    def test_rejections(self):
        with self.assertRaises(ValueError):
            self.setup_models('solo_end_v1')
        with self.assertRaises(ValueError):
            self.setup_models(transition_step=8)
        with self.assertRaises(ValueError):
            self.setup_models(feedback_text='unrelated')
        l, h, tr = self.setup_models()
        with self.assertRaises(RuntimeError):
            h.run(lambda: None)
        for _ in range(9):
            l.hooks[0](self.args)
        h.hooks[0](self.args)
        with self.assertRaises(ValueError):
            PPCNativePauseReport().report(tr, self.lat)
        with self.assertRaises(ValueError):
            fb._decode(NS(audio_sample_rate=32000, decode=lambda x: x), torch.zeros(32, 2))

    def test_extra_voice(self):
        owners = [0, 1, 0, 2, 0, 1, 0, 2, 0]
        edges = [0, 17, 140, 177, 283, 360, 450, 532, 718, 802]
        db = [-90.]*800
        for a, b in ((19, 110), (184, 264), (367, 425), (535, 680)):
            db[a:b] = [-22.]*(b-a)
        p = fb._gaps(db, owners, edges)
        self.assertIsNotNone(p)
        w, _ = fb._mask([0.]*801, p, [[11, 11.5]])
        self.assertFalse(any(w[440:460]))
        self.assertEqual(len(w), 801)
        self.assertEqual(w[460], .25)
        db[305:327] = [-20.]*22
        self.assertIsNone(fb._gaps(db, owners, edges))
        self.assertIsNone(fb._gaps([float('nan')]*800, owners, edges))
        self.assertIsNone(fb._gaps(db, owners[::-1], edges))

    def test_relative_detection_preserves_original(self):
        owners = [0, 1, 0, 2, 0, 1, 0, 2, 0]
        edges = [0, 17, 140, 177, 283, 360, 450, 532, 718, 802]
        db = [-90.]*800
        for a, b in ((19, 110), (184, 264), (367, 425), (535, 680)):
            db[a:b] = [-18.]*(b-a)
        original = fb._gaps(db, owners, edges)
        self.assertIsNotNone(original)
        self.assertEqual(fb._adaptive_gaps(db, owners, edges), (original, 0.))
        db[207:230] = [-36.]*23
        self.assertIsNone(fb._gaps(db, owners, edges))
        proposal, offset = fb._adaptive_gaps(db, owners, edges)
        self.assertEqual(offset, 6.)
        self.assertEqual(proposal, original)
        self.assertEqual(db[207:230], [-36.]*23)
        for invalid in (db[:-1], [v - 9 for v in db], [max(v, -44) for v in db],
                        db[:302]+[-20.]*12+db[314:], db[:40]+[float('nan')]+db[41:]):
            self.assertEqual(fb._adaptive_gaps(invalid, owners, edges), (None, 0.))

    def test_dependency_gate(self):
        with patch('importlib.util.find_spec', return_value=None), patch.object(fb, '_paths') as paths:
            self.assertEqual(fb._preflight(False), 'module_unavailable')
            paths.assert_not_called()
        with patch('importlib.util.find_spec', return_value=True), patch.object(
                fb, '_paths', side_effect=FileNotFoundError('private')):
            self.assertEqual(fb._preflight(False), 'unconfirmed_FileNotFoundError')
        with patch.dict(sys.modules, {'whisper': NS(load_model=lambda: None)}):
            with patch.object(fb, '_verified_paths', side_effect=ValueError('private')):
                with self.assertRaisesRegex(ValueError, 'requires local verified'):
                    fb._preflight(True)
            with patch.object(fb, '_verified_paths', return_value=['a', 'b']):
                self.assertEqual(fb._preflight(True), 'files_verified')

    def test_solo_readers(self):
        script = '小路尽头有一扇门每天清晨都能听见门外的鸟叫'
        alt = script.replace('门', '門')
        pair = fb._reference(script+'\n'+alt, script)
        with self.assertRaises(ValueError):
            fb._reference(script+'\n'+alt[:-1], script)
        with self.assertRaises(ValueError):
            fb._reference('unrelated', script)
        db = [-30.]*480 + [-90.]*320
        wave = torch.zeros(640000)
        def policy(a, b):
            def reader(s):
                def run(x, **kw):
                    self.assertIsNone(kw['initial_prompt'])
                    return dict(text=s)
                return NS(transcribe=run)
            return fb._solo(db, wave, pair, 802, lambda: [reader(a), reader(b)])
        self.assertIsNone(policy(script, script[:-3]))
        self.assertIsNone(policy(script+'重复', script))
        p = policy(alt, script)
        self.assertEqual(p[0], [(490, 802)])
        out, _ = fb._mask([0.]*802, p, [[14, 15]])
        self.assertFalse(any(out[:490]))
        self.assertFalse(any(out[560:600]))
        self.assertTrue(all(out[603:]))
        self.assertEqual(fb._mask([.5]*802, None, []), ([.5]*802, []))
