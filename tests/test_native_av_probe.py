"""Offline probes. No model downloads or private fixtures."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import json
import sys
import unittest

import torch

import test_native_pause_feedback as fixtures
from yunlu_nodes.native_speaker_windows import pause_feedback as policy
from yunlu_nodes.native_speaker_windows.pause_anchor import (
    PPCNativePauseAnchor, PPCNativePauseReport, _video_probe,
)


class _Nested:
    is_nested = True

    def __init__(self, parts):
        self.parts = tuple(parts)

    def unbind(self):
        return self.parts


class TestAVProbe(unittest.TestCase):
    def test_paired_probe(self):
        case = fixtures.Feedback()
        case.setUp()
        original, _, _ = case.setup_models('off')

        class Enable:
            def apply(self, *args, **kw):
                fields = list(args)
                fields[5] = 'both_av_probe'
                return PPCNativePauseAnchor().apply(*fields, **kw)

        with patch('test_native_pause_feedback.PPCNativePauseAnchor', Enable):
            low, high, trace = case.setup_models('off')
        net = case.args['model']
        net.latent_shapes[0] = (1, 24, 142, 2, 2)
        net.latent_format = NS(process_out=lambda v: v.add_(1.))
        state = torch.ones((1, 1, 24*142*4 + 32*2*802))
        args = dict(denoised=state, model=net)
        for step in range(1, 10):
            state[..., 0] = step
            before = state.clone()
            self.assertTrue(torch.equal(low.hooks[0](args), original.hooks[0](args)))
            self.assertTrue(torch.equal(state, before))
            self.assertEqual('video_preview' in trace, step == 9)
        for _ in range(3):
            high.hooks[0](args)
        state.zero_()
        with patch.dict(sys.modules, {'comfy': NS(), 'comfy.nested_tensor': NS(NestedTensor=_Nested)}):
            raw, pair = PPCNativePauseReport().report(trace, case.lat)
            video, audio = pair['samples'].unbind()
            self.assertEqual(video.reshape(-1)[0].item(), 10.)
            self.assertEqual(tuple(video.shape), net.latent_shapes[0])
            self.assertTrue(torch.equal(audio, trace['preview']['samples']))
            self.assertNotIn('video_preview', raw)
            self.assertEqual(json.loads(raw)['observation']['step'], 9)
            del trace['video_preview']
            with self.assertRaises(ValueError):
                PPCNativePauseReport().report(trace, case.lat)

    def test_invalid_video_clock(self):
        with self.assertRaises(ValueError):
            _video_probe(None, None, (1, 24, 141, 2, 2), 481)

    def test_repeated_words_and_variable_roles(self):
        for phrase in ['回家', '小心点', '别着急']:
            script = '等到太阳落山以后汽车终于开动我又听见窗外有人在说' + phrase*3
            self.assertTrue(policy._complete_ending(script, script))
            self.assertFalse(policy._complete_ending(script, script[:-len(phrase)]))
        self.assertTrue(policy._valid_owners([1, 1, 0, 2], True))
        self.assertTrue(policy._valid_owners([0, 1, 1, 1, 0], False))
        for invalid in ([0, 2, 1], [1, 1], [1, 3], [1, False, 2]):
            self.assertFalse(policy._valid_owners(invalid, True))

    def test_do_not_add_pause_between_adjacent_turns(self):
        db = [-85.]*800
        for a, b in [(35, 160), (248, 390), (520, 700)]:
            db[a:b] = [-18.]*(b-a)
        intervals, spans = policy._gaps(db, [1, 1, 0, 2], [0, 180, 420, 490, 802])
        self.assertEqual(len(spans), 3)
        self.assertEqual(len(intervals), 1)
        self.assertGreaterEqual(intervals[0][0], 390+12)
        self.assertLessEqual(intervals[0][1], 520-10)
