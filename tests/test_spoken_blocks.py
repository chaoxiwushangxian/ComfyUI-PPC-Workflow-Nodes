"""Synthetic speech clock and routing. No audio files, credentials or model needed."""
import importlib.util
import json
import re
import unittest
from pathlib import Path

file = Path(__file__).resolve().parents[1] / 'yunlu_nodes' / 'spoken_blocks.py'
spec = importlib.util.spec_from_file_location('clock_module', file)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def fixture():
    lines = ['先看颜色。', '再看纹理。', '明天再见。']
    prefix = '<Subject 1> (S1) speaks, calm: <d>[Chinese]'
    say = [prefix + x + '</d>' for x in lines]
    authored = ('<Subject 1> voice <Audio 1>\n[Shot 1]\n' + say[0]
                + '\nPause for 1.0 seconds.\n' + say[1] + '\n[Shot 2]\n'
                + say[2] + '\noverall_soundscape: Voice only. No off-screen voices.')
    queue = dict(attempts=3, queue=[], splits=0, timeline=[])
    plan = dict(count=2, segments=[])
    for i, line in enumerate(lines):
        queue['timeline'].append(dict(source_block=i, text=line, shot=int(i==2), subject='1',
            voice=1, gap=0, pause_before=int(i==1), pause_after=0, audio_seconds=1, seconds=1+int(i==1)))
    for i, ids in enumerate([[0,1], [2]]):
        n = [90,39][i]
        plan['segments'].append(dict(segment_index=i, shot=i, source_blocks=ids, model_frames=n,
            keep_count=n, keep_start=0, output_start=i*90, visual_only=False, text=''.join(lines[k] for k in ids)))
    return dict(enabled=True, window=0, frames=90, queue=json.dumps(queue), plan=json.dumps(plan), authored=authored)


class TestSpeechClock(unittest.TestCase):
    def setUp(self):
        self.n = mod.PPCSpokenBlocksV1()
        self.kw = fixture()

    def test_mapping(self):
        self.assertEqual(self.n.check_lazy_status(**self.kw), ['voice0', 'voice1'])
        self.assertEqual(self.n.check_lazy_status(**dict(self.kw, window=1, frames=39)), ['voice2'])
        (length, spans), mode = self.n._prepare(**self.kw)
        self.assertEqual((length, spans, mode), (120000, [(0,0,32000),(1,64000,32000)], 'voice'))
        self.assertEqual(self.n.check_lazy_status(**dict(self.kw, enabled=False)), [])

    def test_untrusted_queue(self):
        for key, val in [('voice',2), ('seconds',7), ('source_block',1), ('gap',.1), ('subject','2'), ('shot',1), ('text','多说一句。')]:
            q = json.loads(self.kw['queue'])
            q['timeline'][0][key] = val
            self.assertEqual(self.n.check_lazy_status(**dict(self.kw, queue=json.dumps(q))), [])

    def test_sound_intent(self):
        self.assertEqual(mod.route(self.kw['authored']), 'voice')
        self.assertEqual(mod.route(self.kw['authored'] + ' Keep room tone.'), 'guide')
        self.assertEqual(mod.scope('No off-screen voices. Speaks to camera.', 'voice'), 'voice')
        self.assertEqual(mod.scope('Hands only. Voice-over.', 'voice'), 'offscreen')
        self.assertIsNone(mod.scope('Voice-over. Speaks to camera.', 'voice'))

    def test_pair_boundaries(self):
        text = self.kw['authored']
        merge = lambda s: re.sub(mod._join_pair, r'\g<1>', s)
        self.assertEqual(merge(text), text)
        joined = text.replace('Pause for 1.0 seconds.\n', '')
        self.assertIn('先看颜色。再看纹理。', merge(joined))
        self.assertEqual(merge(joined.replace('calm', 'friendly', 1)).count('<d>'), 3)
        self.assertTrue(re.search(mod._exclusions, 'read each sentence separately'))
        self.assertTrue(re.search(mod._exclusions, '逐句朗读。'))

    def test_bad_measured_audio_cannot_select_generated_speech(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        # The check is earlier than tensor processing.
        with patch.dict(sys.modules, torch=SimpleNamespace()):
            with self.assertRaisesRegex(RuntimeError, 'missing measured speech'):
                self.n.bind(**self.kw)
            q=json.loads(self.kw['queue'])
            q['accepted']=list(reversed(q['timeline']))
            with self.assertRaisesRegex(RuntimeError, 'accepted speech order'):
                self.n.bind(**dict(self.kw,queue=json.dumps(q)))


class ReserveTests(unittest.TestCase):
    def setUp(self):
        self.n = mod.PPCSpokenBlocksV1()
        self.kw = fixture()
        g=json.loads(self.kw['plan'])
        g.update(schema="rh-native-plan-v1",mode='with_voice',output_frames=129)
        for s in g['segments']:
            s['native_audio']=True
        self.kw['plan']=json.dumps(g)
        self.q=json.loads(self.kw['queue'])
        self.q['timeline'][0].update(seconds=1.6,audio_seconds=1.6)
        self.kw['queue']=json.dumps(self.q)

    def test_plan_is_not_delivery(self):
        src=self.kw['plan']
        staged=json.loads(self.n.reserve(**self.kw))
        self.assertEqual([s['model_frames'] for s in staged['segments']],[107,39])
        self.assertEqual(staged['segments'][1]['output_start'],107)
        self.assertEqual(staged['output_frames'],146)
        self.assertEqual(src,self.kw['plan'])
        self.assertEqual(self.n._prepare(**self.kw)[0][0],120000)
        self.assertEqual(self.n.check_lazy_status(**dict(self.kw,reserve_tail=True)),[])

    def test_preserve_unrecognized_and_adequate(self):
        src=self.kw['plan']
        for values in [dict(queue=fixture()['queue']),dict(enabled=False),
                       dict(authored=self.kw['authored']+' Keep ambient sounds.'),
                       dict(queue='{}')]:
            self.assertEqual(self.n.reserve(**dict(self.kw,**values)),src)
        for k in ('first_frame_enabled','guide_enabled','visual_only','continuation','delivered_frames'):
            g=json.loads(src)
            g['segments'][0][k]=True
            plan=json.dumps(g)
            self.assertEqual(self.n.reserve(**dict(self.kw,plan=plan)),plan)

    def test_cut_on_bound_voice(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU torch required for waveform check")
        opts=dict(voice0=dict(waveform=torch.ones(1,1,51200)*.25,sample_rate=32000),
                  voice1=dict(waveform=torch.ones(1,1,32000)*.125,sample_rate=32000))
        bound=self.n.bind(**self.kw,**opts)[0]
        clock=dict(output_start=0,retained_count=90,target_samples=120000,segment_index=0)
        out=self.n.bind(**self.kw,bound_voice=bound,delivery_clock=json.dumps(clock))
        self.assertTrue(torch.equal(out[0]['waveform'],bound['waveform']))
        clock.update(retained_count=84,target_samples=112000)
        with self.assertRaisesRegex(RuntimeError,'PPC_MEASURED_SPEECH_AT_CUT'):
            self.n.bind(**self.kw,bound_voice=bound,delivery_clock=json.dumps(clock))
