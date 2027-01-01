"""Synthetic visual-only routing. No model, assets, files, or remote calls."""
import json
from types import SimpleNamespace
import unittest

from ppc_workflow_nodes import refmod_consumer as module
from ppc_workflow_nodes.quiet_timbre import quiet_prompt
from yunlu_nodes.scoped_deferred_video import PPCScopedDeferredVideoV1


ACTION = 'A silent view of a blue triangle.'
SPEECH = '<Subject 1> (S1) speaks: <d>[English]Circle.</d>'
SOURCE = (
    'subject_definitions:\n<Subject 1> (S1), voice identity referenced by <Audio 1>.\n'
    '<Audio 1>: voice timbre only.\nsummary:\nShapes.\n'
    'detailed_description:\n[Shot 1]\n' + SPEECH + '\n[Shot 2]\n' + ACTION
    + '\n[Shot 3]\n' + SPEECH + '\noverall_soundscape:\nVoice only.'
)


def fixture():
    spoken = dict(visual_only=False, text='Circle.', prompt=SPEECH, model_frames=90)
    quiet = dict(
        visual_only=True, native_audio=True, guide_enabled=False, continuation=False,
        source_blocks=[], text='', speaker_units=[], identity_subjects=['1'],
        declared_subjects=['1'], subject_roles={'1': 'person'}, model_frames=56,
        shot=1, segment_index=1,
        prompt=(
            'subject_definitions:\n<Subject 1> (S1), voice identity referenced by .\n'
            'summary:\nShapes.\ndetailed_description:\nThe soundtrack contains no spoken voice.\n'
            '[Shot 1]\n' + ACTION + '\n\noverall_soundscape:\n'
            'Only the specified location ambience and physical action sounds are audible. '
            'Keep the subject silent, with no speech.\n\nVoice only.\nnon_diegetic_music:\nN/A'
        ),
    )
    return [dict(spoken, shot=0, segment_index=0, source_blocks=[0]),
            quiet, dict(spoken, shot=2, segment_index=2, source_blocks=[1])]


def capture(flag=None, **changes):
    calls = []

    def entry(cache, **extra):
        calls.append((module.ref_audio_1, module.generation_prompt, module.length, extra))
        return {'positive': [object()]}

    plan = dict(count=3, segments=fixture())
    if flag is not None:
        plan['isolate_quiet_timbre'] = flag
    settings = dict(
        use_character=True, use_product=False, plan_json=json.dumps(plan),
        window_count=3, authored_prompt=SOURCE, _vip_entry=entry,
        user_audio_1={'waveform': SimpleNamespace(shape=(1, 1, 24))},
    )
    settings.update(changes)
    result = module.invoke(module._vip_mw_safe, settings)
    report = json.loads(result['report'])
    assert report['success'], report
    return calls, report.get('isolated_timbre_windows', [])


class QuietTimbreTest(unittest.TestCase):
    def test_default_off(self):
        contract = PPCScopedDeferredVideoV1.INPUT_TYPES()['optional']
        self.assertIs(contract['isolate_quiet_timbre'][1]['default'], False)
        for value in (False, None, 'true', 1):
            self.assertEqual(capture(value), capture())

    def test_only_empty_shot_is_changed(self):
        old, _ = capture()
        new, indices = capture(True)
        self.assertEqual(indices, [1])
        self.assertEqual(new[::2], old[::2])
        self.assertIsNotNone(old[1][0])
        self.assertIsNone(new[1][0])
        self.assertEqual(new[1][2], old[1][2])
        self.assertIn(ACTION, new[1][1])
        self.assertNotIn('Voice only.', new[1][1])
        self.assertNotIn('Speak only', new[1][1])
        self.assertTrue(new[1][3]['quiet_timbre'])

    def test_no_cross_role_rewrite(self):
        for settings in (
            dict(use_product=True),
            dict(user_audio_2={'waveform': SimpleNamespace(shape=(1, 1, 24))}),
            dict(user_video_1=SimpleNamespace(shape=(1, 2, 2, 3))),
        ):
            self.assertEqual(capture(True, **settings), capture(False, **settings))

    def test_preserve_speech_and_uncertain_timing(self):
        for item in (dict(source_blocks=[1]), dict(guide_enabled=True),
                     dict(text='Stop.'), dict(continuation=True), dict(shot=2),
                     dict(raw_passthrough=True), dict(visual_only=False),
                     dict(identity_subjects=['1', '2']), dict(native_audio=False)):
            parts = fixture()
            parts[1].update(item)
            self.assertIsNone(quiet_prompt(SOURCE, parts, 1))

    def test_keep_authored_audio(self):
        for extra in (' Off-screen voice.', ' Keep original audio.', ' 保留旁白。',
                      ' A bell sounds.', ' Only ambient sound.', ' Music plays.',
                      ' She sings.', ' <d>[English]Wait.</d>'):
            parts = fixture()
            parts[1]['prompt'] = parts[1]['prompt'].replace(ACTION, ACTION + extra)
            self.assertIsNone(quiet_prompt(SOURCE.replace(ACTION, ACTION + extra), parts, 1))
