import unittest
from ppc_workflow_nodes.refmod_consumer import _window_caption_rule
from yunlu_nodes.fixed_lazy_video import PPCFixedLazyVideo8


class CaptionModeTests(unittest.TestCase):
    def test_default_and_port_order(self):
        opt = PPCFixedLazyVideo8.INPUT_TYPES()['optional']
        self.assertEqual(next(iter(opt)), 'protect_shot_scene')
        self.assertIs(opt['respect_caption_mode'][1]['default'], False)
        for mode in (None, '', 'unknown', False):
            self.assertTrue(_window_caption_rule(mode, 'test').startswith('No subtitles,'))

    def test_explicit_caption(self):
        for cue in ('All spoken lines appear as subtitles.', '所有台词同步显示白字黑边字幕。'):
            prompt = 'subject_definitions:\nA\ndetailed_description:\n' + cue + '\n[Shot 1]\nTest.'
            self.assertIsNone(_window_caption_rule('authored_v1', prompt))
            self.assertIn('audio track', _window_caption_rule('audio_only_v1', prompt))
            self.assertIn('No subtitles', _window_caption_rule(None, prompt))

    def test_do_not_treat_dialogue_or_scene_text_as_a_directive(self):
        cue = 'All spoken lines appear as subtitles.'
        for text in ['[Shot 1]\n' + cue, '<d>' + cue + '</d>', cue + ' Other instructions.',
                     'A shop sign', 'a' * 24001]:
            prompt = 'subject_definitions:\nA\ndetailed_description:\n' + text + '\n'
            self.assertIn('No subtitles', _window_caption_rule('authored_v1', prompt))
