import unittest
from yunlu_nodes.fixed_lazy_video import PPCFixedLazyVideo8, _scope_spoken_guide


def fixture():
    return {
        '933900001': dict(class_type='RegexMatch', inputs=dict(
            regex_pattern=r'(?is)\A(?=.*<Audio 1>)(?=.*<d>)(?!.*(?:<Audio [2-9]|<Subject [2-9]|<Video |<Motion |singing|sings\b|duet|rap\b|voice[- ]over|off[- ]screen|original audio|画外音|旁白))',
            string=['232', 0])),
        '933900003': dict(class_type='ComfyMathExpression', inputs={'values.b': ['933900001', 0]}),
        '933900005': dict(class_type='easy ifElse', inputs=dict(
            boolean=['933900003', 2], on_false=['97020064', 0], on_true=['933900006', 0])),
        '999210044': dict(class_type='GetTextFromJson', inputs=dict(json=['999210031', 0], key='text')),
    }


class SpokenScopeTest(unittest.TestCase):
    def test_default_and_untrusted_plan(self):
        node = PPCFixedLazyVideo8()
        self.assertIs(node.INPUT_TYPES()['optional']['scope_spoken_guide'][1]['default'], False)
        with self.assertRaisesRegex(RuntimeError, 'PRIVATE_PLAN_GUARD'):
            node.expand(False, '{}', scope_spoken_guide=True)

    def test_direct_and_offscreen(self):
        g = _scope_spoken_guide(fixture())
        pattern = g['943142004']['inputs']['regex_pattern']
        line = 'The presenter faces the camera. <Subject 1> speaks: <d>Hello</d>'
        self.assertRegex(line, pattern)
        for x in ['only hands', 'off-screen', 'no person', '旁白', 'mouth closed', '<d>Again</d>']:
            self.assertNotRegex(line + ' ' + x, pattern)
        self.assertEqual(g['943142003']['inputs']['key'], 'prompt')
        self.assertEqual(g['943142005']['inputs']['on_true'], ['933900004', 2])
        self.assertEqual(g['943142006']['inputs']['boolean'], ['999210029', 2])
        self.assertEqual(g['933900005']['inputs']['on_true'], ['933900006', 0])

    def test_mixed_only(self):
        pattern = _scope_spoken_guide(fixture())['943142001']['inputs']['regex_pattern']
        mixed = '<Audio 1> [Shot 1] <d>Hello</d> [Shot 2] off-screen'
        self.assertRegex(mixed, pattern)
        for x in ['<Subject 2>', '<Scene 1>', '<Video 1>', '<Audio 2>', 'original audio', '<d>旁白</d>']:
            self.assertNotRegex(mixed + x, pattern)
        self.assertNotRegex(mixed.replace('[Shot 1]', ''), pattern)

    def test_conflicting_plan_refused(self):
        g = fixture()
        g['943142001'] = {}
        with self.assertRaisesRegex(RuntimeError, 'GUIDE_KEY_COLLISION'):
            _scope_spoken_guide(g)
