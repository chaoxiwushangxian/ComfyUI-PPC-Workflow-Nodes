import unittest
from ppc_workflow_nodes.hand_insert import isolate
from yunlu_nodes.fixed_lazy_video import PPCFixedLazyVideo8


class HandInsertTests(unittest.TestCase):
    def test_port(self):
        options = PPCFixedLazyVideo8.INPUT_TYPES()['optional']
        self.assertEqual(list(options)[:3], ['protect_shot_scene', 'scope_spoken_guide', 'respect_caption_mode'])
        self.assertIs(options['isolate_hand_inserts'][1]['default'], False)

    def sample(self, silent=False):
        action = 'Hands only in <Scene 1>. A red sleeve enters. The book stays flat.'
        line = 'No speech.' if silent else 'Off-screen voiceover: <d>Turn the page.</d>'
        shot = '[Shot 1]\n' + action + '\n' + line
        script = 'subject_definitions:\n<Subject 1>: Calm voice.\nsummary:\nA book.\ndetailed_description:\n' + shot
        header = '{{person_ref}} identifies the off-camera speaker <Subject 1> and the hands and sleeves only.\n{{product_ref}}\n'
        retention = 'retention_analysis:\nKeep the same room.\ndetailed_description:\n'
        if silent:
            header = ('{{person_ref}}\n{{product_ref}} is the product held and shown by <Subject 1>.\n'
                      'Mouth logic: closed.\n<Picture 1>: environment reference only (background, room layout and lighting); '
                      'no person from <Picture 1> appears.\nThis is a visual-only interval.\n')
        seg = dict(visual_only=silent, guide_enabled=False, continuation=False, shot=0,
                   prompt=retention + shot, identity_subjects=['1'], declared_subjects=['1'],
                   subject_roles={'1': 'person'})
        values = dict(generation_prompt=header + retention + shot, use_character=True,
                      use_product=True, character_file='speaker', image_1='room')
        return values, script, seg

    def test_roles(self):
        for silent in (False, True):
            v, script, seg = self.sample(silent)
            w = isolate(v, script, seg)
            self.assertFalse(w['use_character'])
            self.assertEqual(w['character_file'], '')
            self.assertEqual(v['character_file'], 'speaker')
            self.assertNotIn('{{person_ref}}', w['generation_prompt'])
            self.assertNotIn('Mouth logic:', w['generation_prompt'])
            self.assertIn('{{product_ref}}', w['generation_prompt'])
            self.assertEqual(w['generation_prompt'].partition('[Shot 1]')[2],
                             v['generation_prompt'].partition('[Shot 1]')[2])

    def test_retain_ambiguous(self):
        v, script, seg = self.sample()
        for k in ('transition', 'continuation', 'guide_enabled', 'last_frame_enabled', 'boundary_image_inherit'):
            self.assertIs(isolate(v, script, dict(seg, **{k: True})), v)
        for tag in ('mirror', 'montage', '<Subject 2>', 'flashback'):
            self.assertIs(isolate(v, script + tag, seg), v)
        for bad in (None, {}, dict(seg, shot=True), dict(seg, prompt=None)):
            self.assertIs(isolate(v, script, bad), v)
        self.assertIs(isolate(v, script.replace('red sleeve', 'sleeve'), seg), v)

    def test_audio_scope(self):
        v, script, seg = self.sample(True)
        v.update(audio_1='tone', input_bindings_json='{"audio_1":{"filename":"tone"}}')
        self.assertEqual(isolate(v, script, seg)['audio_1'], 'tone')
        voice = '<Subject 1> (S1), voice identity referenced by <Audio 1>.\n'
        self.assertEqual(isolate(v, voice + script, seg)['audio_1'], '')
        self.assertEqual(isolate(v, 'Keep the original audio effects <Audio 1>.\n' + script, seg)['audio_1'], 'tone')
