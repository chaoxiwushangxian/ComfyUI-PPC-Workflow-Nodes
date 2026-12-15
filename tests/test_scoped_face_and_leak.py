"""Regression checks for explicit cross-line identity and short reference leaks."""
import json
import unittest
from ppc_workflow_nodes.fixed_text_nodes import _fixed_500042


class ScopedPerson(unittest.TestCase):
    def bind(self, body, extra='', bank=None, guarded=False):
        p=dict(schema='rh-native-source-v1',inventory=dict(images=[1,2,3,4,5]),
               header='<Subject 1> woman\nUse <Picture 4> and <Picture 2> only as facial identity references; use <Picture 3> for clothes.\n'+extra,
               subject_defs={'1':['woman']},identity_banks={'1':bank or []},rows=[],shots=[dict(body=body)])
        if extra:
            p['subject_defs']['2']=['man']
            p['identity_banks']['2']=[]
        plan=dict(schema='rh-native-plan-v1',segments=[dict(shot=0,source_blocks=[])])
        out=_fixed_500042(json.dumps(plan),json.dumps(p),True,guarded)
        self.assertFalse(out[2],out[0][:90])
        return [b['original_slot'] for b in json.loads(out[0])['segments'][0]['bindings'] if b['role']=='speaker_identity']

    def test_clothing_not_a_face(self):
        self.assertEqual(self.bind('<Subject 1> looks at the camera in <Picture 3> clothing.'),[4,2])

    def test_no_face_or_spoken_instruction(self):
        for body in ['Hands only.','No person is visible.','<d>She looks at the camera.</d>']:
            self.assertEqual(self.bind(body),[])

    def test_explicit_owner(self):
        extra='<Subject 2> man\n<Picture 5>仅用于面部参考。'
        self.assertEqual(self.bind('<Subject 2> 正对镜头',extra),[5])
        self.assertEqual(self.bind('<Subject 1> looks at the camera.',extra),[4,2])
        self.assertEqual(self.bind('<Subject 1> and <Subject 2> face the camera.',extra),[])
        self.assertEqual(self.bind('<Subject 2> 正对镜头',extra.replace('5','4')),[])

    def test_negative_visibility(self):
        for body in ('She never looks at the camera.', 'She does not face the camera.',
                     '<Subject 1> 不要正对镜头。','<Subject 1> 仅画外音，不正对镜头。',
                     'Off-screen woman looks at the camera.'):
            with self.subTest(body=body):
                self.assertEqual(self.bind(body), [])

    def test_existing_binding_wins(self):
        self.assertEqual(self.bind('She looks at the camera.',bank=[1]),[1])

    def protected(self, body):
        return self.bind(body, guarded=True)

    def test_legacy_gaze(self):
        self.assertEqual(self.bind('<Subject 1> looks back to the camera.'), [])
        self.assertEqual(self.protected('<Subject 1> looks back to the camera.'), [4,2])

    def test_gaze_return_is_not_a_back_view(self):
        for verb in ('looks back to the camera', 'looks briefly back at camera',
                     'glances back toward the lens', 'looked back to camera'):
            with self.subTest(verb=verb):
                self.assertEqual(self.protected('<Subject 1> '+verb+'.'),[4,2])

    def test_gaze_return_protect_negative_and_back_view(self):
        for phrase in ('With her back to the camera.', 'Her back is turned to camera.',
                       'Back facing the lens.', 'Seen only from behind.', 'Off-screen.',
                       'No face is in frame.', 'Hands only.','Face is hidden.'):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.protected('<Subject 1> looks back to the camera. '+phrase),[])
        for phrase in ('does not look', 'never glances', 'avoid looking', 'without looking',
                       "doesn’t look", 'cannot glance', 'did not briefly glance', 'no looking'):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.protected('<Subject 1> '+phrase+' back to the camera.'),[])
        self.assertEqual(self.protected('<d>He looks back to the camera.</d>'),[])

    def test_local_veto(self):
        for body in (
            "She looks at the camera. Her face is completely obscured by a book.",
            "She looks at the camera. Only her hands are in frame.",
            "She looks at the camera. Back view throughout.",
            "She looks at the camera. Do not show her face.",
            "She faces the camera. Her face is outside the frame.",
            "她正对镜头，仅拍双手。",
            "他正对镜头，脸部完全被书挡住。",
            "正对镜头，禁止露出面部。",
            "正对镜头，全程背对镜头。",
            "正对镜头，不使用<Picture 4>作为人脸参考。",
            "正对镜头，人物不入画。",
            "正对镜头，脸部不在画面内。",
            "正对镜头，但只拍手部。",
        ):
            with self.subTest(body=body):
                self.assertEqual(self.protected(body), [])

    def test_visible_despite_unrelated_limits(self):
        for body in (
            "She looks at the camera. Do not show her phone.",
            "She looks at the camera. Her face is not obscured.",
            "She looks at the camera. A book partly covers her chin.",
            "她正对镜头，不使用<Picture 3>的衣服。",
            "她正对镜头，禁止露出手机。", "她正对镜头，脸部没有被遮挡。",
            "她正对镜头，<d>只拍手部，禁止露出面部。</d>",
        ):
            with self.subTest(body=body):
                self.assertEqual(self.protected(body), [4,2])

    def test_subject_exclusion_has_scope(self):
        for cue in ('No people.', 'No humans visible.', 'Head is cropped out.', '无人物出镜。', '不露脸。'):
            self.assertEqual(self.protected('She looks back at the camera. '+cue), [])
        for cue in ('No people in the background.', 'No other people.', '背景无人物。'):
            self.assertEqual(self.protected('She looks back at the camera. '+cue), [4,2])
