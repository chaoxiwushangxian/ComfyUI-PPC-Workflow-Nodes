"""Regression checks for explicit cross-line identity and short reference leaks."""
import json
import unittest
from ppc_workflow_nodes.fixed_text_nodes import _fixed_500042


class ScopedPerson(unittest.TestCase):
    def bind(self, body, extra='', bank=None):
        p=dict(schema='rh-native-source-v1',inventory=dict(images=[1,2,3,4,5]),
               header='<Subject 1> woman\nUse <Picture 4> and <Picture 2> only as facial identity references; use <Picture 3> for clothes.\n'+extra,
               subject_defs={'1':['woman']},identity_banks={'1':bank or []},rows=[],shots=[dict(body=body)])
        if extra:
            p['subject_defs']['2']=['man']
            p['identity_banks']['2']=[]
        plan=dict(schema='rh-native-plan-v1',segments=[dict(shot=0,source_blocks=[])])
        out=_fixed_500042(json.dumps(plan),json.dumps(p),True)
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
