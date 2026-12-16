import base64
import hashlib
import json
import unittest
from unittest.mock import patch
from ppc_workflow_nodes import NODE_CLASS_MAPPINGS as registry, refmod_consumer as module
try:
    import torch
except ImportError:
    torch = None

OLD = 'PPCRefModMultiWindow'
VIS = 'PPCRefModVisualWindowV2'
MEM = 'PPCRefModVisualReuseV2'
INSERT = 'Close-up of a blue cup. No people or hands. No dialogue.'
QUIET = '<Subject 1> looks down with lips closed. No dialogue.'
VOICE = '<Subject 1> <d>One blue cup.</d>'

def fixture(tail, person=True):
    plans = [dict(shot=0, prompt=VOICE, model_frames=90, visual_only=False, source_blocks=[0]),
             dict(shot=1, prompt=tail, model_frames=56, visual_only=True, source_blocks=[])]
    inp = dict(plan_json=json.dumps(dict(count=2, segments=plans)),
               unique_id='123.4.5', idenode_loop_guard='3.1.2', window_count=2, use_product=True,
               authored_prompt='detailed_description:\n[Shot 1]\n'+VOICE+'\n[Shot 2]\n'+tail,
               use_character=person, character_transport='base64',character_file='',
               width=672,height=1216,clip=None,vae=None,audio_vae=None)
    for role in ('character','product'):
        raw = ('test-only-'+role).encode()
        inp[role+'_base64'] = base64.b64encode(raw).decode()
        inp[role+'_bytes'] = len(raw)
        inp[role+'_sha256'] = hashlib.sha256(raw).hexdigest()
    return inp

def execute(kind, inp):
    captured = []
    def fake(**values):
        captured.append(values)
        return {'positive':[('dry',{})]}
    with patch.object(module,'_dual_safe_bundle',fake),patch('ppc_workflow_nodes.rejection.host_execution_blocker',return_value=object):
        node = registry[kind]()
        result,continuity = getattr(node,node.FUNCTION)(**inp)
    assert 'error' not in result, result.get('error')
    return captured,continuity

class TestVisualRouting(unittest.TestCase):
    def test_ports(self):
        for k in (VIS,MEM):
            for name in ('RETURN_NAMES','FUNCTION','RETURN_TYPES'):
                self.assertEqual(getattr(registry[OLD],name),getattr(registry[k],name))
            self.assertEqual(registry[OLD].INPUT_TYPES(),registry[k].INPUT_TYPES())
    def test_original_and_additive(self):
        for person in (False,True):
            for tail in (INSERT,QUIET):
                inp = fixture(tail,person)
                base,original = execute(OLD,inp)
                for kind in (VIS,MEM):
                    values,edges = execute(kind,inp)
                    self.assertEqual(edges,original)
                    self.assertEqual(len(values),2)
                    self.assertEqual(base[0]['generation_prompt'],values[0]['generation_prompt'])
                    for i,item in enumerate(values):
                        for key in set(item)-{'generation_prompt','job_id','vae'}:
                            self.assertEqual(item[key],base[i][key])
                    text = values[1]['generation_prompt']
                    self.assertNotIn('Mouth logic:',text)
                    self.assertNotIn('All spoken language',text)
                    self.assertNotIn('Speak only',text)
                    self.assertNotIn('held naturally',text)
                    self.assertIn('sole product' if tail==INSERT else 'resting jaw',text)
                    if tail==INSERT:
                        self.assertNotIn('held naturally',text)
                    self.assertIs(values[0]['vae'],values[1]['vae'])
                later,_ = execute(OLD,inp)
                self.assertEqual(later[1]['generation_prompt'],base[1]['generation_prompt'])
                self.assertIn('held naturally',later[1]['generation_prompt'])
                self.assertIsNone(later[0]['vae'])
    def test_reject_ambiguous(self):
        for phrase in (INSERT+' <d>again</d>',INSERT+' A person is holding it.',QUIET+' She sings.',QUIET+' He yawns.'):
            inp=fixture(phrase)
            a,_=execute(OLD,inp)
            b,_=execute(VIS,inp)
            self.assertEqual(a[1]['generation_prompt'],b[1]['generation_prompt'])
    @unittest.skipIf(torch is None,'requires torch')
    def test_reuse(self):
        class Count:
            calls=0
            def decode(self,z):
                self.calls+=1
                return z[0,:3].permute(1,2,3,0).contiguous()
        decoder=Count()
        inp=fixture(INSERT)
        inp['vae']=decoder
        a,_=execute(MEM,inp)
        b,_=execute(MEM,inp)
        with torch.inference_mode():
            z=torch.zeros(1,24,8,16,16)
            a[0]['vae'].decode(z).fill_(2)
            self.assertEqual(a[1]['vae'].decode(z).sum().item(),0)
            self.assertEqual(decoder.calls,1)
            b[0]['vae'].decode(z)
            self.assertEqual(decoder.calls,2)
            z[0,0,0,0,0]=1
            self.assertEqual(a[1]['vae'].decode(z).sum().item(),1)
            self.assertEqual(decoder.calls,3)
