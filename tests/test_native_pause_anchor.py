import copy
import json
import math
import unittest
from types import SimpleNamespace
import torch
from yunlu_nodes.native_speaker_windows.pause_anchor import weights, PPCNativePauseAnchor, PPCNativePauseReport
from test_refine_turn_isolation import seal, fixture

class Model:
    def __init__(self,b):self.b=b;self.hooks=[]
    def clone(self):return copy.deepcopy(self)
    def get_attachment(self,k):return dict(binding=self.b,binding_hash=self.b['binding_hash'])
    def set_model_sampler_post_cfg_function(self,h):self.hooks.append(h)
class VAE:
    audio_sample_rate=32000
    def encode(self,w):return torch.full((1,32,2,w.shape[1]//800),.25)
def check(p,protected):
    b=seal(dict(task='ref2va',plan_hash=p['plan_hash'],query_route=p['query_route'],events=[dict(event_index=i+1,text_key_start=2*i,text_key_end=2*i+2) for i in range(len(p['events']))],text_len=22,layout_contract=dict(segments=[[i,i+1,'ref_audio'] for i in range(1+int('S2' in p['global_prompt']))])),'binding_hash')
    shape=(1,32,2,120)
    z=torch.zeros(shape)
    latent=dict(samples=SimpleNamespace(is_nested=True,unbind=lambda:[None,z]))
    w=weights(p['events'],24,120,protected,torch)
    for a,bound in protected:assert not w[math.floor(a*40):math.ceil(bound*40)].any()
    low,high=Model(b),Model(b)
    for mode in ('observe','both','low','high'):
        l,h,tr=PPCNativePauseAnchor().apply(low,high,p,latent,VAE(),mode,json.dumps(protected))
        for stage,m,t in [('low',l,9),('high',h,3)]:
            v=(1,24,3,t,4)
            net=SimpleNamespace(latent_shapes=[v,shape],process_latent_out=lambda x:x/2,process_latent_in=lambda x:x*2)
            x=torch.randn((1,1,math.prod(v)+z.numel()))
            before=x.clone()
            expect=x.clone()
            if mode in ('both',stage):expect[...,math.prod(v):].view(shape).lerp_(torch.full_like(z,.5),w)
            for _ in range(t):assert torch.equal(m.hooks[0](dict(denoised=x,model=net)),expect)
            assert torch.equal(x,before)
            if stage=="low":assert torch.equal(tr["preview"]["samples"],x[...,math.prod(v):].view(shape)/2)
        assert not low.hooks+high.hooks
        doc=json.loads(PPCNativePauseReport().report(tr,latent)[0]);assert (doc['low'],doc['high'])==(9,3)
    return w


class TestNativePauses(unittest.TestCase):
    def test_stages(self):
        plan,_,_=fixture()
        del plan['plan_hash']
        plan['frame_count']=72
        for i,e in enumerate(plan['events']):
            e.update(start_frame=i*24,end_frame_exclusive=(i+1)*24,end_frame=(i+1)*24)
        plan['events'][1]['local_prompt']='Silence.'
        w=check(seal(plan,'plan_hash'),[[1,1.1]])
        self.assertEqual(float(w[50]),1)
        self.assertEqual(float(w[40]),0)

    def test_unknown_and_bad_clock(self):
        rows=[dict(start_frame=0,end_frame_exclusive=72,local_prompt='Listener stays silent while someone speaks.')]
        self.assertFalse(weights(rows,24,120,[],torch).any())
        with self.assertRaises(ValueError):
            weights(rows,24,125,[],torch)
