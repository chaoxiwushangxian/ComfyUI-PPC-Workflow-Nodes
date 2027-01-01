import hashlib
import itertools
import json
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import torch

from yunlu_nodes.native_speaker_windows.turn_isolation import (
    compact, compile_events, PPCRefineTurnIsolation, PPCRefineTurnReport,
)


def seal(data, field):
    raw = json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(",",":"))
    data[field] = hashlib.sha256(raw.encode()).hexdigest()
    return data


def fixture():
    lines = ["(S1) with <Audio 1> <d>[Chinese]到了。</d>", "quiet",
             "(S2) with <Audio 2> <d>[Chinese]请进。</d>"]
    plan = seal(dict(global_prompt="S1 speaks only in the timbre of <Audio 1>. "
                     "S2 speaks only in the timbre of <Audio 2>.", fps=24,frame_count=24,
                     query_route="joint_av_exp", events=[
                         dict(event_index=i+1,start_frame=i*8,end_frame=(i+1)*8,
                              end_frame_exclusive=(i+1)*8,local_prompt=x)
                         for i,x in enumerate(lines)]),"plan_hash")
    layout=NS(signature=(8,1,1,1,40),segments=[(0,8,"text"),(8,10,"ref_img"),
              (10,14,"ref_audio"),(14,18,"ref_audio"),(18,98,"audio"),(98,107,"video")])
    binding=seal(dict(task="ref2va",query_route="joint_av_exp",plan_hash=plan["plan_hash"],
                 text_len=8,layout_contract={"segments":layout.segments},
                 events=[dict(event_index=i,text_key_start=i*2,text_key_end=i*2+2)
                         for i in range(1,4)]),"binding_hash")
    return plan,binding,layout


def make_h3_block_patch():
    def block_patch(args, extra):
        return extra["original_block"]({**args,"attention":lambda h,**kwargs:h+7})
    return block_patch


class Model:
    def __init__(self):
        self.model_options={"transformer_options":{"patches_replace":{"dit":{
            ("double_block",0):make_h3_block_patch()}}}}
    def clone(self):
        return deepcopy(self)
    def get_model_object(self,key):
        return NS(blocks=[NS(attn=self.attn)])
    def set_model_patch_replace(self,fn,*args):
        self.fn=fn
    def attn(self,x,rope_freqs,transformer_options):
        q=x[None,None,:,:]
        return transformer_options["optimized_attention_override"](
            None,q,q,q,1,skip_reshape=True)[0]


def pipeline():
    plan,b,layout=fixture()
    relay=NS(get_attachment=lambda name:dict(binding=b,binding_hash=b["binding_hash"]))
    cond=[(torch.empty(1,8,1),dict(model_conds=dict(t8_prompt_relay_binding_hash=NS(cond=b["binding_hash"]))))]
    model,trace=PPCRefineTurnIsolation().apply(Model(),relay,plan,cond)
    def execute(h,flags=(0,)):
        opts={"cond_or_uncond":flags}
        def original(x):
            return x["attention"](h,rope_freqs=torch.zeros(1,len(h),1,2,2,2),transformer_options=opts)
        return model.fn(dict(layout=layout,transformer_options=opts),dict(original_block=original))
    return execute,trace


class TestTurnIsolation(unittest.TestCase):
    def test_read_permissions(self):
        p,b,l=fixture()
        idx,m,start,stop=compact(l,compile_events(p,b),"cpu")
        self.assertEqual((start,stop),(18,98))
        for t in [0,40]:
            allowed=set(idx[m[t]].tolist())
            self.assertTrue({0,1,2,3,10,11,12,13,18,58} <= allowed)
            self.assertFalse({4,5,6,7,14,15,16,17,57,97} & allowed)
        self.assertFalse(set(range(10,18)) & set(idx[m[19]].tolist()))
        self.assertTrue({6,7,14,15,16,17} <= set(idx[m[39]].tolist()))

    def test_mutation(self):
        run,trace=pipeline()
        h=torch.zeros(107,4)
        a=run(h)
        h[[6,7,14,15,16,17,57,97]]=9
        b=run(h)
        self.assertTrue(torch.equal(a[[18,58]],b[[18,58]]))
        self.assertFalse(torch.equal(a[56],b[56]))
        self.assertTrue(torch.equal(b[98:],h[98:]+7))
        self.assertTrue(torch.equal(b[:18],h[:18]+7))
        h[10]=3
        c=run(h)
        self.assertFalse(torch.equal(b[18],c[18]))
        self.assertTrue(torch.equal(b[57],c[57]))
        self.assertEqual(json.loads(PPCRefineTurnReport().report(trace,None)[0])["passes"],3)
        self.assertTrue(torch.equal(run(h,[1]),h+7))

    def test_reject(self):
        run,trace=pipeline()
        with self.assertRaises(ValueError):
            PPCRefineTurnReport().report(trace,None)
        for flags in ([],[0,1]):
            with self.assertRaises(ValueError):
                run(torch.zeros(107,4),flags)
        p,b,l=fixture()
        l.segments[1]=(8,10,"cond_audio")
        with self.assertRaises(ValueError):
            compact(l,compile_events(p,b),"cpu")
        p["events"][0]["local_prompt"]="changed"
        with self.assertRaises(ValueError):
            compile_events(p,b)

    def test_role_mismatch(self):
        p,b,_=fixture()
        p["events"][2]["local_prompt"]="(S2) with <Audio 1> <d>[Chinese]请进。</d>"
        del p["plan_hash"],b["binding_hash"]
        b["plan_hash"]=seal(p,"plan_hash")["plan_hash"]
        with self.assertRaises(ValueError):
            compile_events(p,seal(b,"binding_hash"))


class TestNumberedThree(unittest.TestCase):
    def make(self, slots, broken=False):
        global_text=" ".join(f"S{i} speaks only in the timbre of <Audio {i}>." for i in (1,2,3))
        def local(x):
            if not x:return "Silence. Quiet room."
            return f"(S{x}) in the voice of <Audio {2 if broken and x==3 else x}>, <d>[Chinese]晚安。</d>"
        n=len(slots); size=2*n+3; start=size+12
        events=[dict(event_index=i+1,start_frame=i*6,end_frame_exclusive=(i+1)*6,local_prompt=local(j)) for i,j in enumerate(slots)]
        plan=seal(dict(global_prompt=global_text,fps=24,frame_count=6*n,query_route='joint_av_exp',events=events),'plan_hash')
        layout=NS(signature=(size,1,1,1,10*n),segments=[(0,size,'text'),(size,size+3,'ref_img'),
            (size+3,size+5,'ref_audio'),(size+5,size+8,'ref_audio'),(size+8,start,'ref_audio'),
            (start,start+20*n,'audio'),(start+20*n,start+20*n+9,'video')])
        events=[dict(event_index=i+1,text_key_start=3+i*2,text_key_end=5+i*2) for i in range(n)]
        binding=seal(dict(task='ref2va',query_route='joint_av_exp',plan_hash=plan['plan_hash'],text_len=size,layout_contract={'segments':layout.segments},events=events),'binding_hash')
        return layout,compile_events(plan,binding)
    def test_triples(self):
        for order in itertools.permutations([1,2,3]):
            slots=[*order,0,order[0],order[2],0]
            l,s=self.make(slots)
            idx,m,start,stop=compact(l,s,'cpu')
            for j,x in enumerate(slots*2):
                for k,(_,_,kind) in enumerate(l.segments[2:5],1):
                    a,b,_=l.segments[k+1]
                    self.assertTrue((m[10*j:10*j+10,(idx>=a)&(idx<b)]==(x==k)).all())
            self.assertTrue((m[:,:3]).all())
    def test_invalid(self):
        for t,wrong in [([1,2],False),([1,2,3],True),([1,2,4],False)]:
            with self.assertRaises(ValueError):self.make(t,wrong)

    def test_three_pause_and_stereo(self):
        from yunlu_nodes.native_speaker_windows.pause_anchor import weights
        pattern = [1,0,2,0,3,0]
        layout, spec = self.make(pattern)
        events = [dict(start_frame=a*8, end_frame_exclusive=b*8,
                       local_prompt="Silence." if slot == 0 else "<d>[Chinese]Hello</d>")
                  for a,b,_,_,slot in spec[0]]
        w = weights(events,24,480,[],torch)
        for i,slot in enumerate(pattern):
            self.assertEqual(float(w[i*80+40]), 0.0 if slot else 1.0)
        self.assertEqual(spec[1], (2,3,4))
