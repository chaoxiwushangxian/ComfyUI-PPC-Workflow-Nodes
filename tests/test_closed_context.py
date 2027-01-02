"""Synthetic only. Add to the repository test suite alongside test_refine_turn_isolation."""
import unittest
from types import SimpleNamespace as NS
import torch
from test_refine_turn_isolation import fixture, Model
from yunlu_nodes.native_speaker_windows.turn_isolation import PPCRefineTurnIsolation, compact, compile_events


class TestClosedContext(unittest.TestCase):
    def pipeline(self,scope):
        plan,binding,layout=fixture()
        model=Model()
        relay=Model()
        observed=[]
        def router(*args,**kwargs):
            observed.append(1)
        router._t8_prompt_relay_binding_hash=binding["binding_hash"]
        relay.model_options["transformer_options"]={"optimized_attention_override":router}
        relay.get_attachment=lambda name:dict(binding=binding,binding_hash=binding["binding_hash"])
        cond=[(torch.empty(1,8,1),dict(model_conds=dict(t8_prompt_relay_binding_hash=NS(cond=binding["binding_hash"]))))]
        output,trace=PPCRefineTurnIsolation().apply(model,relay,plan,cond,scope)
        def execute(h,flags=(0,)):
            opt=dict(output.model_options["transformer_options"],cond_or_uncond=flags)
            def producer(x,rope_freqs,transformer_options):
                self.assertIs(transformer_options["optimized_attention_override"],router)
                router()
                return x.mean(0).expand_as(x).clone()
            def original(actual):
                return actual["attention"](h,rope_freqs=torch.zeros(1,len(h),1,2,2,2),transformer_options=opt)
            return output.fn(dict(layout=layout,transformer_options=opt,attention=producer),dict(original_block=original))
        return execute,trace,observed

    def test_two_stages_and_stereo(self):
        for scope in ("refine_closed","relay_closed"):
            f,trace,seen=self.pipeline(scope)
            for source,allowed,blocked in [(14,[57,97],[18,58]),(10,[18,58],[57,97]),(6,[57,97],[18,58]),(2,[18,58],[57,97])]:
                x=torch.zeros(107,4);x[source]=1
                for _ in range(5):
                    before=x
                    x=f(x)
                    self.assertTrue((x[allowed]>0).all())
                    self.assertEqual(float(x[blocked].abs().max()),0.)
                    self.assertEqual(float(x[[37,77]].abs().max()),0.)
                    want=before+7 if scope=="refine_closed" else before.mean(0).expand_as(before)
                    self.assertTrue(torch.equal(x[98:],want[98:]))
                    self.assertTrue(torch.equal(x[8:10],want[8:10]))
            self.assertEqual(trace["calls"][0],20)
            self.assertEqual(len(seen),20 if scope=="relay_closed" else 0)
            x=torch.randn(107,4)
            want=x+7 if scope=="refine_closed" else x.mean(0).expand_as(x)
            self.assertTrue(torch.equal(f(x,[1]),want))
            self.assertEqual(trace["calls"][0],20)
            with self.assertRaises(ValueError):f(x,[0,1])

    def test_conforms_to_dense_oracle(self):
        from yunlu_nodes.native_speaker_windows.turn_isolation import isolate
        p,b,l=fixture()
        routing=compact(l,compile_events(p,b),'cpu',close_context=True)
        idx,(target,text,sizes),a,z=routing
        self.assertEqual(sizes,(4,4))
        self.assertEqual(text.shape,(8,8))
        self.assertFalse(torch.isin(idx,torch.tensor([8,9,98,106])).any())
        dense=torch.zeros(len(idx),len(idx),dtype=torch.bool)
        dense[:2,:2]=True
        for j in (2,4,6):
            dense[j:j+2,j:j+2]=True
        for j in (8,12):dense[j:j+4,j:j+4]=True
        dense[-(z-a):]=target
        x=torch.randn(107,8,generator=torch.Generator().manual_seed(35))
        rows=x[idx][None,None,:,:]
        expected=torch.nn.functional.scaled_dot_product_attention(rows,rows,rows,attn_mask=dense)
        got=isolate(Model().attn,x,torch.zeros(1,len(x),1,2,2,2),x.clone(),routing)
        torch.testing.assert_close(got[idx],expected[0,0],rtol=1e-5,atol=1e-6)
        self.assertTrue(torch.equal(got[98:],x[98:]))

    def test_unverified_producer(self):
        p,b,l=fixture();relay=Model()
        relay.get_attachment=lambda name:dict(binding=b,binding_hash=b["binding_hash"])
        cond=[(torch.empty(1,8,1),dict(model_conds=dict(t8_prompt_relay_binding_hash=NS(cond=b["binding_hash"]))))]
        with self.assertRaisesRegex(ValueError,"bound relay"):
            PPCRefineTurnIsolation().apply(Model(),relay,p,cond,"relay_closed")
        with self.assertRaisesRegex(ValueError,"scope"):
            PPCRefineTurnIsolation().apply(Model(),relay,p,cond,"typo")

    def test_scene_is_visual_only(self):
        for mode in ("refine_closed","relay_closed"):
            f,trace,seen=self.pipeline(mode)
            x=torch.zeros(107,4);x[0]=1
            for _ in range(5):
                x=f(x)
                self.assertGreater(float(x[0].sum()),0.)
                self.assertEqual(float(x[2:8].abs().max()),0.)
                self.assertEqual(float(x[10:98].abs().max()),0.)

    def test_reversed_numbered_pair(self):
        from test_refine_turn_isolation import seal
        p,b,_=fixture()
        one,two=p["events"][0],p["events"][-1]
        one["local_prompt"],two["local_prompt"]=two["local_prompt"],one["local_prompt"]
        def sign():
            del p["plan_hash"],b["binding_hash"]
            b["plan_hash"]=seal(p,"plan_hash")["plan_hash"]
            seal(b,"binding_hash")
        sign()
        with self.assertRaisesRegex(ValueError,"first-speaker"):
            compile_events(p,b)
        rows,_,_=compile_events(p,b,numbered_pair=True)
        self.assertEqual([r[-1] for r in rows],[2,0,1])
        p["global_prompt"]+=" S1 speaks only in the timbre of <Audio 2>."
        sign()
        with self.assertRaisesRegex(ValueError,"numbered bindings"):
            compile_events(p,b,numbered_pair=True)
