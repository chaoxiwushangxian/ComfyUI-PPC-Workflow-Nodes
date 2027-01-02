"""Role-local routing, synthetic QKV, no weights or media."""
import json
import unittest
from types import SimpleNamespace as NS
import torch
import test_closed_context
from test_refine_turn_isolation import fixture
from yunlu_nodes.native_speaker_windows.turn_isolation import (
    PPCRefineTurnIsolation, PPCRefineTurnReport, compact, compile_events, _packed_attention,
)


class TestTurnRoutes(unittest.TestCase):
    def test_dense_oracle(self):
        # Global tokens include the gaps between text spans and the suffix.
        for roles in ((0, 1, 2, 1, 2, 0), (0, 2, 1, 2, 1, 0), (0, 2, 1, 2, 0)):
            n = len(roles) * 10
            nt = 2 + len(roles) * 3
            rows = [(i*6, (i+1)*6, i*3+1, i*3+3, slot) for i, slot in enumerate(roles)]
            off = nt + 9
            seg = [(0,nt,"text"),(nt,nt+4,"ref_img"),(nt+4,nt+6,"ref_audio"),
                   (nt+6,nt+9,"ref_audio"),(off,off+2*n,"audio"),(off+2*n,off+2*n+9,"video")]
            layout = NS(segments=seg, signature=(nt,1,1,1,n))
            idx, routes, a, b = compact(layout, (rows,(2,3),nt), "cpu", close_context=True, per_turn=True)
            self.assertEqual(idx.tolist(), list(range(nt))+list(range(nt+4,b)))
            # An independent, deliberately dense definition of the allowed pairs.
            labels = ["G"] * nt
            for i, (_,_,lo,hi,role) in enumerate(rows):
                labels[lo:hi] = [i if role else "scene"] * (hi-lo)
            labels += ["A"]*2 + ["B"]*3
            labels += [i for i in range(len(roles)) for _ in range(10)]*2
            def allowed(x,y):
                if x in ("G","A","B"):
                    return x==y
                if x=="scene":
                    return y in ("G","scene")
                return x==y or y=="G" or (roles[x]==1 and y=="A") or (roles[x]==2 and y=="B")
            # The two unspoken directions have separate readers.
            dense = torch.tensor([[allowed(x,y) for y in labels] for x in labels])
            dense[1:3,nt-4:nt-2] = False
            dense[nt-4:nt-2,1:3] = False
            for dtype in (torch.float32,torch.bfloat16):
                q,k,v = [torch.randn(1,len(labels),2,4,dtype=dtype).transpose(1,2) for _ in range(3)]
                out = _packed_attention(q,k,v,routes,b-a)
                ref = torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=dense)
                tol = .017 if dtype==torch.bfloat16 else 1e-5
                torch.testing.assert_close(out,ref.transpose(1,2).flatten(2),atol=tol,rtol=tol)

    def test_feedback_without_cross_talk(self):
        # Actual block hook with a deliberately leaky visual producer.
        run, trace, seen = test_closed_context.TestClosedContext().pipeline("relay_turns")
        x = torch.zeros(107,4)
        x[10:14] = .5
        for i in range(50):
            y = run(x)
            self.assertTrue(torch.equal(y[98:], x.mean(0).expand(9,4)))
            self.assertTrue(torch.all(y[2:4] > 0))
            self.assertEqual(float(y[6:8].abs().max()),0.)
            self.assertTrue(torch.all(y[18:31] > 0) and torch.all(y[58:71] > 0))
            self.assertEqual(float(y[31:58].abs().max()),0.)
            self.assertEqual(float(y[71:98].abs().max()),0.)
            self.assertEqual(float(y[14:18].abs().max()),0.)
            self.assertEqual(float(y[:2].abs().max()),0.)
            x = x+.02*y
        self.assertEqual(len(seen),50)
        rep = json.loads(PPCRefineTurnReport().report(trace,{})[0])
        self.assertEqual(rep["scope"], "relay_turns")
        self.assertEqual(rep["passes"],50)

    def test_shared_and_unspoken(self):
        run,_,_ = test_closed_context.TestClosedContext().pipeline("relay_turns")
        x = torch.zeros(107,4)
        x[4:6] = 1
        for i in range(6):
            x = run(x)
            self.assertEqual(float(x[18:98].abs().max()),0.)
        x = torch.zeros(107,4)
        x[0] = 1
        y = run(x)
        self.assertTrue(torch.all(y[18:98]>0))
        self.assertEqual(float(y[10:18].abs().max()),0.)
        x.zero_()
        x[18] = 1
        y = run(x)
        self.assertTrue(torch.all(y[2:4]>0))
        self.assertEqual(float(y[10:18].abs().max()),0.)
        self.assertTrue(torch.all(y[58:71]>0))

    def test_invalid_options_and_legacy(self):
        p,b,l=fixture()
        spec=compile_events(p,b,numbered_pair=True)
        with self.assertRaisesRegex(ValueError,"numbered pair"):
            compact(l,spec,"cpu",per_turn=True)
        scope=PPCRefineTurnIsolation.INPUT_TYPES()["optional"]["context_scope"]
        self.assertEqual(scope[0][:3],["audio_only","refine_closed","relay_closed"])
        self.assertEqual(scope[1]["default"],"audio_only")
        self.assertEqual(scope[0][-1],"relay_turns")
        for legacy in ["relay_closed","refine_closed"]:
            run,trace,_=test_closed_context.TestClosedContext().pipeline(legacy)
            run(torch.zeros(107,4))
            self.assertNotIn("scope",json.loads(PPCRefineTurnReport().report(trace,{})[0]))

    def test_wrapped_reuse(self):
        from test_refine_turn_isolation import Model
        p,b,l=fixture()
        projections=[]
        class Probe(Model):
            def attn(self,x,**kw):
                projections.append(len(x))
                return super().attn(x,**kw)
        def make_h3_block_patch():
            def block_patch(args,extra):
                return extra["original_block"](args)
            return block_patch
        def router(original,q,k,v,heads,**kw):
            return (q+k+v).transpose(1,2).flatten(2)
        router._t8_prompt_relay_binding_hash=b["binding_hash"]
        relay=Probe()
        opts=relay.model_options["transformer_options"]
        opts["optimized_attention_override"]=router
        opts["patches_replace"]["dit"][("double_block",0)]=make_h3_block_patch()
        relay.get_attachment=lambda name:dict(binding=b,binding_hash=b["binding_hash"])
        cond=[(torch.empty(1,8,1),dict(model_conds=dict(t8_prompt_relay_binding_hash=NS(cond=b["binding_hash"]))))]
        x=torch.randn(107,4)
        results=[]
        for prev in (router,lambda *a,**kw:router(*a,**kw)):
            model,trace=PPCRefineTurnIsolation().apply(Probe(),relay,p,cond,"relay_turns")
            installed=make_attention_override(prev)
            actual=dict(opts,optimized_attention_override=installed,cond_or_uncond=[0])
            def run(args):
                return args["attention"](x,rope_freqs=torch.zeros(1,len(x),1,2,2,2),transformer_options=actual)
            projections.clear()
            results.append(model.fn(dict(layout=l,transformer_options=actual),dict(original_block=run)))
            self.assertIs(actual["optimized_attention_override"],installed)
            self.assertEqual(projections,[107] if prev is router else [107,96])
            report=json.loads(PPCRefineTurnReport().report(trace,{})[0])
            self.assertEqual(report["wrapped"],int(prev is router))
            self.assertEqual(report["fallback"],int(prev is not router))
            self.assertEqual(report["producer"],0)
        self.assertTrue(torch.equal(*results))


def make_attention_override(previous):
    def override(*args,**kw):
        return previous(*args,**kw)
    return override
