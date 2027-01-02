"""Verify that the low-resolution path projects once and keeps the bound visual producer."""
import json
import unittest
from types import SimpleNamespace as NS

import torch

from test_refine_turn_isolation import fixture, Model, make_h3_block_patch
from yunlu_nodes.native_speaker_windows.turn_isolation import (
    PPCRefineTurnIsolation, PPCRefineTurnReport, compact, compile_events, isolate,
)


class TestNativeProjection(unittest.TestCase):
    def build(self, sparse=False):
        plan, binding, layout = fixture()
        projections, routed = [], []

        class Native(Model):
            def attn(self, x, rope_freqs, transformer_options):
                projections.append(len(x))
                q = x.reshape(1, len(x), 2, 4).transpose(1, 2)
                return transformer_options["optimized_attention_override"](
                    None, q, q.roll(1, -1), q.roll(3, -1), 2, skip_reshape=True, mask=None,
                    transformer_options=transformer_options)[0].roll(2, -1)

        def relay_read(_, q, k, v, heads, transformer_options, **kw):
            self.assertIs(transformer_options["optimized_attention_override"], relay_read)
            self.assertIs(transformer_options["layout"], layout)
            routed.append(q.shape[2])
            return (q + 2 * v).transpose(1, 2).reshape(1, q.shape[2], -1)

        relay_read._t8_prompt_relay_binding_hash = binding["binding_hash"]
        relay = Native()
        options = {"optimized_attention_override": relay_read}
        if sparse is True:
            options["patches_replace"] = {"dit": {("double_block", 0): make_h3_block_patch()}}
        elif callable(sparse):
            options["patches_replace"] = {"dit": {("double_block", 0): sparse}}
        relay.model_options["transformer_options"] = options
        relay.get_attachment = lambda _: dict(binding=binding, binding_hash=binding["binding_hash"])
        cond = [(torch.empty(1, 8, 1), dict(model_conds=dict(
            t8_prompt_relay_binding_hash=NS(cond=binding["binding_hash"]))))]
        model, trace = PPCRefineTurnIsolation().apply(Native(), relay, plan, cond, "relay_closed")
        opt = dict(model.model_options["transformer_options"], cond_or_uncond=[0], layout=layout)
        rope = torch.zeros(1, 107, 1, 2, 2, 2)
        routing = compact(layout, compile_events(plan, binding), "cpu", close_context=True)

        def run(h):
            def original(args):
                return args["attention"](h, rope_freqs=rope, transformer_options=opt)
            return model.fn(dict(layout=layout, transformer_options=opt), dict(original_block=original))

        def reference(h):
            base = h + 7 if sparse else relay.attn(h, rope, opt)
            return isolate(relay.attn, h, rope, base, routing)

        return run, reference, opt, trace, projections, routed

    def test_once_per_layer(self):
        for dtype in (torch.float32, torch.bfloat16):
            run, reference, opt, trace, projected, routed = self.build()
            h = torch.randn(107, 8, generator=torch.Generator().manual_seed(31)).to(dtype)
            original = opt.copy()
            for _ in range(3):
                expected = reference(h)
                projected.clear()
                routed.clear()
                h = run(h)
                torch.testing.assert_close(h, expected, rtol=0, atol=0)
                self.assertEqual(projected, [107])
                self.assertEqual(routed, [107])
                self.assertEqual(opt, original)
            self.assertIn('"passes": 3', PPCRefineTurnReport().report(trace, {})[0])

    def test_sparse_retained(self):
        run, reference, opt, trace, projected, routed = self.build(True)
        h = torch.randn(107, 8)
        expected = reference(h)
        projected.clear()
        torch.testing.assert_close(run(h), expected)
        self.assertEqual(projected, [96])
        self.assertFalse(routed)

    def test_changed_owner_fails(self):
        run, _, opt, trace, projected, routed = self.build()
        opt["optimized_attention_override"] = lambda *args, **kwargs: None
        with self.assertRaisesRegex(ValueError, "producer changed"):
            run(torch.zeros(107, 8))
        self.assertFalse(projected)
        self.assertFalse(routed)
        self.assertFalse(trace["calls"])

    def test_mixed_eligible_and_ineligible_blocks(self):
        def make_h3_block_patch():
            def block_patch(args, extra):
                if args["transformer_options"].get("eligible"):
                    args = {**args, "attention": lambda h, **kw: h + 7}
                return extra["original_block"](args)
            return block_patch

        run, _, opt, trace, projected, routed = self.build(make_h3_block_patch())
        h = torch.randn(107, 8)
        for eligible in (False, True, True, False):
            opt["eligible"] = eligible
            run(h)
        self.assertEqual(projected, [107, 96, 96, 107])
        self.assertEqual(routed, [107, 107])
        doc = json.loads(PPCRefineTurnReport().report(trace, {})[0])
        self.assertEqual((doc["passes"], doc["reused"], doc["separate"]), (4, 2, 2))
        trace["reused"] += 3
        with self.assertRaisesRegex(ValueError, "projection trace"):
            PPCRefineTurnReport().report(trace, {})
