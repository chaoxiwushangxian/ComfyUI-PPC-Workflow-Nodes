"""Synthetic fixtures only. Count calls at the bundle decoder boundary."""
import base64
import hashlib
import json
import unittest
from unittest.mock import patch

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS, refmod_consumer as mod
try:
    import torch
except ImportError:
    torch = None

OLD = NODE_CLASS_MAPPINGS["PPCRefModMultiWindow"]
NEW = NODE_CLASS_MAPPINGS["PPCRefModDualReuseV1"]


class Decoder:
    def __init__(self):
        self.calls = 0

    def decode(self, value):
        self.calls += 1
        return value.clone() + 0.25


def simulate(cls, count, person=True, product=True, change=False, decoder=None):
    decoder = decoder or Decoder()
    lines = ["<Subject 1> <d>Line %s.</d>" % i if i % 3 == 0 else
             "Cup on a table. No people or hands. No dialogue." if i % 3 == 1 else
             "<Subject 1> looks down with lips closed. No dialogue." for i in range(count)]
    segments = [dict(shot=i, prompt=t, model_frames=90, visual_only=i % 3 != 0,
                     source_blocks=[i] if i % 3 == 0 else []) for i, t in enumerate(lines)]
    values = dict(window_count=count, unique_id="1.2", idenode_loop_guard="3.1",
                  use_character=person, use_product=product, character_file="",
                  character_transport="base64", clip=None, audio_vae=None, vae=decoder,
                  width=672, height=1216, plan_json=json.dumps(dict(count=count, segments=segments)),
                  authored_prompt="detailed_description:\n" +
                  "\n".join("[Shot %d]\n%s" % (i+1, t) for i,t in enumerate(lines)))
    for role in ("character", "product"):
        raw = ("synthetic-" + role).encode()
        values[role+"_base64"] = base64.b64encode(raw).decode()
        values[role+"_bytes"] = len(raw)
        values[role+"_sha256"] = hashlib.sha256(raw).hexdigest()
    records = []

    def capture(**kw):
        records.append({k:v for k,v in kw.items() if k not in ("vae", "job_id")})
        for role in range(int(person)+int(product)):
            data = torch.full((1, 24, 3, 5, 6), float(role))
            if change and role == 1 and len(records) == 2:
                data[0, 0, 0, 0, 0] += 0.1
            output = kw["vae"].decode(data)
            assert torch.equal(output, data + 0.25)
            output.zero_()
        return {"positive":[("synthetic", {})]}

    with torch.inference_mode(), patch.object(mod, "_dual_safe_bundle", capture), \
            patch.object(mod, "_maxapi_safe_bundle", capture), \
            patch("ppc_workflow_nodes.rejection.host_execution_blocker", return_value=object):
        result, edges = cls().run(**values)
    assert "error" not in result and len(records) == count, str(result.get("error"))
    return records, edges, decoder.calls


class TestDualReuse(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(OLD.INPUT_TYPES(), NEW.INPUT_TYPES())
        for field in ("FUNCTION", "RETURN_NAMES", "RETURN_TYPES"):
            self.assertEqual(getattr(OLD,field), getattr(NEW,field))

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_routing_and_isolation(self):
        for n in (1, 2, 3, 8, 10):
            before = simulate(OLD, n)
            after = simulate(NEW, n)
            self.assertEqual(before[:2], after[:2])
            self.assertEqual((before[2], after[2]), (n*2, 2))

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_unrelated_routes(self):
        for person,product in ((True,False), (False,True)):
            self.assertEqual(simulate(OLD,3,person,product),simulate(NEW,3,person,product))

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_one_changed_and_new_request(self):
        decoder = Decoder()
        self.assertEqual(simulate(NEW,3,change=True,decoder=decoder)[2],3)
        self.assertEqual(simulate(NEW,3,decoder=decoder)[2],5)

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_cache_fallback(self):
        raw = Decoder()
        value = torch.zeros((1,24,1,4,4))
        with torch.no_grad():
            wrapper = mod._WindowVAE(raw, limit=1)
            for item in (value, value, value[:,:1], value[:,:1]):
                self.assertTrue(torch.equal(wrapper.decode(item), item+0.25))
            self.assertEqual(raw.calls,4)

    def test_route_switch(self):
        from yunlu_nodes import scoped_deferred_video as scope
        cls = scope.PPCScopedDeferredVideoV1
        self.assertIs(cls.INPUT_TYPES()["optional"]["reuse_dual_decode"][1]["default"], False)
        links = {k:["ref", i] for i,k in enumerate(("authored_prompt","use_character",
                 "use_product","window_count","plan_json","vae","empty_image_sentinel"))}
        graph = {"key":{"class_type":"PPCRefModMultiWindow", "inputs":links}}
        self.assertIs(scope._reuse_visual({}, decode_only=True).get("key"),None)
        for bad in ({"key":graph["key"],"copy":graph["key"]},
                    {"key":{"class_type":"PPCRefModMultiWindow","inputs":{}}}):
            self.assertIs(scope._reuse_visual(bad, decode_only=True),bad)
        with patch.object(scope.PPCFixedLazyVideo8, "expand",
                          return_value={"expand":graph, "result":(["key",0],)}), \
                patch.object(scope, "_delay", side_effect=lambda data,*a:data):
            for flags,kind in (({},OLD.__name__),
                               ({"reuse_dual_decode":1},OLD.__name__),
                               ({"reuse_dual_decode":True},NEW.__name__),
                               ({"reuse_dual_decode":True,"reuse_strict_dual":True},
                                "PPCRefModVisualReuseV2")):
                out = cls().expand(False,"","","",**flags)["expand"]
                self.assertEqual(out["key"],{"class_type":kind,"inputs":links})
                self.assertEqual(graph["key"]["class_type"],OLD.__name__)
