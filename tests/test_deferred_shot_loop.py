"""Synthetic tests only. No private plan or fixture is required."""
import hashlib
import json
import sys
import types
import unittest
from unittest.mock import patch
from yunlu_nodes.deferred_shot_loop import PPCDeferredShotLoopV1, PPCDeferredSlotImageV1
from yunlu_nodes.scoped_deferred_video import PPCScopedDeferredVideoV1

class _Child:
    def __init__(self, name, kind):
        self.name = "test." + name
        self.kind = kind
        self.inputs = {}
    def set_input(self, name, value):
        self.inputs[name] = value
    def out(self, index):
        return [self.name, index]

class _Graph:
    def __init__(self):
        self.nodes = {}
    def node(self, kind, id):
        child = _Child(id, kind)
        self.nodes[child.name] = child
        return child
    def finalize(self):
        return {k: n.inputs for k, n in self.nodes.items()}

class BranchTests(unittest.TestCase):
    def test_synthetic_branches(self):
        dummy = types.ModuleType("comfy_execution.graph_utils")
        dummy.GraphBuilder = _Graph
        for base in (PPCDeferredShotLoopV1, PPCDeferredSlotImageV1):
            for count in (1, base._width):
                ports = [["ext" + str(i), i % 2] for i in range(count)]
                fields = {"source%d" % i: v for i, v in enumerate(ports)}
                body = {"root":"b", "ports":ports, "nodes":{
                    "a":{"class_type":"TestA", "inputs":fields},
                    "b":{"class_type":"TestB", "inputs":{"link":["a",1],"literal":"text"}}}}
                plan = json.dumps(body)
                class Synthetic(base):
                    _pins = {hashlib.sha256(plan.encode()).hexdigest()}
                env = types.SimpleNamespace(has_node=lambda name:name.startswith("ext"))
                with patch.dict(sys.modules, {"comfy_execution.graph_utils":dummy}):
                    self.assertRaises(ValueError, base().expand, plan, "b", env, **fields)
                    result = Synthetic().expand(plan, "b", env, **fields)
                    self.assertEqual(result["result"], (["test.b",0],))
                    self.assertEqual(result["expand"]["test.a"], fields)
                    self.assertEqual(result["expand"]["test.b"], {"link":["test.a",1],"literal":"text"})
                    self.assertEqual(Synthetic().check_lazy_status(**fields), [])
                    for value in (None, ["ext0",True], ["ext0",1], ["x",0]):
                        self.assertRaises(ValueError, Synthetic().expand, plan, "b", env, **dict(fields,source0=value))
                    self.assertRaises(ValueError, Synthetic().expand, plan, "c", env, **fields)
                    self.assertRaises(ValueError, Synthetic().expand, plan+" ", "b", env, **fields)
                    self.assertRaises(ValueError, Synthetic().expand, plan, "b", env)
                    self.assertRaises(ValueError, Synthetic().expand, plan, "b", types.SimpleNamespace(has_node=lambda _:False), **fields)

    def test_pinned_video_plans_remain_explicit_and_isolated(self):
        supported = {
            '6bc5db03f2a6c8b3b73c8a085c60931d9491a75bd5795285d7b5b449d015d291',
            'fa6663792191e7b9d0aa5f7c431e8b75e7b070443b0832d1b2346e9c23383e7a',
            'bd58b31bc166087b39e1a711bc002de23738a3b9ffdbf0636a0b83e0752440b1',
        }
        self.assertTrue(supported.issubset(PPCDeferredShotLoopV1._pins))
        self.assertTrue(supported.isdisjoint(PPCDeferredSlotImageV1._pins))
        for digest in supported:
            self.assertRegex(digest, r"^[a-f0-9]{64}$")
            with self.assertRaisesRegex(ValueError, "UNVERIFIED_BRANCH"):
                PPCDeferredShotLoopV1().expand(digest, "b", None)

    def test_original_gate_and_defaults(self):
        node = PPCScopedDeferredVideoV1()
        for key in ("reuse_strict_dual", "pack_fields", "pack_references"):
            self.assertIs(node.INPUT_TYPES()["optional"][key][1]["default"], False)
        for switch in (True,False,None):
            self.assertRaises(RuntimeError, node.expand, switch, "{}", "{}", "{}")

if __name__ == "__main__":
    unittest.main()
