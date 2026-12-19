import hashlib
import json
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

from yunlu_nodes import deferred_hold_plan as hold


class DeferredHoldTests(unittest.TestCase):
    def setUp(self):
        self.node = hold.PPCDeferredHoldPlan()
        self.refs = {key: ["s" + str(i), i] for i, key in enumerate(hold._PORTS)}

    def test_raw_clock_ports(self):
        spec = self.node.INPUT_TYPES()["required"]
        self.assertEqual(len(spec), 18)
        self.assertEqual(self.node.RETURN_TYPES, ("STRING",))
        self.assertEqual(spec["flow"][0], "FLOW_CONTROL")
        for k in self.refs:
            self.assertTrue(spec[k][1]["rawLink"])
            self.assertTrue(spec[k][1]["forceInput"])

    def test_reject_unapproved(self):
        for x in (None, "", "{}", "[]", b"test", '{"nodes":{}}'):
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                self.node.expand(x, **self.refs)

    def test_synthetic_wiring(self):
        class Item:
            def __init__(self, name):
                self.name = name
                self.inputs = {}

            def out(self, port):
                return ["local." + self.name, port]

            def set_input(self, name, value):
                self.inputs[name] = value

        class Builder:
            def __init__(self):
                self.items = {}

            def node(self, kind, id):
                self.items[id] = Item(id)
                return self.items[id]

            def finalize(self):
                return {k: v.inputs for k, v in self.items.items()}

        mock = ModuleType("comfy_execution.graph_utils")
        mock.GraphBuilder = Builder
        fixture = json.dumps({"root": "b", "nodes": {
            "a": {"class_type": "Source", "inputs": {k: ["$" + k, 0] for k in self.refs}},
            "b": {"class_type": "Output", "inputs": {"frame": ["a", 2], "offset": 7}}}})
        with patch.object(hold, "_PLAN_SHA256", hashlib.sha256(fixture.encode()).hexdigest()), patch.dict(
            sys.modules, {"comfy_execution.graph_utils": mock}
        ):
            for k in self.refs:
                incomplete = self.refs.copy()
                del incomplete[k]
                with self.assertRaises(ValueError):
                    self.node.expand(fixture, **incomplete)
            for bad in (None, ["a", True], ["", 0], ["x", -1], ["z"]):
                with self.assertRaises(ValueError):
                    self.node.expand(fixture, **dict(self.refs, flow=bad))
            with self.assertRaises(ValueError):
                self.node.expand(fixture + " ", **self.refs)
            result = self.node.expand(fixture, **self.refs)
            self.assertEqual(result["expand"]["a"], self.refs)
            self.assertEqual(result["expand"]["b"], {"frame": ["local.a", 2], "offset": 7})
            self.assertEqual(result["result"], (["local.b", 0],))
