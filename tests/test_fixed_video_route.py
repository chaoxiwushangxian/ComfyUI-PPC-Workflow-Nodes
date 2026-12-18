import hashlib
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from yunlu_nodes import fixed_video_route as route


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Item:
    def __init__(self, kind, key):
        self.key = key
        self.kind = kind
        self.inputs = {}

    def out(self, port):
        return ["local." + self.key, port]

    def set_input(self, name, value):
        self.inputs[name] = value


class Graph:
    def __init__(self):
        self.items = {}

    def node(self, kind, id):
        self.items[id] = Item(kind, id)
        return self.items[id]

    def finalize(self):
        return self.items


class RouteTest(unittest.TestCase):
    def setUp(self):
        args = {"plan": ""}
        self.outer = {"x": {"class_type": "Fixture", "inputs": args}}
        expected = json.dumps({"x": ["Fixture", args]}, sort_keys=True, separators=(",", ":"))
        spec = {
            "fields": {},
            "outer": digest(expected),
            "base": {
                "a": ["Input", {}],
                "b": ["Other", {}],
                "c": ["Result", {"image": ["b", 0]}],
            },
            "default": ["c", 0],
            "routes": {
                "000001": {
                    "order": ["a", "c"],
                    "links": {"c": {"image": ["a", 1]}},
                    "end": ["c", 0],
                }
            },
        }
        self.plan = json.dumps(spec)
        args["plan"] = self.plan
        self.obj = route.PPCFixedVideoRoute()
        self.flags = {f"flag{i}": i == 5 for i in range(6)}
        fake = SimpleNamespace(GraphBuilder=Graph, is_link=lambda v: isinstance(v, list))
        mock = patch.dict(sys.modules, {"comfy_execution.graph_utils": fake})
        mock.start()
        self.addCleanup(mock.stop)

    def call(self):
        with patch.object(route, "_PLAN_SHA256", digest(self.plan)):
            return self.obj.assemble(self.plan, self.outer, "x", **self.flags)

    def test_untrusted_plan_refused(self):
        with self.assertRaises(ValueError):
            self.obj.assemble(self.plan, self.outer, "x", **self.flags)

    def test_selection_and_fallback_do_not_share_mutations(self):
        selected = self.call()
        self.assertEqual(selected["result"], (["local.c", 0],))
        self.assertEqual(list(selected["expand"]), ["a", "c"])
        self.assertEqual(selected["expand"]["c"].inputs["image"], ["local.a", 1])
        self.flags["flag0"] = True
        full = self.call()
        self.assertEqual(list(full["expand"]), ["a", "b", "c"])
        self.assertEqual(full["expand"]["c"].inputs["image"], ["local.b", 0])

    def test_rewired_exterior_refused(self):
        self.outer["x"]["inputs"]["unexpected"] = ["y", 0]
        with self.assertRaises(ValueError):
            self.call()

    def test_missing_or_non_boolean_refused(self):
        self.flags["flag1"] = 0
        with self.assertRaises(ValueError):
            self.call()
        del self.flags["flag1"]
        with self.assertRaises(ValueError):
            self.call()

    def test_compact_text_limits_and_fallback(self):
        spec = json.loads(self.plan)
        spec["fields"] = {"t": "value"}
        exterior = {
            "x": ["Fixture", {"plan": ""}],
            "t": ["PrimitiveStringMultiline", {"value": None}],
        }
        spec["outer"] = digest(json.dumps(exterior, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        text = {"value": ""}
        self.outer["t"] = {"class_type": "PrimitiveStringMultiline", "inputs": text}
        with patch.object(route, "_COMPACT_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 32000, 2), ("a" * 32001, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)
            text["value"] = "a"
            with self.assertRaises(ValueError):
                self.obj.assemble(plan + " ", self.outer, "x", **self.flags)
