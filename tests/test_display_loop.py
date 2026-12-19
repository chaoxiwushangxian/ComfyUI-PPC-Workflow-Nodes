import copy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from yunlu_nodes import display_loop as loop


class DisplayTest(unittest.TestCase):
    def setUp(self):
        self.ids = {"alias": "root", "root": "root", "b": "b"}
        self.dyn = SimpleNamespace(has_node=self.ids.__contains__,
                                   get_display_node_id=self.ids.get)
        self.graph = {"result": (["child", 0],), "expand": {
            "child": {"override_display_id": "alias", "inputs": {"x": ["parent", 2]}},
            "other": {"override_display_id": "b"}}}

    def test_resolution_only(self):
        before = copy.deepcopy(self.graph)
        out = loop._resolved(self.graph, self.dyn)
        self.assertEqual(self.graph, before)
        before["expand"]["child"]["override_display_id"] = "root"
        self.assertEqual(out, before)
        self.assertIs(loop._resolved(out, self.dyn), out)

    def test_uncertain(self):
        for bad in [None, "missing", "child", 0]:
            self.ids["alias"] = bad
            self.assertIs(loop._resolved(self.graph, self.dyn), self.graph)
        self.ids["alias"] = "root"
        self.ids["root"] = "b"
        self.assertIs(loop._resolved(self.graph, self.dyn), self.graph)

    def test_atomic(self):
        self.graph["expand"]["other"] = {}
        self.assertIs(loop._resolved(self.graph, self.dyn), self.graph)
        self.assertIs(loop._resolved(self.graph, None), self.graph)

    def test_while(self):
        graph = self.graph

        class Parent:
            RETURN_TYPES = ("*",) * 20
            FUNCTION = "run"

            def run(self, **kw):
                return graph if kw["condition"] else (kw["initial_value0"],)

        mod = SimpleNamespace(NODE_CLASS_MAPPINGS={"easy whileLoopEnd": Parent})
        with patch.dict(sys.modules, nodes=mod):
            node = loop.PPCDisplayWhileEnd()
            self.assertEqual(node.finish(["open", 0], False, self.dyn, initial_value0=9), (9,))
            self.assertEqual(node.finish(["open", 0], True, self.dyn),
                             loop._resolved(graph, self.dyn))

    def test_for_ownership(self):
        flow = ["parent", 0]
        original = {"class_type": "easy whileLoopEnd", "inputs": {"flow": flow}}
        graph = {"expand": {"end": original}, "result": (["end", 1],)}

        class Parent:
            RETURN_TYPES = ("*",) * 19
            FUNCTION = "run"

            def run(self, **kw):
                return graph

        mod = SimpleNamespace(NODE_CLASS_MAPPINGS={"easy forLoopEnd": Parent})
        with patch.dict(sys.modules, nodes=mod):
            node = loop.PPCDisplayForEnd()
            self.assertIs(node.finish(["other", 0]), graph)
            out = node.finish(flow)
            self.assertEqual(out["result"], graph["result"])
            self.assertEqual(out["expand"]["end"], dict(original, class_type="PPCDisplayWhileEnd"))
            self.assertEqual(original["class_type"], "easy whileLoopEnd")
            graph["expand"]["extra"] = original
            self.assertIs(node.finish(flow), graph)

    def test_incompatible(self):
        for cls in [None, loop.PPCDisplayForEnd, loop.PPCDisplayWhileEnd,
                    SimpleNamespace(RETURN_TYPES=())]:
            mod = SimpleNamespace(NODE_CLASS_MAPPINGS={"easy forLoopEnd": cls})
            with patch.dict(sys.modules, nodes=mod), self.assertRaises(RuntimeError):
                loop.PPCDisplayForEnd().finish(["open", 0])
