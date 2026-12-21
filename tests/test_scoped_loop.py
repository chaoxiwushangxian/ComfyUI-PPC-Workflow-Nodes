import copy
import unittest
from yunlu_nodes.scoped_loop import PPCScopedWhileEnd, specialize


class Graph:
    def __init__(self):
        self.nodes = {
            "start": {"class_type": "Start", "inputs": {}},
            "outer": {"class_type": "Flag", "inputs": {}},
            "a": {"class_type": "A", "inputs": {"data": ["start", 1]}},
            "b": {"class_type": "B", "inputs": {"data": ["start", 1]}},
            "select": {"class_type": "easy ifElse", "inputs": {
                "boolean": ["outer", 2], "on_true": ["a", 0], "on_false": ["b", 0]}},
            "end": {"class_type": "PPCScopedWhileEnd", "inputs": {
                "flow": ["start", 0], "guard0": ["outer", 2], "initial_value0": ["select", 0]}}
        }

    def get_node(self, key):
        return self.nodes[key]


class TestScopedLoop(unittest.TestCase):
    def test_choice_does_not_mutate_prompt(self):
        g = Graph()
        orig = copy.deepcopy(g.nodes)
        for flag, key in ((True, "a"), (False, "b")):
            view = specialize(g, "end", "start", {"guard0": flag})
            inputs = view.get_node("select")["inputs"]
            self.assertEqual(inputs["on_true"], [key, 0])
            self.assertEqual(inputs["on_false"], [key, 0])
            self.assertEqual(g.nodes, orig)

    def test_source_port_and_scope(self):
        for edge in (["outer", 1], ["start", 2], ["a", 2]):
            g = Graph()
            g.get_node("end")["inputs"]["guard0"] = edge
            if edge[0] != "outer":
                g.get_node("select")["inputs"]["boolean"] = edge
            self.assertIs(specialize(g, "end", "start", {"guard0": True}), g)

    def test_unknown_boolean(self):
        g = Graph()
        for flag in (None, 0, 1, "false", [True]):
            self.assertIs(specialize(g, "end", "start", {"guard0": flag}), g)

    def test_empty_and_terminal(self):
        g = Graph()
        flow = ["start", 0]
        lazy = PPCScopedWhileEnd().check_lazy_status
        self.assertEqual(lazy(flow, False, g, "end"), [])
        self.assertEqual(lazy(flow, True, g, "end"), ["guard0"])
        self.assertEqual(lazy(flow, True, g, "end", guard0=False), [])
        g.get_node("end")["inputs"]["guard0"] = ["a", 1]
        self.assertEqual(lazy(flow, True, g, "end"), [])



    def nested(self):
        g = Graph()
        g.nodes["off"] = {"class_type": "PrimitiveBoolean", "inputs": {"value": False}}
        g.nodes["test"] = {"class_type": "easy ifElse", "inputs": {
            "boolean": ["outer", 2], "on_true": ["a", 0], "on_false": ["off", 0]}}
        g.nodes["select"]["inputs"]["boolean"] = ["test", 0]
        g.nodes["end"]["inputs"]["initial_value1"] = ["a", 0]
        return g

    def test_nested_constant(self):
        g = self.nested()
        before = copy.deepcopy(g.nodes)
        result = specialize(g, "end", "start", {"guard0": False}, fold_constants=True)
        self.assertEqual(result.get_node("select")["inputs"],
                         {"boolean": ["off", 0], "on_true": ["b", 0], "on_false": ["b", 0]})
        self.assertEqual(before, g.nodes)
        self.assertIs(PPCScopedWhileEnd.INPUT_TYPES()["optional"]["fold_constants"][1]["default"], False)

    def test_strict_activation(self):
        for setting in (False, 1, None, "True"):
            g = self.nested()
            result = specialize(g, "end", "start", {"guard0": False}, fold_constants=setting)
            self.assertEqual(result.get_node("select"), g.get_node("select"))

    def test_varying_and_untyped(self):
        for value in (0, "False", None, ["outer", 1]):
            g = self.nested()
            g.nodes["off"]["inputs"]["value"] = value
            result = specialize(g, "end", "start", {"guard0": False}, fold_constants=True)
            self.assertEqual(result.get_node("select"), g.get_node("select"))
        g = self.nested()
        result = specialize(g, "end", "start", {"guard0": True}, fold_constants=True)
        self.assertEqual(result.get_node("select"), g.get_node("select"))

    def test_retain_non_switch_and_conflicting_guards(self):
        g = self.nested()
        del g.nodes["end"]["inputs"]["initial_value1"]
        result = specialize(g, "end", "start", {"guard0": False}, fold_constants=True)
        self.assertEqual(result.get_node("select"), g.get_node("select"))
        g.nodes["end"]["inputs"]["guard1"] = ["outer", 2]
        self.assertIs(specialize(g, "end", "start", {"guard0": True, "guard1": False},
                                 fold_constants=True), g)



class TestResolvedConditions(unittest.TestCase):
    def case(self, kind, port=0, output=0):
        g = Graph()
        g.nodes["a"]["class_type"] = kind
        g.nodes["select"]["inputs"]["on_true"] = ["a", port]
        g.nodes["next"] = {"class_type": "easy ifElse", "inputs": {
            "boolean": ["select", output], "on_true": ["select", 0], "on_false": ["b", 0]}}
        g.nodes["end"]["inputs"].update(initial_value0=["next", 0], initial_value1=["select", 0])
        return g

    def test_resolved_boolean_only(self):
        for typ in ("RegexMatch", "GetBoolFromJson"):
            g = self.case(typ)
            old = copy.deepcopy(g.nodes)
            result = specialize(g, "end", "start", {"guard0": True}, fold_constants=True)
            self.assertEqual(result.get_node("next")["inputs"], {
                "boolean": ["a", 0], "on_true": ["select", 0], "on_false": ["b", 0]})
            self.assertEqual(result.get_node("end"), old["end"])
            self.assertEqual(old, g.nodes)

    def test_other_sources_and_ports_unchanged(self):
        for args in (("RegexMatch", 1), ("RegexMatch", 0, 1), ("Sampler",), ("easy ifElseOther",)):
            g = self.case(*args)
            result = specialize(g, "end", "start", {"guard0": True}, fold_constants=True)
            self.assertEqual(result.get_node("next"), g.nodes["next"])

    def test_unknown_and_disabled(self):
        for flag, fold in ((None, True), (1, True), (False, True), (True, 1), (True, False)):
            g = self.case("RegexMatch")
            result = specialize(g, "end", "start", {"guard0": flag}, fold_constants=fold)
            self.assertEqual(result.get_node("next"), g.nodes["next"])


if __name__ == "__main__":
    unittest.main()
