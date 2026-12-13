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


if __name__ == "__main__":
    unittest.main()
