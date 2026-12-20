import copy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from yunlu_nodes import display_loop as loop


class TestGuardedDisplay(unittest.TestCase):
    def setUp(self):
        self.flow = ["open", 0]
        self.dyn = SimpleNamespace(has_node=lambda k: k in {"outer", "open"})
        self.child = {"class_type": "easy whileLoopEnd", "inputs": {"flow": self.flow}}
        self.graph = {"expand": {"end": self.child}, "result": (["end", 1],)}

    def execute(self, **kw):
        def run(**args):
            self.assertFalse(any(k.startswith("guard") for k in args))
            self.assertEqual(args["initial_value1"], ["state", 3])
            return self.graph
        parent = type("Parent", (), {"RETURN_TYPES": ("*",) * 19, "FUNCTION": "run", "run": staticmethod(run)})
        mod = SimpleNamespace(NODE_CLASS_MAPPINGS={"easy forLoopEnd": parent})
        with patch.dict(sys.modules, nodes=mod):
            return loop.PPCGuardedDisplayForEnd().finish(
                self.flow, self.dyn, "outerEnd", initial_value1=["state", 3], **kw)

    def test_guard_links_are_separate_from_state(self):
        before = copy.deepcopy(self.graph)
        out = self.execute(guard0=["outer", 2], guard7=["outer", 0])
        child = out["expand"]["end"]
        self.assertEqual(child["class_type"], "PPCGuardedDisplayWhileEnd")
        self.assertEqual(child["inputs"], dict(flow=self.flow, guard0=["outer", 2], guard7=["outer", 0]))
        self.assertEqual(out["result"], self.graph["result"])
        self.assertEqual(before, self.graph)

    def test_unknown_sources_and_missing_links(self):
        for bad in (None, False, ["wrong", 0], ["outer", -1], ["outer", True]):
            child = self.execute(guard0=bad)["expand"]["end"]
            self.assertEqual(child["class_type"], "PPCDisplayWhileEnd")
        self.assertEqual(self.execute()["expand"]["end"]["class_type"], "PPCDisplayWhileEnd")

    def test_ambiguous_or_conflicting_children(self):
        self.child["inputs"]["guard0"] = ["open", 1]
        self.assertEqual(self.execute(guard0=["outer", 2])["expand"]["end"]["class_type"], "PPCDisplayWhileEnd")
        self.graph["expand"]["extra"] = copy.deepcopy(self.child)
        self.assertIs(self.execute(guard1=["outer", 0]), self.graph)

    def test_registration_and_legacy(self):
        for prefix, size in (("For", 19), ("While", 20)):
            old = loop.NODE_CLASS_MAPPINGS["PPCDisplay" + prefix + "End"]
            new = loop.NODE_CLASS_MAPPINGS["PPCGuardedDisplay" + prefix + "End"]
            self.assertEqual(len(new.RETURN_TYPES), size)
            self.assertEqual(new.RETURN_TYPES, old.RETURN_TYPES)
            self.assertNotIn("guard0", old.INPUT_TYPES()["optional"])
            self.assertEqual(new.INPUT_TYPES()["optional"]["guard0"][0], "BOOLEAN")
