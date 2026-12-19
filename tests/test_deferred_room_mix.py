import hashlib
import json
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

from yunlu_nodes import deferred_room_mix as room


class RoomMixTest(unittest.TestCase):
    def setUp(self):
        self.node = room.PPCDeferredRoomMix()
        self.args = [["a", 3], ["b", 0], ["c", 1], ["d", 2]]

    def test_contract(self):
        ports = self.node.INPUT_TYPES()["required"]
        self.assertEqual(list(ports), ["plan", "audio", "start", "stop", "neighbor_end"])
        self.assertEqual([v[0] for v in ports.values()], ["STRING", "AUDIO", "FLOAT", "FLOAT", "FLOAT"])
        for name in list(ports)[1:]:
            self.assertTrue(ports[name][1]["rawLink"])
            self.assertTrue(ports[name][1]["forceInput"])
        self.assertEqual(self.node.RETURN_TYPES, ("AUDIO",))

    def test_reject_unknown_plan(self):
        for text in ("", None, "{}", '{"nodes":{}}', b"test"):
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                self.node.expand(text, *self.args)

    def test_synthetic_graph(self):
        class Item:
            def __init__(self, name):
                self.name = name
                self.inputs = {}

            def out(self, port):
                return ["scope." + self.name, port]

            def set_input(self, key, value):
                self.inputs[key] = value

        class Builder:
            def __init__(self):
                self.items = {}

            def node(self, kind, id):
                self.items[id] = Item(id)
                return self.items[id]

            def finalize(self):
                return {k: v.inputs for k, v in self.items.items()}

        module = ModuleType("comfy_execution.graph_utils")
        module.GraphBuilder = Builder
        plan = json.dumps({"root": "out", "nodes": {
            "out": {"class_type": "Join", "inputs": {
                "part": ["clip", 2], "end": ["$neighbor_end", 0], "level": 0.5}},
            "clip": {"class_type": "Clip", "inputs": {
                "source": ["$audio", 0], "left": ["$start", 0], "right": ["$stop", 0]}}}})
        with patch.object(room, "_PLAN_SHA256", hashlib.sha256(plan.encode()).hexdigest()), patch.dict(
            sys.modules, {"comfy_execution.graph_utils": module}
        ):
            for bad in (None, ["a", -1], ["a", True], [None, 1], "", ["a"]):
                with self.assertRaisesRegex(ValueError, "connected input"):
                    self.node.expand(plan, bad, *self.args[1:])
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                self.node.expand(plan + " ", *self.args)
            result = self.node.expand(plan, *self.args)
            self.assertEqual(result["result"], (["scope.out", 0],))
            self.assertEqual(result["expand"]["clip"], {
                "source": ["a", 3], "left": ["b", 0], "right": ["c", 1]})
            self.assertEqual(result["expand"]["out"], {
                "part": ["scope.clip", 2], "end": ["d", 2], "level": 0.5})
