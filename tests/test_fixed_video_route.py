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

    def test_scoped_reduced_control_keeps_existing_paths(self):
        pin = route._SCOPED_REDUCED_CONTROL_SHA256
        self.assertEqual(pin, "cdefb0fff4fa2f6210830253126f68b468f4d8d0766f10e069571b27448b30f9")
        self.assertIn(pin, self.obj.DESCRIPTION)
        self.assertNotEqual(pin, route._SCOPED_CONCISE_SHA256)
        outer = {
            "x": {"class_type": "Fixture", "inputs": {"plan": ""}},
            "relay": {"class_type": "Relay", "inputs": {"value": ["x", 0]}},
            "sink": {"class_type": "Store", "inputs": {"result": ["relay", 0]}},
        }
        spec = json.loads(self.plan)
        spec["base"]["early"] = ["Flag", {}]
        spec["base"]["guard"] = ["Choice", {"flag1": ["early", 0], "flag2": ["early", 1],
                                             "fallback": ["early", 2]}]
        for index in range(64):
            bits = format(index, "06b")
            selected = "a" if bits[4] == "1" else "b"
            spec["routes"][bits] = {
                "order": [selected, "c"],
                "links": {"c": {"image": [selected, 0]}},
                "end": ["c", 0],
            }
        for branch in spec["routes"].values():
            branch["order"].extend(["early", "guard"])
        normalized = {k: [n["class_type"], n["inputs"]] for k, n in outer.items()}
        spec["outer"] = digest(json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_REDUCED_CONTROL_SHA256", digest(plan)):
            for index in range(64):
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(format(index, "06b"))}
                result = self.obj.assemble(plan, outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertNotIn("b" if index & 2 else "a", result["expand"])
                self.assertNotIn("relay", result["expand"])
                self.assertNotIn("sink", result["expand"])
                self.assertEqual(result["expand"]["guard"].inputs["flag1"], ["local.early", 0])
                self.assertEqual(result["expand"]["guard"].inputs["flag2"], ["local.early", 1])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 0] if index & 2 else ["local.b", 0])
            for end in (["x", 0], ["relay", 1], ["relay", False]):
                outer["sink"]["inputs"]["result"] = end
                with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                    self.obj.assemble(plan, outer, "x", **self.flags)

    def test_scoped_concise_retains_prior_routes(self):
        pin = route._SCOPED_CONCISE_SHA256
        self.assertEqual(pin, "0f2bd1f0c625b93e6a0c910f523693822ca093bb0d2ac5e902e516ba549ecc07")
        self.assertIn(pin, self.obj.DESCRIPTION)
        self.assertNotEqual(pin, route._SCOPED_EXTERIOR_ACTION_SHA256)
        outer = {
            "x": {"class_type": "Fixture", "inputs": {"plan": ""}},
            "relay": {"class_type": "Relay", "inputs": {"value": ["x", 0]}},
            "sink": {"class_type": "Store", "inputs": {"result": ["relay", 0]}},
        }
        spec = json.loads(self.plan)
        spec["base"]["early"] = ["Flag", {}]
        spec["base"]["guard"] = ["Choice", {"flag1": ["early", 0], "flag2": ["early", 1],
                                             "fallback": ["early", 2]}]
        for index in range(64):
            bits = format(index, "06b")
            selected = "a" if bits[4] == "1" else "b"
            spec["routes"][bits] = {
                "order": [selected, "c"],
                "links": {"c": {"image": [selected, 0]}},
                "end": ["c", 0],
            }
        for branch in spec["routes"].values():
            branch["order"].extend(["early", "guard"])
        normalized = {k: [n["class_type"], n["inputs"]] for k, n in outer.items()}
        spec["outer"] = digest(json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_CONCISE_SHA256", digest(plan)):
            for index in range(64):
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(format(index, "06b"))}
                result = self.obj.assemble(plan, outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertNotIn("b" if index & 2 else "a", result["expand"])
                self.assertNotIn("relay", result["expand"])
                self.assertNotIn("sink", result["expand"])
                self.assertEqual(result["expand"]["guard"].inputs["flag1"], ["local.early", 0])
                self.assertEqual(result["expand"]["guard"].inputs["flag2"], ["local.early", 1])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 0] if index & 2 else ["local.b", 0])
            for end in (["x", 0], ["relay", 1], ["relay", False]):
                outer["sink"]["inputs"]["result"] = end
                with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                    self.obj.assemble(plan, outer, "x", **self.flags)

    def test_scoped_exterior_action_keeps_existing_routes(self):
        pin = route._SCOPED_EXTERIOR_ACTION_SHA256
        self.assertEqual(pin, "ac03921539866859482a79cef01f2768a601d32b72d723d65f536076197dcee7")
        self.assertIn(pin, self.obj.DESCRIPTION)
        self.assertNotEqual(pin, route._SCOPED_CLOCK_GATE_SHA256)
        outer = {
            "x": {"class_type": "Fixture", "inputs": {"plan": ""}},
            "relay": {"class_type": "Relay", "inputs": {"value": ["x", 0]}},
            "sink": {"class_type": "Store", "inputs": {"result": ["relay", 0]}},
        }
        spec = json.loads(self.plan)
        spec["base"]["early"] = ["Flag", {}]
        spec["base"]["guard"] = ["Choice", {"flag1": ["early", 0], "flag2": ["early", 1],
                                             "fallback": ["early", 2]}]
        for index in range(64):
            bits = format(index, "06b")
            selected = "a" if bits[4] == "1" else "b"
            spec["routes"][bits] = {
                "order": [selected, "c"],
                "links": {"c": {"image": [selected, 0]}},
                "end": ["c", 0],
            }
        for branch in spec["routes"].values():
            branch["order"].extend(["early", "guard"])
        normalized = {k: [n["class_type"], n["inputs"]] for k, n in outer.items()}
        spec["outer"] = digest(json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_EXTERIOR_ACTION_SHA256", digest(plan)):
            for index in range(64):
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(format(index, "06b"))}
                result = self.obj.assemble(plan, outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertNotIn("b" if index & 2 else "a", result["expand"])
                self.assertNotIn("relay", result["expand"])
                self.assertNotIn("sink", result["expand"])
                self.assertEqual(result["expand"]["guard"].inputs["flag1"], ["local.early", 0])
                self.assertEqual(result["expand"]["guard"].inputs["flag2"], ["local.early", 1])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 0] if index & 2 else ["local.b", 0])
            for end in (["x", 0], ["relay", 1], ["relay", False]):
                outer["sink"]["inputs"]["result"] = end
                with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                    self.obj.assemble(plan, outer, "x", **self.flags)

    def test_scoped_clock_gate_keeps_existing_paths(self):
        pin = route._SCOPED_CLOCK_GATE_SHA256
        self.assertEqual(pin, "4977e8e1a425f5afd08586a86c4344adbbd990b8663708faddc060ff939006fe")
        self.assertIn(pin, self.obj.DESCRIPTION)
        self.assertNotEqual(pin, route._SCOPED_NARRATION_GATE_SHA256)
        outer = {
            "x": {"class_type": "Fixture", "inputs": {"plan": ""}},
            "relay": {"class_type": "Relay", "inputs": {"value": ["x", 0]}},
            "sink": {"class_type": "Store", "inputs": {"result": ["relay", 0]}},
        }
        spec = json.loads(self.plan)
        spec["base"]["early"] = ["Flag", {}]
        spec["base"]["guard"] = ["Choice", {"flag1": ["early", 0], "flag2": ["early", 1],
                                             "fallback": ["early", 2]}]
        for index in range(64):
            bits = format(index, "06b")
            selected = "a" if bits[4] == "1" else "b"
            spec["routes"][bits] = {
                "order": [selected, "c"],
                "links": {"c": {"image": [selected, 0]}},
                "end": ["c", 0],
            }
        for branch in spec["routes"].values():
            branch["order"].extend(["early", "guard"])
        normalized = {k: [n["class_type"], n["inputs"]] for k, n in outer.items()}
        spec["outer"] = digest(json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_CLOCK_GATE_SHA256", digest(plan)):
            for index in range(64):
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(format(index, "06b"))}
                result = self.obj.assemble(plan, outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertNotIn("b" if index & 2 else "a", result["expand"])
                self.assertNotIn("relay", result["expand"])
                self.assertNotIn("sink", result["expand"])
                self.assertEqual(result["expand"]["guard"].inputs["flag1"], ["local.early", 0])
                self.assertEqual(result["expand"]["guard"].inputs["flag2"], ["local.early", 1])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 0] if index & 2 else ["local.b", 0])
            for end in (["x", 0], ["relay", 1], ["relay", False]):
                outer["sink"]["inputs"]["result"] = end
                with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                    self.obj.assemble(plan, outer, "x", **self.flags)

    def test_scoped_narration_gate_keeps_other_guards_local(self):
        pin = route._SCOPED_NARRATION_GATE_SHA256
        self.assertEqual(pin, "a7aca0e4e94e30db9857895445a8c7ae125d84f222df944a2ce09a9313867c26")
        self.assertIn(pin, self.obj.DESCRIPTION)
        self.assertNotEqual(pin, route._SCOPED_NARRATION_VIEW_SHA256)
        outer = {
            "x": {"class_type": "Fixture", "inputs": {"plan": ""}},
            "relay": {"class_type": "Relay", "inputs": {"value": ["x", 0]}},
            "sink": {"class_type": "Store", "inputs": {"result": ["relay", 0]}},
        }
        spec = json.loads(self.plan)
        spec["base"]["early"] = ["Flag", {}]
        spec["base"]["guard"] = ["Choice", {"flag1": ["early", 0], "flag2": ["early", 1],
                                             "fallback": ["early", 2]}]
        for index in range(64):
            bits = format(index, "06b")
            selected = "a" if bits[3] == "1" else "b"
            spec["routes"][bits] = {
                "order": [selected, "c"],
                "links": {"c": {"image": [selected, 0]}},
                "end": ["c", 0],
            }
        for branch in spec["routes"].values():
            branch["order"].extend(["early", "guard"])
        normalized = {k: [n["class_type"], n["inputs"]] for k, n in outer.items()}
        spec["outer"] = digest(json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_NARRATION_GATE_SHA256", digest(plan)):
            for index in range(64):
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(format(index, "06b"))}
                result = self.obj.assemble(plan, outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertNotIn("b" if index & 4 else "a", result["expand"])
                self.assertNotIn("relay", result["expand"])
                self.assertNotIn("sink", result["expand"])
                self.assertEqual(result["expand"]["guard"].inputs["flag1"], ["local.early", 0])
                self.assertEqual(result["expand"]["guard"].inputs["flag2"], ["local.early", 1])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 0] if index & 4 else ["local.b", 0])
            for end in (["x", 0], ["relay", 1], ["relay", False]):
                outer["sink"]["inputs"]["result"] = end
                with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                    self.obj.assemble(plan, outer, "x", **self.flags)

    def test_scoped_narration_view_keeps_local_candidates_independent(self):
        pin = route._SCOPED_NARRATION_VIEW_SHA256
        self.assertEqual(pin, "5bfacebcb1ba0cf92bffbcfd2bcef3333b6999c36fe69db095728c65f3223a05")
        self.assertIn(pin, self.obj.DESCRIPTION)
        self.assertNotEqual(pin, route._SCOPED_RETURN_REFERENCE_SHA256)
        outer = {
            "x": {"class_type": "Fixture", "inputs": {"plan": ""}},
            "relay": {"class_type": "Relay", "inputs": {"value": ["x", 0]}},
            "sink": {"class_type": "Store", "inputs": {"result": ["relay", 0]}},
        }
        spec = json.loads(self.plan)
        spec["base"]["early"] = ["Flag", {}]
        spec["base"]["guard"] = ["Choice", {"flag1": ["early", 0], "flag2": ["a", 0],
                                             "fallback": ["a", 1]}]
        for branch in spec["routes"].values():
            branch["order"].extend(["early", "guard"])
        normalized = {k: [n["class_type"], n["inputs"]] for k, n in outer.items()}
        spec["outer"] = digest(json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_NARRATION_VIEW_SHA256", digest(plan)):
            for index in range(64):
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(format(index, "06b"))}
                result = self.obj.assemble(plan, outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertNotIn("relay", result["expand"])
                self.assertNotIn("sink", result["expand"])
                self.assertEqual(result["expand"]["guard"].inputs["flag1"], ["local.early", 0])
                self.assertEqual(result["expand"]["guard"].inputs["flag2"], ["local.a", 0])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 1] if index == 1 else ["local.b", 0])
            for end in (["x", 0], ["relay", 1], ["relay", False]):
                outer["sink"]["inputs"]["result"] = end
                with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                    self.obj.assemble(plan, outer, "x", **self.flags)

    def test_scoped_return_reference_preserves_a_guard_independent_of_the_last_flag(self):
        pin = route._SCOPED_RETURN_REFERENCE_SHA256
        self.assertEqual(pin, "a5042b7a6866c6cd7b3d843d233497c7a70daa40312427e93064e5dadb7874b4")
        self.assertIn(pin, self.obj.DESCRIPTION)
        self.assertNotEqual(pin, route._SCOPED_OUTPUT_BOUNDARY_SHA256)
        outer = {
            "x": {"class_type": "Fixture", "inputs": {"plan": ""}},
            "relay": {"class_type": "Relay", "inputs": {"value": ["x", 0]}},
            "sink": {"class_type": "Store", "inputs": {"result": ["relay", 0]}},
        }
        spec = json.loads(self.plan)
        spec["base"]["early"] = ["Flag", {}]
        spec["base"]["guard"] = ["Choice", {"flag1": ["early", 0], "flag2": ["a", 1],
                                             "fallback": ["a", 0]}]
        for branch in spec["routes"].values():
            branch["order"].extend(["early", "guard"])
        normalized = {k: [n["class_type"], n["inputs"]] for k, n in outer.items()}
        spec["outer"] = digest(json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_RETURN_REFERENCE_SHA256", digest(plan)):
            for index in range(64):
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(format(index, "06b"))}
                result = self.obj.assemble(plan, outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertNotIn("relay", result["expand"])
                self.assertNotIn("sink", result["expand"])
                self.assertEqual(result["expand"]["guard"].inputs["flag1"], ["local.early", 0])
                self.assertEqual(result["expand"]["guard"].inputs["flag2"], ["local.a", 1])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 1] if index == 1 else ["local.b", 0])
            for end in (["x", 0], ["relay", 1], ["relay", False]):
                outer["sink"]["inputs"]["result"] = end
                with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                    self.obj.assemble(plan, outer, "x", **self.flags)

    def test_scoped_output_boundary_keeps_final_consumer_outside_expansion(self):
        pin = route._SCOPED_OUTPUT_BOUNDARY_SHA256
        self.assertEqual(pin, "76301f9a8350ffbdcb97ac548a1c890535acb16587beac0a267c10ebe68a20a5")
        self.assertIn(pin, self.obj.DESCRIPTION)
        self.assertNotEqual(pin, route._SCOPED_INPUT_ROUTES_SHA256)
        outer = {
            "x": {"class_type": "Fixture", "inputs": {"plan": ""}},
            "relay": {"class_type": "Relay", "inputs": {"value": ["x", 0]}},
            "sink": {"class_type": "Store", "inputs": {"result": ["relay", 0]}},
        }
        spec = json.loads(self.plan)
        normalized = {k: [n["class_type"], n["inputs"]] for k, n in outer.items()}
        spec["outer"] = digest(json.dumps(normalized, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_OUTPUT_BOUNDARY_SHA256", digest(plan)):
            for index in range(64):
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(format(index, "06b"))}
                result = self.obj.assemble(plan, outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertNotIn("relay", result["expand"])
                self.assertNotIn("sink", result["expand"])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 1] if index == 1 else ["local.b", 0])
            for end in (["x", 0], ["relay", 1], ["relay", False]):
                outer["sink"]["inputs"]["result"] = end
                with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                    self.obj.assemble(plan, outer, "x", **self.flags)

    def test_scoped_input_routes_are_pinned_and_keep_all_six_flags(self):
        pin = route._SCOPED_INPUT_ROUTES_SHA256
        self.assertEqual(pin, "aaa8e135691bbbee6a845a32cd18f312c093429fee013ffad04ca7575f9ec74c")
        self.assertIn(pin, self.obj.DESCRIPTION)
        spec = json.loads(self.plan)
        for number in range(64):
            bits = format(number, "06b")
            spec["routes"][bits] = {
                "order": ["a", "c"],
                "links": {"c": {"image": ["a", 0], "marker": bits}},
                "end": ["c", 0],
            }
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_INPUT_ROUTES_SHA256", digest(plan)):
            for bits in spec["routes"]:
                flags = {f"flag{i}": bit == "1" for i, bit in enumerate(bits)}
                out = self.obj.assemble(plan, self.outer, "x", **flags)
                self.assertEqual(set(out["expand"]), {"a", "c"})
                self.assertEqual(out["expand"]["c"].inputs, {"image": ["local.a", 0], "marker": bits})
                self.assertEqual(out["result"], (["local.c", 0],))
            for k in self.flags:
                for bad in (0, 1, "false", "true", None, [], {}):
                    with self.assertRaisesRegex(ValueError, "Non-boolean route"):
                        self.obj.assemble(plan, self.outer, "x", **{**self.flags, k: bad})
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(plan + " ", self.outer, "x", **self.flags)
            self.outer["x"]["inputs"]["extra"] = 0
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_bound_single_source_menu_is_copied_only_for_eligible_form(self):
        self._check_bound_source_menu("_BOUND_SINGLE_SOURCE_SHA256")

    def test_bound_protected_menu_is_copied_only_for_eligible_form(self):
        self.assertRegex(route._BOUND_PROTECTED_SOURCE_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._BOUND_PROTECTED_SOURCE_SHA256, route._BOUND_SINGLE_SOURCE_SHA256)
        self._check_bound_source_menu("_BOUND_PROTECTED_SOURCE_SHA256")

    def test_bound_scoped_shots_menu_only_for_eligible_form(self):
        self.assertRegex(route._BOUND_SCOPED_SHOTS_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotIn(route._BOUND_SCOPED_SHOTS_SHA256, (route._BOUND_SINGLE_SOURCE_SHA256, route._BOUND_PROTECTED_SOURCE_SHA256))
        self._check_bound_source_menu("_BOUND_SCOPED_SHOTS_SHA256")

    def test_bound_both_guards_menu_only_for_eligible_form(self):
        self.assertRegex(route._BOUND_BOTH_GUARDS_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotIn(route._BOUND_BOTH_GUARDS_SHA256, (route._BOUND_SINGLE_SOURCE_SHA256, route._BOUND_SCOPED_SHOTS_SHA256))
        self._check_bound_source_menu("_BOUND_BOTH_GUARDS_SHA256")

    def test_bound_hold_delta_only_on_exact_selection(self):
        self.assertRegex(route._BOUND_HOLD_DELTA_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._BOUND_HOLD_DELTA_SHA256, route._BOUND_BOTH_GUARDS_SHA256)
        self._check_bound_source_menu("_BOUND_HOLD_DELTA_SHA256")

    def test_bound_pruned_hold_only_on_exact_selection(self):
        self.assertRegex(route._BOUND_PRUNED_HOLD_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._BOUND_PRUNED_HOLD_SHA256, route._BOUND_HOLD_DELTA_SHA256)
        self._check_bound_source_menu("_BOUND_PRUNED_HOLD_SHA256")

    def _check_bound_source_menu(self, pin):
        fields = {"232": "value", "132": "value", "990021": "index", "voice": "audio", "other": "audio"}
        inputs = {
            "232": ("PrimitiveStringMultiline", {"value": "demo"}),
            "132": ("PrimitiveFloat", {"value": 4}),
            "990021": ("Switch", {"value0": "a", "value1": "b", "index": 0}),
            "voice": ("LoadAudio", {"audio": "one"}),
            "other": ("LoadAudio", {"audio": "None"}),
            "out": ("Fixture", {"plan": ""}),
        }
        outer = {key: {"class_type": kind, "inputs": dict(args)} for key, (kind, args) in inputs.items()}
        for key, field in fields.items():
            inputs[key][1][field] = None
        spec = {
            "outer": digest(json.dumps(inputs, sort_keys=True, separators=(",", ":"))),
            "fields": fields, "routes": {},
            "base": {"base": ["Original", {}]}, "default": ["base", 0],
            "tests": {"filled": ["voice"], "fixed": {"other": "None"},
                      "require": ["demo"], "exclude": ["skip"]},
            "fast": {"990021": ["Switch", {"index": None, "value0": "a", "value1": "b"}]},
            "fast_end": ["990021", 0],
        }
        if pin in ("_BOUND_PRUNED_HOLD_SHA256", "_BOUND_HOLD_DELTA_SHA256"):
            spec["hold_delta"] = {"extra": ["TestHold", {"input": ["990021", 0]}]}
            spec["hold_end"] = ["extra", 0]
            if pin == "_BOUND_PRUNED_HOLD_SHA256":
                spec["fast"]["ordinary"] = ["Ordinary", {}]
                spec["hold_remove"] = ["ordinary"]
        plan = json.dumps(spec)
        outer["out"]["inputs"]["plan"] = plan
        flags = dict.fromkeys(self.flags, False)

        def call():
            return self.obj.assemble(plan, outer, "out", **flags)["expand"]

        with self.assertRaises(ValueError):
            call()
        with patch.object(route, pin, digest(plan)):
            for index in (1, 0):
                outer["990021"]["inputs"]["index"] = index
                self.assertEqual(call()["990021"].inputs["index"], index)
            for key, value in (("voice", "None"), ("other", "second"), ("232", "demo skip"),
                               ("232", "demo" * 4001), ("132", 0), ("132", 121)):
                with patch.dict(outer[key]["inputs"], {fields[key]: value}):
                    self.assertEqual(list(call()), ["base"])
            if pin in ("_BOUND_PRUNED_HOLD_SHA256", "_BOUND_HOLD_DELTA_SHA256"):
                for mask in range(64):
                    with patch.dict(flags, {f"flag{i}": bool(mask & (1 << i)) for i in range(6)}):
                        fast = ["990021", "ordinary"] if pin == "_BOUND_PRUNED_HOLD_SHA256" else ["990021"]
                        expected = ["990021", "extra"] if mask == 3 else (fast if mask == 0 else ["base"])
                        self.assertEqual(list(call()), expected)
                        if mask == 3:
                            with patch.dict(outer["232"]["inputs"], {"value": "demo skip"}):
                                self.assertEqual(list(call()), ["base"])
                            with patch.dict(outer["132"]["inputs"], {"value": 121}):
                                self.assertEqual(list(call()), ["base"])
            for flag in flags:
                with patch.dict(flags, {flag: True}):
                    self.assertEqual(list(call()), ["base"])
            with patch.dict(outer["990021"]["inputs"], {"index": 2}):
                with self.assertRaises(ValueError):
                    call()

    def test_fixed_paths_validate_plan_and_controls(self):
        self.assertRegex(route._BOUND_STATIC_PATHS_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._BOUND_STATIC_PATHS_SHA256, route._BOUND_PRUNED_HOLD_SHA256)
        with self.assertRaises(ValueError):
            self.obj.assemble(self.plan, self.outer, "x", **self.flags)
        with patch.object(route, "_BOUND_STATIC_PATHS_SHA256", digest(self.plan)):
            for i in range(64):
                inputs = {f"flag{n}": bool(i & (32 >> n)) for n in range(6)}
                result = self.obj.assemble(self.plan, self.outer, "x", **inputs)
                chosen = i == 1
                self.assertEqual(list(result["expand"]), ["a", "c"] if chosen else ["a", "b", "c"])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 1] if chosen else ["local.b", 0])
            for bad in (0, None, "false", 1):
                with self.assertRaises(ValueError):
                    self.obj.assemble(self.plan, self.outer, "x", **dict(self.flags, flag0=bad))
            with self.assertRaises(ValueError):
                self.obj.assemble(self.plan + " ", self.outer, "x", **self.flags)
            changed = {"x": {"class_type": "Unrelated", "inputs": {"plan": self.plan}}}
            with self.assertRaises(ValueError):
                self.obj.assemble(self.plan, changed, "x", **self.flags)

    def test_single_still_route_requires_exact_plan_and_typed_flags(self):
        self.plan = self.plan.replace('"000001"', '"000010"')
        self.outer["x"]["inputs"]["plan"] = self.plan
        self.flags.update(flag4=True, flag5=False)
        self.assertRegex(route._BOUND_SINGLE_STILL_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._BOUND_SINGLE_STILL_SHA256, route._BOUND_STATIC_PATHS_SHA256)
        with self.assertRaises(ValueError):
            self.obj.assemble(self.plan, self.outer, "x", **self.flags)
        with patch.object(route, "_BOUND_SINGLE_STILL_SHA256", digest(self.plan)):
            for i in range(64):
                inputs = {f"flag{n}": bool(i & (32 >> n)) for n in range(6)}
                result = self.obj.assemble(self.plan, self.outer, "x", **inputs)
                chosen = i == 2
                self.assertEqual(list(result["expand"]), ["a", "c"] if chosen else ["a", "b", "c"])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 ["local.a", 1] if chosen else ["local.b", 0])
            for bad in (0, None, "false", 1):
                with self.assertRaises(ValueError):
                    self.obj.assemble(self.plan, self.outer, "x", **dict(self.flags, flag0=bad))
            with self.assertRaises(ValueError):
                self.obj.assemble(self.plan + " ", self.outer, "x", **self.flags)
            changed = {"x": {"class_type": "Unrelated", "inputs": {"plan": self.plan}}}
            with self.assertRaises(ValueError):
                self.obj.assemble(self.plan, changed, "x", **self.flags)

    def test_multi_input_partition_preserves_legacy_fallback(self):
        key = "_BOUND_MULTISHOT_INPUT_SHA256"
        self.assertRegex(getattr(route, key), r"^[a-f0-9]{64}$")
        self.assertNotEqual(getattr(route, key), route._BOUND_SINGLE_STILL_SHA256)
        spec = json.loads(self.plan)
        spec["routes"]["000011"] = {
            "order": ["a", "b", "c"], "links": {"c": {"image": ["a", 0]}},
            "end": ["c", 0],
        }
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with self.assertRaises(ValueError):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, key, digest(plan)):
            for index in range(64):
                flags = {f"flag{n}": bool(index & (32 >> n)) for n in range(6)}
                result = self.obj.assemble(plan, self.outer, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertEqual(list(result["expand"]), ["a", "c"] if index == 1 else ["a", "b", "c"])
                self.assertEqual(result["expand"]["c"].inputs["image"],
                                 {1: ["local.a", 1], 3: ["local.a", 0]}.get(index, ["local.b", 0]))
            for bad in [0, 1, None, "false", "true"]:
                with self.assertRaises(ValueError):
                    self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag5=bad))
            with self.assertRaises(ValueError):
                self.obj.assemble(plan + " ", self.outer, "x", **self.flags)
            self.outer["x"]["inputs"]["unknown"] = True
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_grouped_window_fields_are_scoped_to_the_selected_route(self):
        key = "_GROUPED_INPUT_SHA256"
        self.assertRegex(getattr(route, key), r"^[a-f0-9]{64}$")
        self.assertNotEqual(getattr(route, key), route._BOUND_MULTISHOT_INPUT_SHA256)
        spec = json.loads(self.plan)
        for index in (1, 3):
            spec["routes"][f"{index:06b}"] = {
                "order": ["a", "b", "c"],
                "extra": {"b": ["Fields", {"data": ["a", 0]}]},
                "links": {"c": {"image": ["b", index]}},
                "end": ["c", 0],
            }
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with self.assertRaises(ValueError):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, key, digest(plan)):
            for index in range(64):
                flags = {f"flag{n}": bool(index & (32 >> n)) for n in range(6)}
                out = self.obj.assemble(plan, self.outer, "x", **flags)
                items = out["expand"]
                self.assertEqual(out["result"], (["local.c", 0],))
                hit = index in (1, 3)
                self.assertEqual(items["b"].kind, "Fields" if hit else "Other")
                self.assertEqual(items["b"].inputs, {"data": ["local.a", 0]} if hit else {})
                self.assertEqual(items["c"].inputs["image"], ["local.b", index if hit else 0])
            with self.assertRaises(ValueError):
                self.obj.assemble(plan + " ", self.outer, "x", **self.flags)
            for bad in (0, 1, None, "false"):
                with self.assertRaises(ValueError):
                    self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag5=bad))
            self.outer["x"]["inputs"]["unexpected"] = True
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_speech_guard_route_keeps_checks_across_alternating_selections(self):
        pin = "_SPEECH_GUARD_SHA256"
        self.assertRegex(getattr(route, pin), r"^[a-f0-9]{64}$")
        self.assertNotEqual(getattr(route, pin), route._GROUPED_INPUT_SHA256)
        spec = json.loads(self.plan)
        spec["base"]["check"] = ["Check", {"signal": ["a", 1]}]
        spec["base"]["c"][1]["image"] = ["check", 0]
        spec["routes"]["000001"] = {
            "order": ["a", "b", "check", "c"],
            "extra": {"b": ["Fields", {"data": ["a", 0]}]},
            "links": {"check": {"signal": ["b", 2]}},
            "end": ["c", 0],
        }
        spec["routes"]["000010"] = {
            "order": ["a", "c"], "links": {"c": {"image": ["a", 0]}}, "end": ["c", 0],
        }
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with self.assertRaises(ValueError):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, pin, digest(plan)):
            for index in [1, 2, 1, 0, 1, *range(64)]:
                flags = {f"flag{n}": bool(index & (32 >> n)) for n in range(6)}
                out = self.obj.assemble(plan, self.outer, "x", **flags)
                nodes = out["expand"]
                self.assertEqual(out["result"], (["local.c", 0],))
                if index == 2:
                    self.assertEqual(set(nodes), {"a", "c"})
                    self.assertEqual(nodes["c"].inputs["image"], ["local.a", 0])
                    continue
                self.assertEqual(nodes["c"].inputs["image"], ["local.check", 0])
                self.assertEqual(nodes["check"].inputs["signal"], ["local.b", 2] if index == 1 else ["local.a", 1])
                self.assertEqual(nodes["b"].kind, "Fields" if index == 1 else "Other")
            with self.assertRaises(ValueError):
                self.obj.assemble(plan + " ", self.outer, "x", **self.flags)
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag0=0))

    def test_join_trial_scopes_review_and_preserves_unselected_branch(self):
        pin = "_JOIN_TRIAL_SHA256"
        self.assertRegex(getattr(route, pin), r"^[a-f0-9]{64}$")
        self.assertNotEqual(getattr(route, pin), route._SPEECH_GUARD_SHA256)
        spec = json.loads(self.plan)
        spec["base"]["review"] = ["Review", {"current": ["a", 0]}]
        spec["routes"]["000001"] = {
            "order": ["a", "b", "review", "c"], "end": ["c", 0],
            "links": {"review": {"current": ["b", 1]}, "c": {"image": ["review", 0]}},
        }
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with self.assertRaises(ValueError):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, pin, digest(plan)):
            for index in [1, 2, 1, 0, *range(64)]:
                flags = {f"flag{n}": bool(index & (32 >> n)) for n in range(6)}
                nodes = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                if index == 1:
                    self.assertEqual(nodes["review"].inputs["current"], ["local.b", 1])
                    self.assertEqual(nodes["c"].inputs["image"], ["local.review", 0])
                else:
                    self.assertEqual(nodes["review"].inputs["current"], ["local.a", 0])
                    self.assertNotEqual(nodes["c"].inputs["image"], ["local.review", 0])
            with self.assertRaises(ValueError):
                self.obj.assemble(plan + " ", self.outer, "x", **self.flags)
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag0=0))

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

    def test_scoped_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2414_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_isolated_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2424_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_voice_scope_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2426_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_identity_restore_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2430_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_joined_schedule_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2434_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_unoccupied_scene_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2438_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_scoped_image_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2453_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_silent_product_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2464_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_silent_scenery_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2470_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_aligned_pairs_start_text_limits_and_fallback(self):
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
        with patch.object(route, "_FIRST2479_SHA256", digest(plan)):
            for value, size in (("", 3), ("  ", 3), ("a", 2), ("a" * 16000, 2), ("a" * 16001, 3), ("字" * 16000, 2), ("字" * 16001, 3), ("a" * 32000, 3)):
                text["value"] = value
                out = self.obj.assemble(plan, self.outer, "x", **self.flags)
                self.assertEqual(len(out["expand"]), size)
            text["value"] = 1
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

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
        for key in ("_BOUND2154_SHA256", "_RELEASE2153_SHA256", "_PASS2152_SHA256", "_FIELDS2148_SHA256", "_TAIL_TEXTURE2146_SHA256", "_PAIR_EDGE2141_SHA256", "_VOICE_TYPED_SLOTS_SHA256", "_VOICE2133_SHA256", "_REUSE2130_SHA256", "_BOTH2125_SHA256", "_LAYERS2123_SHA256", "_EARLY2121_SHA256", "_FIRST2116_SHA256", "_COMPACT_SHA256", "_FORMAL18_TEST_SHA256", "_SLOT_SHA256", "_PROTECTED_SLOT_SHA256", "_FALLBACK_SLOT_SHA256", "_TEXT_SLOT_SHA256", "_ORDINARY_SHA256", "_SEQUENCE_SHA256", "_AUDIO_SCOPE_SHA256", "_PREPARED_SHA256"):
            with patch.object(route, key, digest(plan)):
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

    def test_inventory_routes_and_unchanged_fallback(self):
        spec = json.loads(self.plan)
        spec["fields"] = {"t": "value"}
        exterior = {
            "x": ["Fixture", {"plan": "", "inventory": ["s", 0]}],
            "t": ["PrimitiveStringMultiline", {"value": None}],
            "s": ["Source", {}],
        }
        spec["outer"] = digest(json.dumps(exterior, sort_keys=True, separators=(",", ":")))
        spec["single"] = {"000001": {
            "extra": {"d": ["Extra", {"value": ["a", 0]}]},
            "order": ["a", "d", "c"],
            "links": {"c": {"image": ["d", 0]}},
            "end": ["c", 0],
        }}
        plan = json.dumps(spec)
        self.outer["x"]["inputs"].update(plan=plan, inventory=["s", 0])
        self.outer["s"] = {"class_type": "Source", "inputs": {}}
        self.outer["t"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "ok"}}

        def dispatch(value):
            return self.obj.assemble(plan, self.outer, "x", inventory=value, **self.flags)["expand"]

        with patch.object(route, "_INVENTORY_SHA256", digest(plan)):
            one = ",".join(["True"] * 8 + ["False"])
            chosen = dispatch(one)
            self.assertEqual(list(chosen), ["a", "d", "c"])
            self.assertEqual(chosen["c"].inputs["image"], ["local.d", 0])
            self.assertEqual(chosen["d"].inputs["value"], ["local.a", 0])
            for invalid in (None, 1, [], "", "true", one + ",", one + " ", "0," * 8 + "0"):
                self.assertEqual(list(dispatch(invalid)), ["a", "c"])
            self.outer["t"]["inputs"]["value"] = " "
            self.assertEqual(list(dispatch(one)), ["a", "b", "c"])
            self.outer["t"]["inputs"]["value"] = "ok"
            self.flags["flag0"] = True
            self.assertEqual(list(dispatch(one)), ["a", "b", "c"])
            self.outer["x"]["inputs"]["inventory"] = ["t", 0]
            with self.assertRaises(ValueError):
                dispatch(one)

    def test_inventory_boolean_encodings(self):
        for mask in range(512):
            for absent, present in (("1", "0"), ("True", "False")):
                value = ",".join(present if mask & (1 << i) else absent for i in range(9))
                self.assertEqual(route._single_image(value), bin(mask).count("1") <= 1)

    def test_form_conditioned_routing(self):
        spec = json.loads(self.plan)
        spec["fields"] = {"t": "value", "p": "image", "m": "index"}
        exterior = {
            "x": ["Fixture", {"plan": "", "inventory": ["s", 0]}],
            "t": ["PrimitiveStringMultiline", {"value": None}],
            "p": ["Picture", {"image": None}],
            "m": ["Menu", {"index": None, "value0": "a", "value1": "b"}],
            "s": ["Source", {}],
        }
        spec["outer"] = digest(json.dumps(exterior, sort_keys=True, separators=(",", ":")))
        spec["single"] = {}
        spec["conditioned"] = {"000001": {
            "tests": {"fixed": {"m": 0}, "filled": ["p"],
                      "require": ["circle", "green"], "exclude": ["square"]},
            "choice": {"extra": {"d": ["Special", {"value": ["a", 0]}]},
                       "order": ["a", "d", "c"], "links": {"c": {"image": ["d", 0]}},
                       "end": ["c", 0]},
        }}
        plan = json.dumps(spec)
        outer = {k: {"class_type": t, "inputs": dict(v)} for k, (t, v) in exterior.items()}
        outer["x"]["inputs"]["plan"] = plan
        one = "0," + ",".join(["1"] * 8)

        def run(text="green circle", picture="image.png", menu=0, inv=one):
            outer["t"]["inputs"]["value"] = text
            outer["p"]["inputs"]["image"] = picture
            outer["m"]["inputs"]["index"] = menu
            return list(self.obj.assemble(plan, outer, "x", inventory=inv, **self.flags)["expand"])

        with patch.object(route, "_CONDITIONED_SHA256", digest(plan)):
            self.assertEqual(run(), ["a", "d", "c"])
            for args in (dict(text="green"), dict(text="green circle square"),
                         dict(picture="None"), dict(picture=" "), dict(menu=1),
                         dict(inv=None), dict(inv="1,0,1,1,1,1,1,1,1"),
                         dict(inv="0,0,1,1,1,1,1,1,1"), dict(inv="1,1,1,1,1,1,1,1,1")):
                self.assertEqual(run(**args), ["a", "c"])
            self.assertEqual(run(text=" "), ["a", "b", "c"])
            self.assertEqual(run(text="green circle" * 4000), ["a", "b", "c"])
            self.assertEqual(run(), ["a", "d", "c"])
        with self.assertRaises(ValueError):
            run()

    def test_slot_replacement_stays_inside_selected_route(self):
        self._check_slot_route("_SLOT_SHA256")

    def test_protected_slot_replacement_and_fallback(self):
        self.assertNotEqual(route._SLOT_SHA256, route._PROTECTED_SLOT_SHA256)
        self._check_slot_route("_PROTECTED_SLOT_SHA256")

    def test_extended_slot_plan_and_fallback(self):
        self.assertNotIn(route._FALLBACK_SLOT_SHA256, (route._SLOT_SHA256, route._PROTECTED_SLOT_SHA256))
        self._check_slot_route("_FALLBACK_SLOT_SHA256")

    def test_text_slot_plan_and_fallback(self):
        self.assertNotIn(route._TEXT_SLOT_SHA256, (route._SLOT_SHA256, route._PROTECTED_SLOT_SHA256, route._FALLBACK_SLOT_SHA256))
        self._check_slot_route("_TEXT_SLOT_SHA256")

    def test_continuous_dialogue_strict_false_only(self):
        self.assertEqual(self.obj.INPUT_TYPES()["optional"]["continuous_dialogue"][0], "BOOLEAN")
        self._check_slot_route("_ORDINARY_SHA256")

    def test_fixed_sequence_route_with_dialogue_fallback(self):
        self.assertNotEqual(route._SEQUENCE_SHA256, route._ORDINARY_SHA256)
        self._check_slot_route("_SEQUENCE_SHA256")

    def test_prepared_with_dialogue_fallback(self):
        self.assertNotEqual(route._PREPARED_SHA256, route._AUDIO_SCOPE_SHA256)
        self._check_slot_route("_PREPARED_SHA256")

    def test_audio_scope_with_dialogue_fallback(self):
        self.assertNotEqual(route._AUDIO_SCOPE_SHA256, route._SEQUENCE_SHA256)
        self._check_slot_route("_AUDIO_SCOPE_SHA256")

    def _check_slot_route(self, key):
        spec = json.loads(self.plan)
        spec["fields"] = {"t": "value"}
        exterior = {
            "x": ["Fixture", {"plan": ""}],
            "t": ["PrimitiveStringMultiline", {"value": None}],
        }
        spec["outer"] = digest(json.dumps(exterior, sort_keys=True, separators=(",", ":")))
        spec["routes"]["000001"]["extra"] = {"a": ["Slot", {"position": 2}]}
        if key in ("_ORDINARY_SHA256", "_SEQUENCE_SHA256", "_AUDIO_SCOPE_SHA256", "_PREPARED_SHA256"):
            spec["ordinary"] = json.loads(json.dumps(spec["routes"]))
            spec["ordinary"]["000001"]["extra"]["a"][1]["position"] = 3
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        self.outer["t"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "test"}}

        def run():
            return self.obj.assemble(plan, self.outer, "x", **self.flags)["expand"]

        with patch.object(route, key, digest(plan)):
            if key in ("_ORDINARY_SHA256", "_SEQUENCE_SHA256", "_AUDIO_SCOPE_SHA256", "_PREPARED_SHA256"):
                for flag in (True, None, 0, "false", False):
                    self.flags["continuous_dialogue"] = flag
                    self.assertEqual(run()["a"].inputs["position"], 3 if flag is False else 2)
                del self.flags["continuous_dialogue"]
            selected = run()
            self.assertEqual(selected["a"].kind, "Slot")
            self.assertEqual(selected["a"].inputs, {"position": 2})
            self.assertEqual(selected["c"].inputs["image"], ["local.a", 1])
            self.flags["flag0"] = True
            self.assertEqual(run()["a"].kind, "Input")
            self.flags["flag0"] = False
            self.assertEqual(run()["a"].kind, "Slot")
        with patch.object(route, "_FORMAL18_TEST_SHA256", digest(plan)):
            self.assertEqual(run()["a"].kind, "Input")
        with self.assertRaises(ValueError):
            run()

    def partition_fixture(self):
        fields = {"t": "value"}
        spec = {
            "fields": fields,
            "base": {
                "a": ["A", {"x": ["t", 0]}],
                "b": ["B", {"x": ["a", 0]}],
                "c": ["C", {"x": ["a", 0], "y": ["b", 0], "z": ["t", 0]}],
            },
            "routes": {"000001": {"order": ["a", "b", "c"], "links": {}, "end": ["c", 0]}},
            "default": ["c", 0],
            "partition": {"timing": "a", "context": "b", "child": "next", "selectors": ["000001"]},
        }
        spec["ordinary"] = json.loads(json.dumps(spec["routes"]))
        spec["ordinary"]["000001"]["links"]["c"] = {"fourth": ["xtra", 0]}
        spec["ordinary"]["000001"]["extra"] = {"xtra": ["Extra", {"text": ["b", 0]}]}
        spec["ordinary"]["000001"]["order"].append("xtra")
        prompt = {
            "x": {"class_type": "PPCFixedVideoRoute", "inputs": {"plan": ""}},
            "t": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": None}},
        }
        exterior = {k: [v["class_type"], v["inputs"]] for k, v in prompt.items()}
        spec["outer"] = digest(json.dumps(exterior, sort_keys=True, separators=(",", ":")))
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        prompt["t"]["inputs"]["value"] = "fixture"
        override = patch.object(route, "_PARTITION_SHA256", digest(plan))
        override.start()
        self.addCleanup(override.stop)
        return prompt, plan

    def stage(self, prompt, plan, voice):
        result = self.obj.assemble(plan, prompt, "x", continuous_dialogue=voice,
                                   **{"flag" + str(i): i == 5 for i in range(6)})
        self.assertEqual(result["result"], (["local.next", 0],))
        self.assertEqual(set(result["expand"]), {"a", "b", "next"})
        child = result["expand"]["next"].inputs
        dyn = SimpleNamespace(
            get_original_prompt=lambda: prompt,
            get_node=lambda key: {"inputs": child},
            get_parent_node_id=lambda key: "x",
        )
        return dict(section=child["section"], selector=child["selector"],
                    dynprompt=dyn, unique_id="local.next")


    def test_staged_route_uses_current_context_without_ordinary_override(self):
        prompt, old_plan = self.partition_fixture()
        spec = json.loads(old_plan)
        del spec["ordinary"]
        spec["routes"]["000001"]["extra"] = {"b": ["CurrentContext", {"timing": ["a", 0]}]}
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        self.assertRegex(route._STAGED_JOIN_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._STAGED_JOIN_SHA256, route._JOIN_TRIAL_SHA256)
        with self.assertRaises(ValueError):
            self.stage(prompt, plan, None)
        with patch.object(route, "_STAGED_JOIN_SHA256", digest(plan)):
            node = route.PPCFixedVideoContinuation()
            for flag in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, flag)
                self.assertEqual(args["section"], "routes")
                value = str(flag) + " local timing"
                result = node.resume(value, "current context", **args)
                self.assertEqual(result["expand"]["c"].inputs,
                                 {"x": value, "y": "current context", "z": ["t", 0]})
                with self.assertRaises(ValueError):
                    node.resume(value, "context", **dict(args, section="ordinary"))
            other = self.obj.assemble(plan, prompt, "x", **{f"flag{i}": False for i in range(6)})
            self.assertEqual(set(other["expand"]), {"a", "b", "c"})
            self.assertEqual(other["expand"]["b"].kind, "B")
            self.assertEqual(other["expand"]["c"].inputs["x"], ["local.a", 0])

    def test_staged_route_selected_anchor_is_task_local(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["partition"].update(timing="absent", selected_timing={"000001": "a"})
        del spec["ordinary"]
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_STAGED_JOIN_SHA256", digest(plan)):
            a = self.stage(prompt, plan, False)
            b = self.stage(json.loads(json.dumps(prompt)), plan, None)
            obj = route.PPCFixedVideoContinuation()
            for i, args in enumerate((b, a, b)):
                pair = (f"time-{i}", f"context-{i}")
                result = obj.resume(*pair, **args)
                self.assertEqual(result["expand"]["c"].inputs,
                                 {"x": pair[0], "y": pair[1], "z": ["t", 0]})
            a["dynprompt"].get_node("local.next")["inputs"]["context"] = ["local.a", 0]
            with self.assertRaises(ValueError):
                obj.resume("wrong", "context", **a)

    def test_interleaved_continuations(self):
        prompt, plan = self.partition_fixture()
        first = self.stage(prompt, plan, False)
        other = self.stage(json.loads(json.dumps(prompt)), plan, True)
        node = route.PPCFixedVideoContinuation()
        for params, value in ((other, "two"), (first, "one"), (other, "other")):
            result = node.resume(value, value + " context", **params)
            self.assertEqual(result["result"], (["local.c", 0],))
            items = result["expand"]
            self.assertEqual(items["c"].inputs["x"], value)
            self.assertEqual(items["c"].inputs["y"], value + " context")
            self.assertEqual(items["c"].inputs["z"], ["t", 0])
            self.assertEqual("xtra" in items, params is first)

    def test_continuation_requires_exact_false(self):
        prompt, plan = self.partition_fixture()
        for voice in (0, None, True, "false"):
            self.assertEqual(self.stage(prompt, plan, voice)["section"], "routes")

    def test_continuation_checks_origin_and_ports(self):
        prompt, plan = self.partition_fixture()
        args = self.stage(prompt, plan, False)
        node = route.PPCFixedVideoContinuation()
        for changes in ({"unique_id": "local.other"}, {"section": "routes"},
                        {"selector": "000000"}, {"timing": 1}):
            with self.assertRaises(ValueError):
                node.resume(**dict(dict(args, timing="a", context="b"), **changes))
        args["dynprompt"].get_node("local.next")["inputs"]["context"] = ["local.a", 0]
        with self.assertRaises(ValueError):
            node.resume("a", "b", **args)

    def test_continuation_rejects_wrong_parent_or_plan(self):
        prompt, plan = self.partition_fixture()
        args = self.stage(prompt, plan, True)
        node = route.PPCFixedVideoContinuation()
        prompt["x"]["inputs"]["plan"] += " "
        with self.assertRaises(ValueError):
            node.resume("a", "b", **args)
        args["dynprompt"].get_parent_node_id = lambda key: None
        with self.assertRaises(ValueError):
            node.resume("a", "b", **args)

    @staticmethod
    def timing_rows(n):
        return [dict(segment_index=i, shot=i, visual_only=False, source_blocks=[i]) for i in range(n)]

    def test_packed_requires_complete_timing(self):
        for obj in (None, 12, {}, {"count":12,"segments":[{}]*12},
                    {"schema":"rh-native-plan-v1","count":12,"segments":[{}]*11},
                    {"schema":"rh-native-plan-v1","count":12,"segments":[0]*12}):
            self.assertFalse(route._long_plan(json.dumps(obj)))
        rows = self.timing_rows(12)
        rows[1]["segment_index"] = 0
        self.assertFalse(route._long_plan(json.dumps(dict(schema="rh-native-plan-v1", count=12, segments=rows))))
        self.assertFalse(route._long_plan("malformed"))
        self.assertFalse(route._long_plan(1))
        for n in (1, 2, 11, 12, 49):
            plan = dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n))
            self.assertEqual(route._long_plan(json.dumps(plan)), n >= 12)

    def test_packed_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_PACKED_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (11, 12, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 12)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_original_continuation_still_uses_original_route(self):
        prompt, plan = self.partition_fixture()
        args = self.stage(prompt, plan, False)
        text = json.dumps(dict(schema="rh-native-plan-v1", count=49, segments=self.timing_rows(49)))
        result = route.PPCFixedVideoContinuation().resume(text, "context", **args)
        self.assertNotIn("packed", result["expand"]["c"].inputs)
        self.assertEqual(result["expand"]["c"].inputs["x"], text)

    def test_schedule_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_SCHEDULE_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 12)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_schedule_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_SCHEDULE_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_frame_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_FRAME_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 12)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_frame_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_FRAME_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_detached_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_DETACHED_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 12)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_detached_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_DETACHED_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_window_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_WINDOW_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 12)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_window_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_WINDOW_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_selection_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_SELECTION_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 12)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_selection_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_SELECTION_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_chain_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_CHAIN_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 12)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_chain_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_CHAIN_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_short_windows_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["short_windows"] = True
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_SHORT_WINDOWS_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 2)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_short_windows_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_SHORT_WINDOWS_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_short_windows_fallback(self):
        for n in range(2, 12):
            rows = self.timing_rows(n)
            obj = dict(schema="rh-native-plan-v1", count=n, segments=rows)
            dump = lambda: json.dumps(obj)
            self.assertTrue(route._long_plan(dump(), True))
            for flag in (False, None, 1, "true"):
                self.assertFalse(route._long_plan(dump(), flag))
            for field, bad in (("shot", 0), ("shot", True), ("segment_index", 0),
                               ("source_blocks", None), ("visual_only", 1)):
                saved = rows[1][field]
                rows[1][field] = bad
                self.assertFalse(route._long_plan(dump(), True))
                rows[1][field] = saved
            obj["count"] += 1
            self.assertFalse(route._long_plan(dump(), True))

    def test_guarded_loop_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["short_windows"] = True
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_GUARDED_LOOP_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 2)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_guarded_loop_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_GUARDED_LOOP_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_identity_loop_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["short_windows"] = True
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_IDENTITY_LOOP_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 2)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_identity_loop_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_IDENTITY_LOOP_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_summary_loop_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["short_windows"] = True
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_SUMMARY_LOOP_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 2)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_summary_loop_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_SUMMARY_LOOP_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_selected_timing_preserves_continuous_and_short_routes(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["short_windows"] = True
        spec["packed"] = json.loads(json.dumps(spec["ordinary"]))
        spec["packed"]["000001"]["links"]["c"]["packed"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_SELECTED_TIMING_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                for n in (1, 2, 11, 12, 13, 49):
                    text = json.dumps(dict(schema="rh-native-plan-v1", count=n, segments=self.timing_rows(n)))
                    items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                    self.assertEqual("packed" in items["c"].inputs, voice is False and n >= 2)
                    self.assertEqual(items["c"].inputs["x"], text)

    def test_selected_timing_refuses_changed_outer_or_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_SELECTED_TIMING_SHA256", digest(plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.stage(prompt, plan + " ", False)
            prompt["extra"] = {"class_type": "Dummy", "inputs": {}}
            with self.assertRaisesRegex(ValueError, "Unexpected exterior graph"):
                self.stage(prompt, plan, False)

    def test_selected_timing_routes_without_packed_template(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["packed"] = {}
        spec["partition"].update(timing="unused", selected_timing={"000001": "a"})
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_SELECTED_TIMING_SHA256", digest(plan)):
            for voice in (True, False, None, "false", 0):
                args = self.stage(prompt, plan, voice)
                text = json.dumps(dict(schema="rh-native-plan-v1", count=12, segments=self.timing_rows(12)))
                items = route.PPCFixedVideoContinuation().resume(text, "context", **args)["expand"]
                self.assertEqual(items["c"].inputs["x"], text)
                self.assertEqual(items["c"].inputs["y"], "context")
                self.assertEqual("fourth" in items["c"].inputs, voice is False)
                args["dynprompt"].get_node("local.next")["inputs"]["timing"] = ["local.unused", 0]
                with self.assertRaisesRegex(ValueError, "Unexpected continuation wiring"):
                    route.PPCFixedVideoContinuation().resume(text, "context", **args)

    def test_loop_flag_only_for_selected_route(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["base"]["c"][1]["block"] = ["a", 0]
        for section in ("ordinary", "routes"):
            spec[section]["000001"]["links"].setdefault("c", {})["block"] = False
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        flags = {"flag" + str(i): i == 5 for i in range(6)}
        with patch.object(route, "_LOOP_FLAG_SHA256", digest(plan)):
            for voice in (None, True, False):
                args = self.stage(prompt, plan, voice)
                result = route.PPCFixedVideoContinuation().resume("time", "context", **args)
                self.assertIs(result["expand"]["c"].inputs["block"], False)
            flags["flag0"] = True
            result = self.obj.assemble(plan, prompt, "x", **flags)
            self.assertEqual(result["expand"]["c"].inputs["block"], ["local.a", 0])
            for bad in (0, "false", None):
                flags["flag0"] = bad
                with self.assertRaisesRegex(ValueError, "Non-boolean"):
                    self.obj.assemble(plan, prompt, "x", **flags)

    def test_second_flash_preserved_in_full_and_partitioned_paths(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["base"]["c"][1]["repair_second_flash"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        flags = {"flag" + str(i): i == 5 for i in range(6)}
        with patch.object(route, "_PAIR_FLASH_SHA256", digest(plan)):
            for voice in (None, True, False):
                args = self.stage(prompt, plan, voice)
                result = route.PPCFixedVideoContinuation().resume("time", "context", **args)
                self.assertIs(result["expand"]["c"].inputs["repair_second_flash"], True)
            flags["flag0"] = True
            result = self.obj.assemble(plan, prompt, "x", **flags)
            self.assertIs(result["expand"]["c"].inputs["repair_second_flash"], True)
            with self.assertRaises(ValueError):
                self.obj.assemble(plan.replace("true", "false"), prompt, "x", **flags)

    def test_single_flash_preserved_in_full_and_partitioned_paths(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["base"]["c"][1]["repair_single_flash"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        flags = {"flag" + str(i): i == 5 for i in range(6)}
        with patch.object(route, "_SINGLE_FLASH_SHA256", digest(plan)):
            for voice in (None, True, False):
                args = self.stage(prompt, plan, voice)
                result = route.PPCFixedVideoContinuation().resume("time", "context", **args)
                self.assertIs(result["expand"]["c"].inputs["repair_single_flash"], True)
            flags["flag0"] = True
            result = self.obj.assemble(plan, prompt, "x", **flags)
            self.assertIs(result["expand"]["c"].inputs["repair_single_flash"], True)
            with self.assertRaises(ValueError):
                self.obj.assemble(plan.replace("true", "false"), prompt, "x", **flags)

    def test_guide_scope_shortcut_only_for_explicit_false(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["ordinary"]["000001"]["links"]["c"]["x"] = ["b", 0]
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_GUIDE_SCOPE_SHA256", digest(plan)):
            for voice in (True, False, None, 0, "false", False, True):
                params = self.stage(prompt, plan, voice)
                self.assertEqual(params["section"], "ordinary" if voice is False else "routes")
                result = route.PPCFixedVideoContinuation().resume("time", "context", **params)
                self.assertEqual(result["expand"]["c"].inputs["x"], "context" if voice is False else "time")
            with self.assertRaises(ValueError):
                self.stage(prompt, plan + " ", False)

    def test_segment_scope_preserves_other_inputs_and_fallback(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["ordinary"]["000001"]["links"]["c"]["y"] = ["a", 0]
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_SEGMENT_SCOPE_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                item = route.PPCFixedVideoContinuation().resume("segment", "full", **args)["expand"]["c"]
                self.assertEqual(item.inputs["x"], "segment")
                self.assertEqual(item.inputs["y"], "segment" if voice is False else "full")
            flags = {"flag" + str(i): i in (1, 5) for i in range(6)}
            result = self.obj.assemble(plan, prompt, "x", continuous_dialogue=False, **flags)
            self.assertIn("c", result["expand"])
            self.assertNotIn("next", result["expand"])
            with self.assertRaises(ValueError):
                self.stage(prompt, plan + " ", False)

    def test_sequence_scope_expands_only_for_ordinary_dialogue(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        ordinary = spec["ordinary"]["000001"]
        ordinary["links"] = {}
        ordinary["order"].remove("xtra")
        ordinary["extra"] = {"c": ["PPCFixedTextSequence", {
            "group": "799251", "input_text": ["a", 0], "input_json": ["b", 0]}]}
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_SEQUENCE_SCOPE_SHA256", digest(plan)):
            for voice in (False, True, None, 0, "false"):
                args = self.stage(prompt, plan, voice)
                item = route.PPCFixedVideoContinuation().resume("segment", "full", **args)["expand"]["c"]
                if voice is False:
                    self.assertEqual(item.inputs, dict(group="799251", input_text="segment", input_json="full"))
                else:
                    self.assertNotIn("group", item.inputs)
                    self.assertEqual(item.inputs["y"], "full")
            with self.assertRaises(ValueError):
                self.stage(prompt, plan + " ", False)

    def test_late_timing_keeps_both_plans_and_rejects_edits(self):
        for key in ("_FRAME_GUARD_SHA256", "_LATE_TIMING_SHA256", "_SCENE_TIMING_SHA256"):
            prompt, original = self.partition_fixture()
            spec = json.loads(original)
            spec["partition"]["reference_text"] = "t"
            spec["base"]["c"][1]["motion"] = True
            plan = json.dumps(spec)
            prompt["x"]["inputs"]["plan"] = plan
            with patch.object(route, key, digest(plan)):
                args = self.stage(prompt, plan, False)
                node = route.PPCFixedVideoContinuation()
                result = node.resume("time", "context", **args, reference_text="text")
                self.assertIs(result["expand"]["c"].inputs["motion"], True)
                prompt["x"]["inputs"]["plan"] = plan + " "
                with self.assertRaises(ValueError):
                    node.resume("time", "context", **args, reference_text="text")

    def test_direct_pair_retains_selected_dependencies(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        pair = {"order": ["a", "b"], "links": {}, "end": ["b", 0]}
        for section in ("routes", "ordinary"):
            spec[section]["100000"] = pair
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        flags = {"flag" + str(i): i == 0 for i in range(6)}
        with patch.object(route, "_DIRECT_PAIR_SHA256", digest(plan)):
            for mode in (None, False, True):
                result = self.obj.assemble(plan, prompt, "x", continuous_dialogue=mode, **flags)
                self.assertEqual(result["result"], (["local.b", 0],))
                self.assertEqual(set(result["expand"]), {"a", "b"})
                self.assertEqual(result["expand"]["b"].inputs["x"], ["local.a", 0])
            self.stage(prompt, plan, False)
            for text in ("", " ", "a" * 32001):
                prompt["t"]["inputs"]["value"] = text
                result = self.obj.assemble(plan, prompt, "x", **flags)
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertEqual(set(result["expand"]), {"a", "b", "c"})

    def test_lean_continuation_drops_only_inactive_branch(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["base"]["other"] = ["Extra", {"parent": ["t", 0]}]
        spec["base"]["c"][1]["optional"] = ["other", 0]
        spec["routes"]["000001"]["links"]["c"] = {"optional": ["t", 0]}
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        flags = {"flag" + str(i): i == 5 for i in range(6)}
        with patch.object(route, "_LEAN_CONTINUE_SHA256", digest(plan)):
            pending = self.stage(prompt, plan, True)
            result = route.PPCFixedVideoContinuation().resume("one", "two", **pending)
            self.assertNotIn("other", result["expand"])
            self.assertEqual(result["expand"]["c"].inputs["optional"], ["t", 0])
            flags["flag0"] = True
            full = self.obj.assemble(plan, prompt, "x", **flags)
            self.assertIn("other", full["expand"])
            self.assertEqual(full["expand"]["c"].inputs["optional"], ["local.other", 0])

    def test_dual_interior_option_is_scoped_to_pinned_plan(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["base"]["c"][1]["repair_both_interiors"] = True
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_BOTH_INTERIORS_SHA256", digest(plan)):
            for mode in (True, False, None):
                pending = self.stage(prompt, plan, mode)
                result = route.PPCFixedVideoContinuation().resume("one", "two", **pending)
                self.assertIs(result["expand"]["c"].inputs["repair_both_interiors"], True)
                self.assertEqual("xtra" in result["expand"], mode is False)
            prompt["x"]["inputs"]["plan"] = original
            previous = self.stage(prompt, original, False)
            kept = route.PPCFixedVideoContinuation().resume("one", "two", **previous)
            self.assertNotIn("repair_both_interiors", kept["expand"]["c"].inputs)
            spec["base"]["c"][1]["repair_both_interiors"] = False
            changed = json.dumps(spec)
            prompt["x"]["inputs"]["plan"] = changed
            with self.assertRaises(ValueError):
                self.stage(prompt, changed, False)

    def test_resolved_flags_keep_source_port_and_fallback(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["base"]["choice"] = ["Choice", {"selected": ["t", 2]}]
        spec["base"]["c"][1]["z"] = ["choice", 0]
        for section in ("ordinary", "routes"):
            spec[section]["000001"]["links"].setdefault("c", {})["z"] = ["t", 2]
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_RESOLVED_FLAGS_SHA256", digest(plan)):
            for mode in (None, False, True):
                pending = self.stage(prompt, plan, mode)
                result = route.PPCFixedVideoContinuation().resume("one", "two", **pending)
                self.assertEqual(result["expand"]["c"].inputs["z"], ["t", 2])
                self.assertNotIn("choice", result["expand"])
            flags = {"flag" + str(i): False for i in range(6)}
            result = self.obj.assemble(plan, prompt, "x", **flags)
            self.assertEqual(result["expand"]["c"].inputs["z"], ["local.choice", 0])
            self.assertEqual(result["expand"]["choice"].inputs["selected"], ["t", 2])
            changed = plan + " "
            prompt["x"]["inputs"]["plan"] = changed
            with self.assertRaises(ValueError):
                self.stage(prompt, changed, False)

    def test_detail_framing_is_partition_local(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        for section in ("routes", "ordinary"):
            branch = spec[section]["000001"]
            branch.setdefault("extra", {})["guard"] = ["Choice", {"text": ["b", 0]}]
            branch["order"].append("guard")
            branch["links"].setdefault("c", {})["z"] = ["guard", 0]
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_DETAIL_FRAMING_SHA256", digest(plan)):
            for mode in (None, True, False):
                pending = self.stage(prompt, plan, mode)
                result = route.PPCFixedVideoContinuation().resume("one", "two", **pending)
                self.assertEqual(result["expand"]["guard"].inputs["text"], "two")
                self.assertEqual(result["expand"]["c"].inputs["z"], ["local.guard", 0])
            flags = {"flag" + str(i): False for i in range(6)}
            default = self.obj.assemble(plan, prompt, "x", **flags)
            self.assertNotIn("guard", default["expand"])
            self.assertEqual(default["expand"]["c"].inputs["z"], ["t", 0])
            changed = plan + " "
            prompt["x"]["inputs"]["plan"] = changed
            with self.assertRaises(ValueError):
                self.stage(prompt, changed, False)

    def test_still_shot_is_partition_local(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        for section in ("routes", "ordinary"):
            branch = spec[section]["000001"]
            branch.setdefault("extra", {})["check"] = ["Match", {"value": ["b", 0]}]
            branch["extra"]["rewrite"] = ["Replace", {"value": ["b", 0]}]
            branch["extra"]["guard"] = ["Choice", {"text": ["b", 0], "flag": ["check", 0], "fallback": ["rewrite", 0]}]
            branch["order"].extend(["check", "rewrite"])
            branch["order"].append("guard")
            branch["links"].setdefault("c", {})["z"] = ["guard", 0]
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_STILL_SHOT_SHA256", digest(plan)):
            for mode in (None, True, False):
                pending = self.stage(prompt, plan, mode)
                result = route.PPCFixedVideoContinuation().resume("one", "two", **pending)
                self.assertEqual(result["expand"]["guard"].inputs["text"], "two")
                self.assertEqual(result["expand"]["guard"].inputs["flag"], ["local.check", 0])
                self.assertEqual(result["expand"]["guard"].inputs["fallback"], ["local.rewrite", 0])
                self.assertEqual(result["expand"]["rewrite"].inputs["value"], "two")
                self.assertEqual(result["expand"]["c"].inputs["z"], ["local.guard", 0])
            flags = {"flag" + str(i): False for i in range(6)}
            default = self.obj.assemble(plan, prompt, "x", **flags)
            self.assertNotIn("guard", default["expand"])
            self.assertEqual(default["expand"]["c"].inputs["z"], ["t", 0])
            changed = plan + " "
            prompt["x"]["inputs"]["plan"] = changed
            with self.assertRaises(ValueError):
                self.stage(prompt, changed, False)

    def test_guarded_reference_continuation_is_task_local(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["partition"]["reference_text"] = "t"
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, "_JOINT1981_SHA256", digest(plan)):
            runs = [self.stage(json.loads(json.dumps(prompt)), plan, False) for _ in range(2)]
            for index in (0, 1, 0):
                values = ["clock", "context", "validated-" + str(index)]
                result = op.resume(*values[:2], **runs[index], reference_text=values[2])
                inputs = result["expand"]["c"].inputs
                self.assertEqual([inputs[k] for k in "xyz"], values)
            runs[0]["dynprompt"].get_node("local.next")["inputs"]["reference_text"] = ["local.a", 0]
            with self.assertRaisesRegex(ValueError, "Unexpected continuation wiring"):
                op.resume("clock", "context", **runs[0], reference_text="validated")

    def test_scene_timing_context_fanout_stays_local(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        spec["partition"]["reference_text"] = "t"
        inputs = spec["base"]["c"][1]
        for i in range(72):
            inputs["copy_" + str(i)] = [["a", "b", "t"][i % 3], 0]
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, "_SCENE_TIMING_SHA256", digest(plan)):
            pending = [self.stage(json.loads(json.dumps(prompt)), plan, v)
                       for v in (True, False)]
            for index in (1, 0, 1):
                values = ["time", "context", "references " + str(index)]
                result = op.resume(*values[:2], **pending[index], reference_text=values[2])
                node = result["expand"]["c"].inputs
                self.assertEqual("fourth" in node, index == 1)
                for i in range(72):
                    self.assertEqual(node["copy_" + str(i)], values[i % 3])
            pending[0]["dynprompt"].get_node("local.next")["inputs"]["context"] = ["local.a", 0]
            with self.assertRaisesRegex(ValueError, "Unexpected continuation wiring"):
                op.resume("time", "context", **pending[0], reference_text="text")

    def test_reference_text_external_link_and_value(self):
        prompt, plan = self.partition_fixture()
        spec = json.loads(plan)
        spec["partition"]["reference_text"] = "t"
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        op = route.PPCFixedVideoContinuation()
        self.assertEqual(op.INPUT_TYPES()["optional"]["reference_text"][0], "STRING")
        with patch.object(route, "_REFERENCE_TEXT_SHA256", digest(plan)):
            for voice in (False, True, None, "false", 0):
                args = self.stage(prompt, plan, voice)
                edge = args["dynprompt"].get_node("local.next")["inputs"]
                self.assertEqual(edge["reference_text"], ["t", 0])
                for text in ("", "line 1\nline 2", '{"label":"slot 1"}'):
                    result = op.resume("time", "context", **args, reference_text=text)
                    self.assertEqual(result["expand"]["c"].inputs["z"], text)
                    self.assertEqual("fourth" in result["expand"]["c"].inputs, voice is False)
                for invalid in (None, False, 123, ["t", 0]):
                    with self.assertRaisesRegex(ValueError, "Invalid reference text"):
                        op.resume("time", "context", **args, reference_text=invalid)
                edge["reference_text"] = ["t", 1]
                with self.assertRaisesRegex(ValueError, "Unexpected continuation wiring"):
                    op.resume("time", "context", **args, reference_text="text")

    def test_reference_text_not_accepted_for_previous_plan(self):
        prompt, plan = self.partition_fixture()
        with patch.object(route, "_SELECTED_TIMING_SHA256", digest(plan)):
            args = self.stage(prompt, plan, False)
            with self.assertRaisesRegex(ValueError, "Unexpected reference text"):
                route.PPCFixedVideoContinuation().resume("time", "context", **args, reference_text="text")

    def test_bound_source_only_on_selected_branches(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        for selected in (True, False):
            spec["partition"]["selected_reference"] = {"000001" if selected else "000011": "t"}
            spec["partition"].update(timing="absent", selected_timing={"000001": "a"})
            plan = json.dumps(spec)
            prompt["x"]["inputs"]["plan"] = plan
            with patch.object(route, "_BOUND_SOURCE_SHA256", digest(plan)):
                args = self.stage(prompt, plan, False)
                op = route.PPCFixedVideoContinuation()
                edge = args["dynprompt"].get_node("local.next")["inputs"]
                self.assertEqual("reference_text" in edge, selected)
                for val in ("one", "two", "one"):
                    kwargs = dict(reference_text=val) if selected else {}
                    result = op.resume("time", "context", **args, **kwargs)
                    self.assertEqual(result["expand"]["c"].inputs, {
                        "x": "time", "y": "context", "z": val if selected else ["t", 0]})
                self.assertNotIn("reference_text", spec["partition"])
                with self.assertRaises(ValueError):
                    op.resume("time", "context", **args, reference_text=None if selected else "extra")
                if selected:
                    for invalid in (True, 0, ["t", 0]):
                        with self.assertRaises(ValueError):
                            op.resume("time", "context", **args, reference_text=invalid)
                    for bad in (["a", 0], ["t", 1]):
                        edge["reference_text"] = bad
                        with self.assertRaises(ValueError):
                            op.resume("time", "context", **args, reference_text="one")

    def test_pruned_route_preserves_condition_and_live_edge(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        spec["partition"]["selected_reference"] = {"000001": "t"}
        spec["routes"]["000001"]["extra"] = {
            "c": ["Switch", {"flag": ["b", 0], "yes": ["unused", 0], "no": ["t", 0]}]
        }
        spec["routes"]["000001"]["links"]["c"] = {"yes": ["t", 0]}
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        self.assertRegex(route._ROUTE_PRUNED_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._ROUTE_PRUNED_SHA256, route._BOUND_SOURCE_SHA256)
        with self.assertRaises(ValueError):
            self.stage(prompt, plan, False)
        with patch.object(route, "_ROUTE_PRUNED_SHA256", digest(plan)):
            for mode in (True, False, None):
                args = self.stage(prompt, plan, mode)
                op = route.PPCFixedVideoContinuation()
                self.assertEqual(args["section"], "routes")
                for timing, current in (("one", "first"), ("two", "next"), ("one", "first")):
                    out = op.resume(timing, current, **args, reference_text=timing)
                    self.assertEqual(set(out["expand"]), {"c"})
                    self.assertEqual(out["expand"]["c"].inputs, {
                        "flag": current, "yes": timing, "no": timing})
                with self.assertRaises(ValueError):
                    op.resume("time", "context", **args, reference_text=None)
                args["dynprompt"].get_node("local.next")["inputs"]["reference_text"] = ["b", 0]
                with self.assertRaises(ValueError):
                    op.resume("time", "context", **args, reference_text="one")

    def test_reentry_plan_is_scoped_to_matching_digest_and_preserves_both_flags(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        spec["partition"]["selected_reference"] = {"000001": "t"}
        spec["base"]["c"][1].update(verify_vocal_reentry=True, verify_local_picture_slots=True)
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        self.assertRegex(route._VOICE_REENTRY_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._VOICE_REENTRY_SHA256, route._ROUTE_PRUNED_SHA256)
        with self.assertRaises(ValueError):
            self.stage(prompt, plan, False)
        with patch.object(route, "_VOICE_REENTRY_SHA256", digest(plan)):
            for mode in (True, False, None):
                args = self.stage(prompt, plan, mode)
                self.assertEqual(args["section"], "routes")
                op = route.PPCFixedVideoContinuation()
                for text, current in (("one", "local"), ("two", "next"), ("one", "local")):
                    out = op.resume("clock", current, **args, reference_text=text)
                    self.assertEqual(out["expand"]["c"].inputs, {
                        "x": "clock", "y": current, "z": text,
                        "verify_vocal_reentry": True, "verify_local_picture_slots": True})
                with self.assertRaises(ValueError):
                    op.resume("clock", "context", **args, reference_text=None)
            spec["base"]["c"][1]["verify_vocal_reentry"] = False
            prompt["x"]["inputs"]["plan"] = edited = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.stage(prompt, edited, False)

    def test_all_spoken_clock_declines_uncertain_or_visual_entries(self):
        check = route._all_spoken_segments
        part = {"text": "hello", "visual_only": False, "native_audio": True, "source_blocks": [0],
                "speaker_units": [{"voice": 1, "subject": "1", "source_block": 0}]}
        def clock(*parts):
            return json.dumps({"schema": "rh-native-plan-v1", "mode": "with_voice", "count": len(parts), "segments": list(parts)})

        self.assertTrue(check(clock(part, part)))
        self.assertTrue(check(clock(*([part] * 120))))
        for item in (None, False, "bad", "[]", "{}", clock(part), clock(*([part] * 121)),
                     clock(part, part).replace('"count": 2', '"count": true'),
                     clock(part, part).replace('"count": 2', '"count": 3'),
                     clock(part, part).replace('"count": 2', '"count": 2, "count": 2'),
                     clock(part, part).replace('"count": 2', '"x": NaN, "count": 2'),
                     clock(part, part).replace('"visual_only": false', '"visual_only": true, "visual_only": false')):
            self.assertFalse(check(item))
        for change in ({"visual_only": True}, {"visual_only": 0}, {"visual_only": "false"},
                       {"Visual_Only": False}, {"nested": [{"visual_only": True}]},
                       {"text": ""}, {"text": " "}, {"text": None}, {"speaker_units": []},
                       {"speaker_units": ["bad"]}, {"speaker_units": [{}]}, {"raw_passthrough": True}):
            for idx in range(3):
                parts = [part] * 3
                parts[idx] = dict(part, **change)
                self.assertFalse(check(clock(*parts)))
        unit = part["speaker_units"][0]
        for item in (None, False, True, -1, 0, 3, 1.0, [], {}, "1"):
            self.assertFalse(check(clock(part, dict(part, speaker_units=[dict(unit, voice=item)]))))
        for item in ({"x": 1}, dict(unit, source_block=2), dict(unit, subject=""),
                     dict(unit, source_block=False), dict(unit, extra=1)):
            self.assertFalse(check(clock(part, dict(part, speaker_units=[item]))))
        for text in ("...", "\u200b", "\ufeff", "  !  ", "\u2014", "\u2026"):
            self.assertFalse(check(clock(part, dict(part, text=text))))
        self.assertTrue(check(clock(part, dict(part, text="\u4f60", speaker_units=[dict(unit, voice=2)]))))
        for name in ("with_voice", "rh-native-plan-v1"):
            self.assertFalse(check(clock(part, part).replace(name, "unknown")))
        other = dict(part, source_blocks=[1], speaker_units=[dict(unit, source_block=1)])
        self.assertTrue(check(clock(other, part)))
        for blocks in (None, [], [False], [1.0], [0, 1], [0], "1", [True]):
            self.assertFalse(check(clock(part, dict(other, source_blocks=blocks))))
        self.assertFalse(check(clock(part, dict(part, source_blocks=[1]))))
        for value in (None, False, 1.0, 0):
            self.assertFalse(check(clock(part, dict(other, action_provenance=[{"source_block": value}]))))
        self.assertTrue(check(clock(part, dict(other, action_provenance=[{"source_block": 1}]))))
        for field in part:
            self.assertFalse(check(clock(part, {k: v for k, v in part.items() if k != field})))

    def test_spoken_path_binds_to_current_clock_only(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        spec["partition"]["selected_reference"] = {"000001": "t"}
        spec["spoken"] = json.loads(json.dumps(spec["routes"]))
        spec["spoken"]["000001"]["links"]["c"] = {"flag": True}
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        self.assertRegex(route._SPOKEN_CLOCK_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._SPOKEN_CLOCK_SHA256, route._VOICE_REENTRY_SHA256)
        with self.assertRaises(ValueError):
            self.stage(prompt, plan, False)
        part = {"text": "hello", "visual_only": False, "native_audio": True, "source_blocks": [0],
                "speaker_units": [{"voice": 1, "subject": "1", "source_block": 0}]}
        valid = json.dumps({"schema": "rh-native-plan-v1", "mode": "with_voice", "count": 2, "segments": [part, part]})
        mixed = json.dumps({"schema": "rh-native-plan-v1", "mode": "with_voice", "count": 2, "segments": [part, dict(part, visual_only=True)]})
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, "_SPOKEN_CLOCK_SHA256", digest(plan)):
            for mode in (False, True, None):
                args = self.stage(prompt, plan, mode)
                for clock in (valid, mixed, "", valid):
                    out = op.resume(clock, "now", **args, reference_text="ref")
                    expected = {"x": clock, "y": "now", "z": "ref"}
                    if clock == valid:
                        expected["flag"] = True
                    self.assertEqual(out["expand"]["c"].inputs, expected)
                with self.assertRaises(ValueError):
                    op.resume(valid, "now", **dict(args, section="spoken"), reference_text="ref")
                with self.assertRaises(ValueError):
                    op.resume(valid, "now", **args, reference_text=None)
            spec["spoken"]["000001"]["links"]["c"]["flag"] = False
            prompt["x"]["inputs"]["plan"] = edited = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.stage(prompt, edited, False)

    def test_multi_sequence_checks_real_shots_and_contiguous_frame_ranges(self):
        check = route._multiple_shots
        a = dict(shot=0, segment_index=0, output_start=0, keep_count=3, model_frames=4)
        b = dict(shot=1, segment_index=1, output_start=3, keep_count=4, model_frames=4)
        def plan(first=a, last=b, **kw):
            data = dict(schema="rh-native-plan-v1", mode="with_voice", count=2,
                        output_frames=7, segments=[first, last])
            return json.dumps(dict(data, **kw))

        self.assertTrue(check(plan()))
        self.assertTrue(check(plan(mode="without_voice")))
        self.assertFalse(check(plan(count=1, segments=[a], output_frames=3)))
        for change in ({"shot": 0}, {"shot": 2}, {"shot": True}, {"output_start": 4},
                       {"output_start": 2}, {"keep_count": 0}, {"segment_index": True},
                       {"segment_index": 0}, {"model_frames": 3}):
            self.assertFalse(check(plan(last=dict(b, **change))))
        for bad in (None, "", "[]", plan(count=True), plan(output_frames=7.0),
                    plan(count=3), plan(output_frames=8), plan(mode="other"), plan(schema=None),
                    plan().replace('"count": 2', '"count": 1, "count": 2')):
            self.assertFalse(check(bad))
        self.assertTrue(check(plan(last=dict(b, keep_count=2877, model_frames=2877), output_frames=2880)))
        self.assertFalse(check(plan(last=dict(b, keep_count=2878, model_frames=2878), output_frames=2881)))

    def test_multi_sequence_routes_only_after_reading_the_current_schedule(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        key = "000001"
        spec["partition"]["selected_reference"] = {key: "t"}
        for table in ("spoken", "multiple", "spoken_multiple"):
            spec[table] = json.loads(json.dumps(spec["routes"]))
            spec[table][key]["links"]["c"] = {"tag": table}
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        self.assertRegex(route._MULTI_SEQUENCE_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._MULTI_SEQUENCE_SHA256, route._SPOKEN_CLOCK_SHA256)
        with self.assertRaises(ValueError):
            self.stage(prompt, plan, False)
        part = dict(shot=0, segment_index=0, output_start=0, keep_count=3, model_frames=4,
                    text="hello", visual_only=False, native_audio=True, source_blocks=[0],
                    speaker_units=[dict(voice=1, subject="1", source_block=0)])
        last = dict(part, shot=1, segment_index=1, output_start=3)
        def clock(*parts):
            return json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice",
                                   count=len(parts), output_frames=len(parts)*3, segments=parts))

        cases = [(clock(part, last), "spoken_multiple"), (clock(part), None),
                 (clock(part, dict(last, shot=0)), "spoken"), ("bad", None),
                 (clock(part, dict(last, visual_only=True)), "multiple")]
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, "_MULTI_SEQUENCE_SHA256", digest(plan)):
            for mode in (False, True, None):
                args = self.stage(prompt, plan, mode)
                for i, (timing, tag) in enumerate(cases):
                    result = op.resume(timing, "context", **args, reference_text=str(i))
                    values = result["expand"]["c"].inputs
                    self.assertEqual(values.get("tag"), tag)
                    self.assertEqual(values["z"], str(i))
                for name in ("multiple", "spoken_multiple", "spoken", "ordinary"):
                    with self.assertRaises(ValueError):
                        op.resume(timing, "context", **dict(args, section=name), reference_text="ref")
            spec["multiple"][key]["links"]["c"]["tag"] = "edited"
            prompt["x"]["inputs"]["plan"] = edited = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.stage(prompt, edited, False)

    def test_bound_motion_reuses_current_input_only_on_selected_paths(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        spec["fields"]["menu"] = "index"
        prompt["t"]["inputs"]["value"] = None
        prompt["x"]["inputs"]["plan"] = ""
        prompt["menu"] = dict(class_type="Switch", inputs=dict(index=None, value0=0, value1=1))
        exterior = {k: [v["class_type"], v["inputs"]] for k, v in prompt.items()}
        spec["outer"] = digest(json.dumps(exterior, sort_keys=True, separators=(",", ":")))
        spec["partition"]["selected_motion"] = {"000001": "menu"}
        spec["partition"]["selected_reference"] = {"000001": "t"}
        spec["base"]["c"][1]["switch"] = ["menu", 0]
        spec["multiple"] = json.loads(json.dumps(spec["routes"]))
        spec["multiple"]["000001"]["links"]["c"] = {"tag": "fold"}
        plan = json.dumps(spec)
        prompt["x"]["inputs"]["plan"] = plan
        prompt["t"]["inputs"]["value"] = "fixture"
        op = route.PPCFixedVideoContinuation()
        part = dict(shot=0, segment_index=0, output_start=0, keep_count=3, model_frames=4)
        last = dict(part, shot=1, segment_index=1, output_start=3)
        clock = json.dumps(dict(schema="rh-native-plan-v1", mode="without_voice", count=2,
                                output_frames=6, segments=[part, last]))
        self.assertRegex(route._BOUND_MOTION_SHA256, r"^[0-9a-f]{64}$")
        with patch.object(route, "_BOUND_MOTION_SHA256", digest(plan)):
            for idx in (0, 1, 1, 0):
                prompt["menu"]["inputs"]["index"] = idx
                args = self.stage(prompt, plan, None)
                for timing in ("plain", clock):
                    text = "current" + str(idx)
                    values = op.resume(timing, "ctx", **args, reference_text=text,
                                       motion_index=idx)["expand"]["c"].inputs
                    self.assertEqual(values["switch"], idx)
                    self.assertEqual(values["z"], text)
                    self.assertEqual(values.get("tag"), "fold" if timing == clock else None)
                for bad in (None, 1-idx, True, False, float(idx), str(idx), -1):
                    with self.assertRaises(ValueError):
                        op.resume(clock, "ctx", **args, reference_text="ref", motion_index=bad)
                child = args["dynprompt"].get_node("local.next")["inputs"]
                self.assertEqual(child["motion_index"], ["menu", 0])
                child["motion_index"] = ["menu", 1]
                with self.assertRaises(ValueError):
                    op.resume(clock, "ctx", **args, reference_text="ref", motion_index=idx)
            prompt["menu"]["inputs"]["index"] = 2
            with self.assertRaises(ValueError):
                self.stage(prompt, plan, None)

    def test_earlier_continuation_rejects_unrequested_motion(self):
        prompt, plan = self.partition_fixture()
        args = self.stage(prompt, plan, None)
        op = route.PPCFixedVideoContinuation()
        self.assertNotIn("motion_index", args["dynprompt"].get_node("local.next")["inputs"])
        self.assertIn("expand", op.resume("clock", "ctx", **args))
        with self.assertRaises(ValueError):
            op.resume("clock", "ctx", **args, motion_index=0)

    def test_framing_plan_keeps_text_motion_and_current_speech_selection(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        spec["fields"]["menu"] = "index"
        prompt["t"]["inputs"]["value"] = None
        prompt["x"]["inputs"]["plan"] = ""
        prompt["menu"] = dict(class_type="Switch", inputs=dict(index=None, value0=0, value1=1))
        exterior = {k: [v["class_type"], v["inputs"]] for k, v in prompt.items()}
        spec["outer"] = digest(json.dumps(exterior, sort_keys=True, separators=(",", ":")))
        spec["partition"]["selected_motion"] = {"000001": "menu"}
        spec["partition"]["selected_reference"] = {"000001": "t"}
        spec["base"]["c"][1]["switch"] = ["menu", 0]
        for branch in ("multiple", "spoken", "spoken_multiple"):
            spec[branch] = json.loads(json.dumps(spec["routes"]))
            spec[branch]["000001"]["links"]["c"] = {"tag": branch}
        prompt["x"]["inputs"]["plan"] = plan = json.dumps(spec)
        prompt["t"]["inputs"]["value"] = "current"
        self.assertRegex(route._FRAMING_PLAN_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._FRAMING_PLAN_SHA256, route._BOUND_MOTION_SHA256)
        op = route.PPCFixedVideoContinuation()
        a = dict(shot=0, segment_index=0, output_start=0, keep_count=3, model_frames=4,
                 text="hello", visual_only=False, native_audio=True, source_blocks=[0],
                 speaker_units=[dict(voice=1, subject="1", source_block=0)])
        b = dict(a, shot=1, segment_index=1, output_start=3)
        def timed(last):
            return json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice",
                                   count=2, output_frames=6, segments=[a, last]))
        with patch.object(route, "_FRAMING_PLAN_SHA256", digest(plan)):
            for menu in (0, 1, 0):
                prompt["menu"]["inputs"]["index"] = menu
                args = self.stage(prompt, plan, False)
                for clock, kind in ((timed(b), "spoken_multiple"), (timed(dict(b, visual_only=True)), "multiple"),
                                    (timed(dict(b, shot=0)), "spoken"), ("", None)):
                    inputs = op.resume(clock, "now", **args, reference_text="current",
                                       motion_index=menu)["expand"]["c"].inputs
                    self.assertEqual(inputs.get("tag"), kind)
                    self.assertEqual((inputs["switch"], inputs["z"]), (menu, "current"))
                with self.assertRaises(ValueError):
                    op.resume("", "now", **args, reference_text="current", motion_index=1-menu)
            spec["base"]["c"][1]["note"] = "changed"
            prompt["x"]["inputs"]["plan"] = edited = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.stage(prompt, edited, False)

    def test_mix_scope_rejoins_only_on_valid_multi_shot_timing(self):
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        key = "000001"
        for name in ("spoken", "multiple", "spoken_multiple"):
            spec[name] = json.loads(json.dumps(spec["routes"]))
            row = spec[name][key]
            if name != "spoken":
                row["extra"] = {"mix": ["Choice", {"control": ["a", 0], "text": ["b", 0]}]}
                row["order"].insert(row["order"].index("c"), "mix")
                row["links"]["c"] = {"x": ["mix", 0], "tag": name}
        prompt["x"]["inputs"]["plan"] = plan = json.dumps(spec)
        self.assertRegex(route._MIX_SCOPE_PLAN_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._MIX_SCOPE_PLAN_SHA256, route._FRAMING_PLAN_SHA256)
        a = dict(shot=0, segment_index=0, output_start=0, keep_count=3, model_frames=6,
                 text="hello", visual_only=False, native_audio=True, source_blocks=[0],
                 speaker_units=[dict(voice=1, subject="1", source_block=0)])
        b = dict(a, shot=1, segment_index=1, output_start=3)
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, "_MIX_SCOPE_PLAN_SHA256", digest(plan)):
            args = self.stage(prompt, plan, False)
            for index, (last, expected) in enumerate((
                    (b, "spoken_multiple"), (dict(b, shot=0), None),
                    (dict(b, visual_only=True), "multiple"), (dict(b, output_start=1), None),
                    (b, "spoken_multiple"))):
                timing = json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice",
                                         count=2, output_frames=6, segments=[a, last]))
                context = str(index)
                graph = op.resume(timing, context, **args)["expand"]
                self.assertEqual(graph["c"].inputs.get("tag"), expected)
                if expected:
                    self.assertEqual(graph["c"].inputs["x"], ["local.mix", 0])
                    self.assertEqual(graph["mix"].inputs, dict(control=timing, text=context))
                else:
                    self.assertNotIn("mix", graph)
                    self.assertEqual(graph["c"].inputs["x"], timing)
            for name in ("spoken", "multiple", "spoken_multiple"):
                with self.assertRaises(ValueError):
                    op.resume(timing, "context", **dict(args, section=name))
            spec["multiple"][key]["extra"]["mix"][1]["text"] = ["a", 0]
            prompt["x"]["inputs"]["plan"] = changed = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.stage(prompt, changed, False)

    def test_mix_predicate_partition_uses_current_clock_and_preserves_fallback(self):
        self.assertRegex(route._MIX_PREDICATE_PLAN_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._MIX_PREDICATE_PLAN_SHA256, route._MIX_SCOPE_PLAN_SHA256)
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        for name in ("spoken", "multiple", "spoken_multiple"):
            spec[name] = json.loads(json.dumps(spec["routes"]))
            row = spec[name]["000001"]
            row["links"]["c"] = {"tag": name}
            if "multiple" in name:
                row["extra"] = {"gate": ["Gate", {"condition": ["a", 0], "context": ["b", 0]}]}
                row["order"].insert(2, "gate")
                row["links"]["c"].update(fold_constants=True, branch=["gate", 0])
        prompt["x"]["inputs"]["plan"] = plan = json.dumps(spec)
        first = dict(shot=0, segment_index=0, output_start=0, keep_count=4, model_frames=4,
                     text="Hello", visual_only=False, native_audio=True, source_blocks=[0],
                     speaker_units=[dict(voice=1, subject="1", source_block=0)])
        next_part = dict(first, shot=1, segment_index=1, output_start=4)
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, "_MIX_PREDICATE_PLAN_SHA256", digest(plan)):
            args = self.stage(prompt, plan, False)
            for j, (second, name) in enumerate((
                    (next_part, "spoken_multiple"), (dict(next_part, shot=0), "spoken"),
                    (dict(next_part, speaker_units=[]), "multiple"),
                    (dict(next_part, output_start=5), "spoken"), (next_part, "spoken_multiple"))):
                stamp = json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice", count=2,
                                        output_frames=8, segments=[first, second]))
                graph = op.resume(stamp, str(j), **args)["expand"]
                chosen = graph["c"].inputs
                self.assertEqual(chosen.get("tag"), name)
                if name in ("multiple", "spoken_multiple"):
                    self.assertIs(chosen["fold_constants"], True)
                    self.assertEqual(chosen["branch"], ["local.gate", 0])
                    self.assertEqual(graph["gate"].inputs, {"condition": stamp, "context": str(j)})
                else:
                    self.assertNotIn("gate", graph)
                    self.assertNotIn("fold_constants", chosen)
            for name in ("multiple", "spoken_multiple", "spoken", "ordinary"):
                with self.assertRaises(ValueError):
                    op.resume(stamp, "context", **dict(args, section=name))
            spec["multiple"]["000001"]["links"]["c"]["fold_constants"] = False
            prompt["x"]["inputs"]["plan"] = edited = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.stage(prompt, edited, False)

    def test_secondary_reference_batch_keeps_first_branch_and_slot_order(self):
        self.assertRegex(route._SECONDARY_REFERENCE_BATCH_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._SECONDARY_REFERENCE_BATCH_SHA256, route._MIX_PREDICATE_PLAN_SHA256)
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        for name in ("spoken", "multiple", "spoken_multiple"):
            spec[name] = json.loads(json.dumps(spec["routes"]))
            row = spec[name]["000001"]
            row["links"]["c"] = {"mode": name, "primary": ["b", 0]}
            if "multiple" in name:
                row["extra"] = {"bundle": ["Bundle", {"clock": ["a", 0], "scope": ["b", 0]}]}
                row["order"].insert(2, "bundle")
                for i in range(1, 9):
                    row["links"]["c"]["image" + str(i)] = ["bundle", i]
        prompt["x"]["inputs"]["plan"] = plan = json.dumps(spec)
        first = dict(shot=0, segment_index=0, output_start=0, keep_count=4, model_frames=4,
                     text="Hello", visual_only=False, native_audio=True, source_blocks=[0],
                     speaker_units=[dict(voice=1, subject="1", source_block=0)])
        following = dict(first, shot=1, segment_index=1, output_start=4)
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, "_SECONDARY_REFERENCE_BATCH_SHA256", digest(plan)):
            args = self.stage(prompt, plan, False)
            for context, second, mode in (
                    ("first", following, "spoken_multiple"), ("split", dict(following, shot=0), "spoken"),
                    ("silent", dict(following, speaker_units=[]), "multiple"),
                    ("overlap", dict(following, output_start=2), "spoken"),
                    ("again", following, "spoken_multiple")):
                stamp = json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice", count=2,
                                        output_frames=8, segments=[first, second]))
                graph = op.resume(stamp, context, **args)["expand"]
                chosen = graph["c"].inputs
                self.assertEqual(chosen["mode"], mode)
                self.assertEqual(chosen["primary"], context)
                if "multiple" in mode:
                    self.assertEqual(graph["bundle"].inputs, {"clock": stamp, "scope": context})
                    self.assertEqual([chosen["image" + str(i)] for i in range(1, 9)],
                                     [["local.bundle", i] for i in range(1, 9)])
                else:
                    self.assertNotIn("bundle", graph)
                    self.assertNotIn("image1", chosen)
            with self.assertRaises(ValueError):
                op.resume(stamp, "forced", **dict(args, section="multiple"))
            spec["multiple"]["000001"]["links"]["c"]["image8"][1] = 7
            prompt["x"]["inputs"]["plan"] = edited = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.stage(prompt, edited, False)

    def test_return_and_audio_guards_are_scoped_to_the_current_multi_shot_plan(self):
        self.assertRegex(route._SCOPED_RETURN_AUDIO_SHA256, r"^[0-9a-f]{64}$")
        self.assertNotEqual(route._SCOPED_RETURN_AUDIO_SHA256, route._SECONDARY_REFERENCE_BATCH_SHA256)
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        for name in ("spoken", "multiple", "spoken_multiple"):
            spec[name] = json.loads(json.dumps(spec["routes"]))
            row = spec[name]["000001"]
            row["links"]["c"] = {"tag": name}
            if "multiple" in name:
                row["extra"] = {"return": ["Return", {"clock": ["a", 0]}]}
                row["order"].insert(2, "return")
                row["links"]["c"]["guard6"] = ["return", 0]
            if name == "multiple":
                row["extra"]["bed"] = ["Audio", {"source": ["b", 0]}]
                row["order"].insert(3, "bed")
                row["links"]["c"]["guard7"] = ["bed", 0]
        prompt["x"]["inputs"]["plan"] = plan = json.dumps(spec)
        first = dict(shot=0, segment_index=0, output_start=0, keep_count=4, model_frames=4,
                     text="Hello", visual_only=False, native_audio=True, source_blocks=[0],
                     speaker_units=[dict(voice=1, subject="1", source_block=0)])
        second = dict(first, shot=1, segment_index=1, output_start=4)
        quiet = dict(second, speaker_units=[], visual_only=True)
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, "_SCOPED_RETURN_AUDIO_SHA256", digest(plan)):
            args = self.stage(prompt, plan, False)
            for i, (part, tag) in enumerate(((quiet, "multiple"), (second, "spoken_multiple"),
                                              (dict(second, shot=0), "spoken"), (quiet, "multiple"))):
                stamp = json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice", count=2,
                                        output_frames=8, segments=[first, part]))
                graph = op.resume(stamp, str(i), **args)["expand"]
                chosen = graph["c"].inputs
                self.assertEqual(chosen["tag"], tag)
                if "multiple" in tag:
                    self.assertEqual(chosen["guard6"], ["local.return", 0])
                    self.assertEqual(graph["return"].inputs["clock"], stamp)
                else:
                    self.assertNotIn("guard6", chosen)
                    self.assertNotIn("return", graph)
                if tag == "multiple":
                    self.assertEqual(chosen["guard7"], ["local.bed", 0])
                    self.assertEqual(graph["bed"].inputs["source"], str(i))
                else:
                    self.assertNotIn("guard7", chosen)
                    self.assertNotIn("bed", graph)
            with self.assertRaises(ValueError):
                op.resume(stamp, "context", **dict(args, section="multiple"))
            spec["multiple"]["000001"]["links"]["c"]["guard7"] = ["return", 0]
            prompt["x"]["inputs"]["plan"] = edited = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.stage(prompt, edited, False)

    def test_join_context_release_keeps_per_plan_switches_and_route_scope(self):
        key = "_JOIN_CONTEXT_RELEASE_SHA256"
        self.assertRegex(getattr(route, key), r"^[0-9a-f]{64}$")
        self.assertNotEqual(getattr(route, key), route._SCOPED_RETURN_AUDIO_SHA256)
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        options = {"verify_onset_context": True, "shape_join_release": True}
        spec["base"]["c"][1].update(options)
        for tag in ("spoken", "multiple", "spoken_multiple"):
            spec[tag] = json.loads(json.dumps(spec["routes"]))
            spec[tag]["000001"]["links"]["c"] = {"tag": tag}
        prompt["x"]["inputs"]["plan"] = plan = json.dumps(spec)
        first = dict(shot=0, segment_index=0, output_start=0, keep_count=4, model_frames=4,
                     text="Hello", visual_only=False, native_audio=True, source_blocks=[0],
                     speaker_units=[dict(voice=1, subject="1", source_block=0)])
        second = dict(first, shot=1, segment_index=1, output_start=4)
        quiet = dict(second, speaker_units=[], visual_only=True)
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, key, digest(plan)):
            args = self.stage(prompt, plan, False)
            for i, (part, tag) in enumerate(((quiet, "multiple"), (second, "spoken_multiple"),
                                              (dict(second, shot=0), "spoken"), (quiet, "multiple"))):
                clock = json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice", count=2,
                                        output_frames=8, segments=[first, part]))
                graph = op.resume(clock, str(i), **args)["expand"]
                chosen = graph["c"].inputs
                self.assertEqual(chosen["tag"], tag)
                for field in options:
                    self.assertIs(chosen[field], True)
                self.assertNotIn("prefer_cuda_review", chosen)
            for field in options:
                edited_spec = json.loads(plan)
                edited_spec["base"]["c"][1][field] = False
                prompt["x"]["inputs"]["plan"] = edited = json.dumps(edited_spec)
                with self.assertRaises(ValueError):
                    self.stage(prompt, edited, False)
        with self.assertRaises(ValueError):
            prompt["x"]["inputs"]["plan"] = plan
            self.stage(prompt, plan, False)

    def test_strict_join_device_needs_exact_plan_and_preserves_review_controls(self):
        key = "_STRICT_JOIN_DEVICE_SHA256"
        self.assertRegex(getattr(route, key), r"^[0-9a-f]{64}$")
        self.assertNotEqual(getattr(route, key), route._JOIN_CONTEXT_RELEASE_SHA256)
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        options = {"verify_onset_context": True, "shape_join_release": True, "prefer_cuda_review": True,
                   "local_text_review": True, "protect_long_onset": True}
        spec["base"]["c"][1].update(options)
        for tag in ("spoken", "multiple", "spoken_multiple"):
            spec[tag] = json.loads(json.dumps(spec["routes"]))
            spec[tag]["000001"]["links"]["c"] = {"tag": tag}
        prompt["x"]["inputs"]["plan"] = plan = json.dumps(spec)
        first = dict(shot=0, segment_index=0, output_start=0, keep_count=4, model_frames=4,
                     text="Hello", visual_only=False, native_audio=True, source_blocks=[0],
                     speaker_units=[dict(voice=1, subject="1", source_block=0)])
        second = dict(first, shot=1, segment_index=1, output_start=4)
        quiet = dict(second, speaker_units=[], visual_only=True)
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, key, digest(plan)):
            args = self.stage(prompt, plan, False)
            for i, (part, tag) in enumerate(((quiet, "multiple"), (second, "spoken_multiple"),
                                              (dict(second, shot=0), "spoken"), (quiet, "multiple"))):
                clock = json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice", count=2,
                                        output_frames=8, segments=[first, part]))
                graph = op.resume(clock, str(i), **args)["expand"]
                chosen = graph["c"].inputs
                self.assertEqual(chosen["tag"], tag)
                for field in options:
                    self.assertIs(chosen[field], True)
            missing = json.loads(plan)
            del missing["base"]["c"][1]["prefer_cuda_review"]
            prompt["x"]["inputs"]["plan"] = stripped = json.dumps(missing)
            with self.assertRaises(ValueError):
                self.stage(prompt, stripped, False)
            for field in options:
                edited_spec = json.loads(plan)
                edited_spec["base"]["c"][1][field] = False
                prompt["x"]["inputs"]["plan"] = edited = json.dumps(edited_spec)
                with self.assertRaises(ValueError):
                    self.stage(prompt, edited, False)
        with self.assertRaises(ValueError):
            prompt["x"]["inputs"]["plan"] = plan
            self.stage(prompt, plan, False)

    def test_checked_sequence_selection_requires_exact_plan(self):
        key = "_CHECKED_SEQUENCE_SHA256"
        self.assertRegex(getattr(route, key), r"^[0-9a-f]{64}$")
        self.assertNotEqual(getattr(route, key), route._STRICT_JOIN_DEVICE_SHA256)
        prompt, original = self.partition_fixture()
        spec = json.loads(original)
        del spec["ordinary"]
        options = {"group": "979003", "input_text": "text", "input_json": "env"}
        spec["base"]["c"] = ["PPCFixedTextSequence", dict(options)]
        for tag in ("spoken", "multiple", "spoken_multiple"):
            spec[tag] = json.loads(json.dumps(spec["routes"]))
            spec[tag]["000001"]["links"]["c"] = {"tag": tag}
        prompt["x"]["inputs"]["plan"] = plan = json.dumps(spec)
        first = dict(shot=0, segment_index=0, output_start=0, keep_count=4, model_frames=4,
                     text="Hello", visual_only=False, native_audio=True, source_blocks=[0],
                     speaker_units=[dict(voice=1, subject="1", source_block=0)])
        second = dict(first, shot=1, segment_index=1, output_start=4)
        quiet = dict(second, speaker_units=[], visual_only=True)
        op = route.PPCFixedVideoContinuation()
        with patch.object(route, key, digest(plan)):
            args = self.stage(prompt, plan, False)
            for i, (part, tag) in enumerate(((quiet, "multiple"), (second, "spoken_multiple"),
                                              (dict(second, shot=0), "spoken"), (quiet, "multiple"))):
                clock = json.dumps(dict(schema="rh-native-plan-v1", mode="with_voice", count=2,
                                        output_frames=8, segments=[first, part]))
                graph = op.resume(clock, str(i), **args)["expand"]
                chosen = graph["c"].inputs
                self.assertEqual(chosen["tag"], tag)
                for field in options:
                    self.assertEqual(chosen[field], options[field])
            missing = json.loads(plan)
            del missing["base"]["c"][1]["input_json"]
            prompt["x"]["inputs"]["plan"] = stripped = json.dumps(missing)
            with self.assertRaises(ValueError):
                self.stage(prompt, stripped, False)
            for field in options:
                edited_spec = json.loads(plan)
                edited_spec["base"]["c"][1][field] = "other"
                prompt["x"]["inputs"]["plan"] = edited = json.dumps(edited_spec)
                with self.assertRaises(ValueError):
                    self.stage(prompt, edited, False)
        with self.assertRaises(ValueError):
            prompt["x"]["inputs"]["plan"] = plan
            self.stage(prompt, plan, False)

    def test_invariant_branches_keep_full_plan_when_any_required_flag_changes(self):
        self.assertRegex(route._INVARIANT_BRANCH_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._INVARIANT_BRANCH_SHA256, route._CHECKED_SEQUENCE_SHA256)
        spec = json.loads(self.plan)
        spec["routes"]["000000"] = spec["routes"]["000001"]
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_INVARIANT_BRANCH_SHA256", digest(plan)):
            for mask in range(64):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                result = self.obj.assemble(plan, self.outer, "x", **flags)
                graph = result["expand"]
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertEqual(set(graph), {"a", "c"} if mask < 2 else {"a", "b", "c"})
                self.assertEqual(graph["c"].inputs["image"], ["local.a", 1] if mask < 2 else ["local.b", 0])
            for value in (None, 0, 1, "false", []):
                with self.assertRaises(ValueError):
                    self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag0=value))
            self.outer["x"]["inputs"]["unexpected"] = True
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **self.flags)

    def test_isolated_floor_preserves_donor_and_scope(self):
        self.assertRegex(route._ISOLATED_FLOOR_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._ISOLATED_FLOOR_SHA256, route._UNOCCUPIED_SCENE_SHA256)
        spec = json.loads(self.plan)
        spec["base"]["scope"] = ["PPCUnoccupiedScenePlan", {
            "plan": ["a", 0], "source": ["a", 1], "live": ["a", 2], "enabled": True}]
        spec["base"]["c"][1].update(plan=["scope", 0], isolated=["scope", 1])
        spec["base"]["bed"] = ["PPCMissingAmbienceBed", {
            "audio": ["a", 3], "context": ["a", 4], "source": ["a", 1],
            "segment": ["a", 2], "enabled": ["scope", 1], "isolated_floor_plan": ["a", 0]}]
        spec["base"]["c"][1].update(audio=["bed", 0])
        spec["routes"]["000001"]["order"][1:1] = ["scope", "bed"]
        spec["routes"]["000000"] = spec["routes"]["000001"]
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_ISOLATED_FLOOR_SHA256", digest(plan)):
            for mask in range(64):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                graph = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                self.assertEqual(set(graph), {"a", "c", "scope", "bed"} if mask < 2 else {"a", "b", "c", "scope", "bed"})
                self.assertEqual(graph["bed"].inputs["isolated_floor_plan"], ["local.a", 0])
                self.assertEqual(graph["bed"].inputs["context"], ["local.a", 4])
                self.assertEqual(graph["bed"].inputs["enabled"], ["local.scope", 1])
                self.assertEqual(graph["scope"].inputs["source"], ["local.a", 1])
                self.assertEqual(graph["scope"].inputs["live"], ["local.a", 2])
                self.assertIs(graph["scope"].inputs["enabled"], True)
                self.assertEqual(graph["c"].inputs["plan"], ["local.scope", 0])
                self.assertEqual(graph["c"].inputs["isolated"], ["local.scope", 1])
                self.assertEqual(graph["c"].inputs["image"], ["local.a", 1] if mask < 2 else ["local.b", 0])

    def test_unoccupied_scene_preserves_text_and_boolean_links(self):
        self.assertRegex(route._UNOCCUPIED_SCENE_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._UNOCCUPIED_SCENE_SHA256, route._AMBIENCE_BRANCH_SHA256)
        spec = json.loads(self.plan)
        spec["base"]["scope"] = ["PPCUnoccupiedScenePlan", {
            "plan": ["a", 0], "source": ["a", 1], "live": ["a", 2], "enabled": True}]
        spec["base"]["c"][1].update(plan=["scope", 0], isolated=["scope", 1])
        spec["routes"]["000001"]["order"].insert(1, "scope")
        spec["routes"]["000000"] = spec["routes"]["000001"]
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_UNOCCUPIED_SCENE_SHA256", digest(plan)):
            for mask in range(64):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                graph = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                self.assertEqual(set(graph), {"a", "c", "scope"} if mask < 2 else {"a", "b", "c", "scope"})
                self.assertEqual(graph["scope"].inputs["source"], ["local.a", 1])
                self.assertEqual(graph["scope"].inputs["live"], ["local.a", 2])
                self.assertIs(graph["scope"].inputs["enabled"], True)
                self.assertEqual(graph["c"].inputs["plan"], ["local.scope", 0])
                self.assertEqual(graph["c"].inputs["isolated"], ["local.scope", 1])
                self.assertEqual(graph["c"].inputs["image"], ["local.a", 1] if mask < 2 else ["local.b", 0])

    def test_ambience_branches_keep_context_and_mix_inputs_in_both_paths(self):
        self.assertRegex(route._AMBIENCE_BRANCH_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._AMBIENCE_BRANCH_SHA256, route._INVARIANT_BRANCH_SHA256)
        spec = json.loads(self.plan)
        spec["base"]["d"] = ["AudioBed", {"audio": ["a", 0], "context": ["a", 2], "enabled": True}]
        spec["base"]["c"][1]["audio"] = ["d", 0]
        spec["routes"]["000001"]["order"].insert(1, "d")
        spec["routes"]["000000"] = spec["routes"]["000001"]
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_AMBIENCE_BRANCH_SHA256", digest(plan)):
            for mask in range(64):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                result = self.obj.assemble(plan, self.outer, "x", **flags)
                graph = result["expand"]
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertEqual(set(graph), {"a", "c", "d"} if mask < 2 else {"a", "b", "c", "d"})
                self.assertEqual(graph["c"].inputs["image"], ["local.a", 1] if mask < 2 else ["local.b", 0])
                self.assertEqual(graph["c"].inputs["audio"], ["local.d", 0])
                self.assertEqual(graph["d"].inputs["audio"], ["local.a", 0])
                self.assertEqual(graph["d"].inputs["context"], ["local.a", 2])
                self.assertIs(graph["d"].inputs["enabled"], True)
            for value in (None, 1, 0, "true", []):
                with self.assertRaises(ValueError):
                    self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag0=value))
            for field, value in (("enabled", False), ("context", ["a", 1]), ("audio", ["c", 0])):
                wrong = json.loads(plan)
                wrong["base"]["d"][1][field] = value
                wire = self.outer["x"]["inputs"]["plan"] = json.dumps(wrong)
                with self.assertRaises(ValueError):
                    self.obj.assemble(wire, self.outer, "x", **self.flags)

    def test_early_pair_filter_only_projects_the_confirmed_negative_path(self):
        self.assertRegex(route._EARLY_PAIR_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._EARLY_PAIR_SHA256, route._AMBIENCE_BRANCH_SHA256)
        spec = json.loads(self.plan)
        spec["base"]["guard"] = ["Check", {"enabled": True}]
        spec["routes"]["000001"]["order"].insert(1, "guard")
        spec["routes"]["000000"] = {
            "order": ["a", "guard", "c"],
            "links": {"c": {"image": ["a", 0]}},
            "end": ["c", 0],
        }
        plan = json.dumps(spec)
        self.outer["x"]["inputs"]["plan"] = plan
        with patch.object(route, "_EARLY_PAIR_SHA256", digest(plan)):
            for mask in range(64):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                result = self.obj.assemble(plan, self.outer, "x", **flags)
                graph = result["expand"]
                self.assertEqual(result["result"], (["local.c", 0],))
                self.assertIs(graph["guard"].inputs["enabled"], True)
                self.assertEqual("b" in graph, mask > 1)
                expected = ["local.a", mask] if mask < 2 else ["local.b", 0]
                self.assertEqual(graph["c"].inputs["image"], expected)
            for invalid in (None, 0, 1, "false", [], {}):
                with self.assertRaises(ValueError):
                    self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag5=invalid))
            spec["base"]["guard"][1]["enabled"] = False
            changed = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaises(ValueError):
                self.obj.assemble(changed, self.outer, "x", **self.flags)

    def test_early_pair_summary_keeps_old_plans_and_rejects_rule_changes(self):
        self.assertRegex(route._EARLY_PAIR_SUMMARY_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._EARLY_PAIR_SUMMARY_SHA256, route._EARLY_PAIR_SHA256)
        spec = json.loads(self.plan)
        spec["base"]["a"][1]["rules"] = "static"
        spec["routes"]["000000"] = {
            "order": ["a", "c"],
            "links": {"c": {"image": ["a", 0]}},
            "end": ["c", 0],
        }
        plan = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaises(ValueError):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        for tag in ("_EARLY_PAIR_SHA256", "_EARLY_PAIR_SUMMARY_SHA256"):
            with self.subTest(tag=tag), patch.object(route, tag, digest(plan)):
                self.outer["x"]["inputs"]["plan"] = plan
                for mask in range(64):
                    flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                    result = self.obj.assemble(plan, self.outer, "x", **flags)
                    graph = result["expand"]
                    self.assertEqual(graph["a"].inputs["rules"], "static")
                    self.assertEqual("b" in graph, mask > 1)
                    expected = ["local.a", mask] if mask < 2 else ["local.b", 0]
                    self.assertEqual(graph["c"].inputs["image"], expected)
                    self.assertEqual(result["result"], (["local.c", 0],))
                modified = json.loads(plan)
                modified["base"]["a"][1]["rules"] = "unexpected"
                changed = self.outer["x"]["inputs"]["plan"] = json.dumps(modified)
                with self.assertRaises(ValueError):
                    self.obj.assemble(changed, self.outer, "x", **self.flags)

    def test_anchored_pair_keeps_parent_and_rejects_predicate_changes(self):
        self.assertRegex(route._EARLY_PAIR_ANCHORED_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._EARLY_PAIR_ANCHORED_SHA256, route._EARLY_PAIR_SUMMARY_SHA256)
        spec = json.loads(self.plan)
        spec["base"]["a"][1]["regex_pattern"] = "^x$"
        spec["routes"]["000000"] = {
            "order": ["a", "c"],
            "links": {"c": {"image": ["a", 0]}},
            "end": ["c", 0],
        }
        plan = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaises(ValueError):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        for tag in ("_EARLY_PAIR_SUMMARY_SHA256", "_EARLY_PAIR_ANCHORED_SHA256"):
            with self.subTest(tag=tag), patch.object(route, tag, digest(plan)):
                self.outer["x"]["inputs"]["plan"] = plan
                for mask in range(64):
                    flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                    result = self.obj.assemble(plan, self.outer, "x", **flags)
                    graph = result["expand"]
                    self.assertEqual(graph["a"].inputs["regex_pattern"], "^x$")
                    self.assertEqual("b" in graph, mask > 1)
                    expected = ["local.a", mask] if mask < 2 else ["local.b", 0]
                    self.assertEqual(graph["c"].inputs["image"], expected)
                    self.assertEqual(result["result"], (["local.c", 0],))
                modified = json.loads(plan)
                modified["base"]["a"][1]["regex_pattern"] = "unexpected"
                changed = self.outer["x"]["inputs"]["plan"] = json.dumps(modified)
                with self.assertRaises(ValueError):
                    self.obj.assemble(changed, self.outer, "x", **self.flags)

    def test_early_pair_with_isolated_floor(self):
        tag = "_ISOLATED_EARLY_PAIR_SHA256"
        self.assertRegex(getattr(route, tag), r"^[a-f0-9]{64}$")
        self.assertNotIn(getattr(route, tag), (route._EARLY_PAIR_ANCHORED_SHA256, route._ISOLATED_FLOOR_SHA256))
        spec = json.loads(self.plan)
        spec["base"]["bed"] = ["PPCMissingAmbienceBed", {
            "audio": ["a", 2], "context": ["a", 3], "source": ["a", 4], "segment": ["a", 5],
            "enabled": ["a", 6], "isolated_floor_plan": ["a", 7]}]
        spec["base"]["c"][1]["audio"] = ["bed", 0]
        spec["routes"]["000001"]["order"].insert(1, "bed")
        spec["routes"]["000000"] = {"order": ["a", "bed", "c"],
            "links": {"c": {"image": ["a", 0]}}, "end": ["c", 0]}
        plan = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with patch.object(route, tag, digest(plan)):
            for mask in range(64):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                graph = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                self.assertEqual("b" in graph, mask > 1)
                self.assertEqual(graph["bed"].inputs["isolated_floor_plan"], ["local.a", 7])
                self.assertEqual(graph["bed"].inputs["enabled"], ["local.a", 6])
                self.assertEqual(graph["c"].inputs["audio"], ["local.bed", 0])
                self.assertEqual(graph["c"].inputs["image"], ["local.a", mask] if mask < 2 else ["local.b", 0])
            for f in ("isolated_floor_plan", "enabled", "context"):
                modified = json.loads(plan)
                modified["base"]["bed"][1][f][1] = 0
                changed = self.outer["x"]["inputs"]["plan"] = json.dumps(modified)
                with self.assertRaises(ValueError):
                    self.obj.assemble(changed, self.outer, "x", **self.flags)

    def test_compact_window_pair(self):
        tag = "_COMPACT_WINDOW_PAIR_SHA256"
        self.assertRegex(getattr(route, tag), r"^[a-f0-9]{64}$")
        self.assertNotIn(getattr(route, tag), (route._EARLY_PAIR_ANCHORED_SHA256, route._ISOLATED_EARLY_PAIR_SHA256))
        spec = json.loads(self.plan)
        spec["base"]["window"] = ["WindowFields", {
            "clock": ["a", 2], "context": ["a", 3], "segment": ["a", 5]}]
        spec["base"]["c"][1]["duration"] = ["window", 0]
        spec["routes"]["000001"]["order"].insert(1, "window")
        spec["routes"]["000000"] = {"order": ["a", "window", "c"],
            "links": {"c": {"image": ["a", 0]}}, "end": ["c", 0]}
        plan = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaises(ValueError):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, tag, digest(plan)):
            for mask in range(64):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                graph = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                self.assertEqual("b" in graph, mask > 1)
                for key, slot in [("clock", 2), ("context", 3), ("segment", 5)]:
                    self.assertEqual(graph["window"].inputs[key], ["local.a", slot])
                self.assertEqual(graph["c"].inputs["duration"], ["local.window", 0])
                self.assertEqual(graph["c"].inputs["image"], ["local.a", mask] if mask < 2 else ["local.b", 0])
            for value in (0, 1, "false", None):
                with self.assertRaises(ValueError):
                    self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag5=value))
            for f in ("clock", "segment", "context"):
                modified = json.loads(plan)
                modified["base"]["window"][1][f][1] = 0
                changed = self.outer["x"]["inputs"]["plan"] = json.dumps(modified)
                with self.assertRaises(ValueError):
                    self.obj.assemble(changed, self.outer, "x", **self.flags)

    def test_recent_plan_ids_are_metadata_only(self):
        items = self.obj.DESCRIPTION.split("catalog only): ")[1].split()
        self.assertEqual(items, [route._EARLY_PAIR_ANCHORED_SHA256, route._ISOLATED_EARLY_PAIR_SHA256,
                                 route._COMPACT_WINDOW_PAIR_SHA256, route._SCOPED_FRAMING_PAIR_SHA256,
                                 route._CONTACT_FRAMING_PAIR_SHA256, route._COMPACT_SELECTION_PAIR_SHA256,
                                 route._DIRECT_SELECTION_PAIR_SHA256, route._LEAN_ORDINARY_PAIR_SHA256, route._OUTSIDE_TRIPLE_PAIR_SHA256, route._PRODUCT_SCOPE_PAIR_SHA256, route._QUIET_SCENE_PAIR_SHA256, route._CARRIED_SCENE_PAIR_SHA256])
        self.assertEqual(len(set(items)), 12)
        for value in items:
            self.assertRegex(value, r"^[0-9a-f]{64}$")
        with patch.object(route.PPCFixedVideoRoute, "DESCRIPTION", digest(self.plan)):
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(self.plan, self.outer, "x", **self.flags)

    def test_scoped_framing_pair(self):
        spec = json.loads(self.plan)
        key = "verify_scoped_framing"
        spec["base"]["join"] = ["Probe", {
            key: False, "current": ["a", 1], "delivered_text": ["a", 2]}]
        spec["base"]["c"][1]["audio"] = ["join", 0]
        spec["routes"]["000001"]["order"].insert(1, "join")
        spec["routes"]["000000"] = {"order": ["a", "join", "c"],
            "links": {"join": {key: True}, "c": {"image": ["a", 0]}}, "end": ["c", 0]}
        plan = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, "_SCOPED_FRAMING_PAIR_SHA256", digest(plan)):
            for mask in (*range(64), 0, 1, 63, 0):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                graph = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                self.assertIs(graph["join"].inputs[key], mask == 0)
                self.assertEqual(graph["join"].inputs["current"], ["local.a", 1])
                self.assertEqual(graph["join"].inputs["delivered_text"], ["local.a", 2])
                self.assertEqual(graph["c"].inputs["audio"], ["local.join", 0])
                self.assertEqual("b" in graph, mask > 1)
            for bad in (1, 0, "true", "false", None):
                with self.assertRaises(ValueError):
                    self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag0=bad))
            spec["base"]["join"][1][key] = True
            mutated = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(mutated, self.outer, "x", **self.flags)

    def test_contact_framing_changes_only_ordinary_rules(self):
        spec = json.loads(self.plan)
        spec["base"]["a"][1]["rules"] = "original"
        spec["routes"]["000000"] = {
            "order": ["a", "c"],
            "links": {"a": {"rules": "guarded"}, "c": {"image": ["a", 1]}},
            "end": ["c", 0],
        }
        plan = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, "_CONTACT_FRAMING_PAIR_SHA256", digest(plan)):
            for mask in (*range(64), 0, 1, 63, 0):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                graph = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                self.assertEqual(graph["a"].inputs["rules"], "guarded" if mask == 0 else "original")
                self.assertEqual("b" in graph, mask > 1)
                self.assertEqual(graph["c"].inputs["image"], ["local.b", 0] if mask > 1 else ["local.a", 1])
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag0=0))
            spec["routes"]["000001"]["links"]["a"] = {"rules": "guarded"}
            altered = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(altered, self.outer, "x", **self.flags)

    def test_compact_selection_preserves_full_for_other_combinations(self):
        spec = json.loads(self.plan)
        spec["base"]["a"][1]["selector"] = "original"
        spec["routes"]["000000"] = {
            "order": ["a", "c"],
            "links": {"a": {"selector": "simplified"}, "c": {"image": ["a", 1]}},
            "end": ["c", 0],
        }
        plan = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, "_COMPACT_SELECTION_PAIR_SHA256", digest(plan)):
            for mask in (*range(64), 0, 1, 63, 0):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                graph = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                self.assertEqual(graph["a"].inputs["selector"], "simplified" if mask == 0 else "original")
                self.assertEqual("b" in graph, mask > 1)
                self.assertEqual(graph["c"].inputs["image"], ["local.b", 0] if mask > 1 else ["local.a", 1])
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag0=0))
            spec["routes"]["000001"]["links"]["a"] = {"selector": "simplified"}
            altered = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(altered, self.outer, "x", **self.flags)

    def test_direct_selection_keeps_fallback_and_refuses_modified_switches(self):
        spec = json.loads(self.plan)
        spec["base"]["a"][1]["selector"] = "original"
        spec["routes"]["000000"] = {
            "order": ["a", "c"],
            "links": {"a": {"selector": "simplified"}, "c": {"image": ["a", 1]}},
            "end": ["c", 0],
        }
        plan = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(plan, self.outer, "x", **self.flags)
        with patch.object(route, "_DIRECT_SELECTION_PAIR_SHA256", digest(plan)):
            for mask in (*range(64), 0, 1, 63, 0):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                graph = self.obj.assemble(plan, self.outer, "x", **flags)["expand"]
                self.assertEqual(graph["a"].inputs["selector"], "simplified" if mask == 0 else "original")
                self.assertEqual("b" in graph, mask > 1)
                self.assertEqual(graph["c"].inputs["image"], ["local.b", 0] if mask > 1 else ["local.a", 1])
            with self.assertRaises(ValueError):
                self.obj.assemble(plan, self.outer, "x", **dict(self.flags, flag0=0))
            spec["routes"]["000001"]["links"]["a"] = {"selector": "simplified"}
            altered = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(altered, self.outer, "x", **self.flags)


    def test_lean_ordinary_omits_disconnected_readers_only_on_exact_plan(self):
        spec = json.loads(self.plan)
        spec["base"]["orphan"] = ["GetTextFromJson", {"json": ["a", 0], "key": "timeline"}]
        spec["routes"]["000001"]["order"].append("orphan")
        spec["routes"]["000000"] = {
            "order": ["a", "c"], "links": {"c": {"image": ["a", 1]}}, "end": ["c", 0],
        }
        wire = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(wire, self.outer, "x", **self.flags)
        with patch.object(route, "_LEAN_ORDINARY_PAIR_SHA256", digest(wire)):
            for mask in (*range(64), 63, 0, 1, 0):
                flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                result = self.obj.assemble(wire, self.outer, "x", **flags)
                graph = result["expand"]
                self.assertEqual("orphan" in graph, mask != 0)
                self.assertEqual("b" in graph, mask > 1)
                self.assertEqual(graph["c"].inputs["image"], ["local.b", 0] if mask > 1 else ["local.a", 1])
            for index in range(6):
                for invalid in (0, 1, None, "False"):
                    flags = {**self.flags, f"flag{index}": invalid}
                    with self.assertRaises(ValueError):
                        self.obj.assemble(wire, self.outer, "x", **flags)
            spec["routes"]["000001"]["order"].remove("orphan")
            changed = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(changed, self.outer, "x", **self.flags)


    def test_ordinary_outside_triple_keeps_other_routes_and_uncertain_text(self):
        spec = json.loads(self.plan)
        self.outer["232"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}}
        spec["fields"] = {"232": "value"}
        clean = {"x": ["Fixture", {"plan": ""}], "232": ["PrimitiveStringMultiline", {"value": None}]}
        spec["outer"] = digest(json.dumps(clean, sort_keys=True, separators=(",", ":")))
        spec["outside_triple"] = {"order": ["a","c"], "links":{"c":{"image":["a",0]}}, "end":["c",0]}
        wire = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(wire, self.outer, "x", **self.flags)
        with patch.object(route, "_OUTSIDE_TRIPLE_PAIR_SHA256", digest(wire)):
            for txt, eligible in [
                ("",False), ("  ",False), ("[Shot 1]",True), ("[Shot 3]",False),
                ("[ſhot 3]",False), ("[SHOT 3] [sHoT 4]",True), ("a"*160001,False),
            ]:
                self.outer["232"]["inputs"]["value"] = txt
                for mask in (*range(64),0,1,0):
                    flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                    nodes = self.obj.assemble(wire, self.outer, "x", **flags)["expand"]
                    port = ["local.a",1] if mask==1 else ["local.a",0] if mask==0 and eligible else ["local.b",0]
                    self.assertEqual(nodes["c"].inputs["image"], port)
                    self.assertEqual("b" in nodes, port[0]=="local.b")
            for v in [None, False, 1, ["other",0]]:
                self.outer["232"]["inputs"]["value"] = v
                with self.assertRaises(ValueError):
                    self.obj.assemble(wire, self.outer, "x", **self.flags)
            self.outer["232"]["inputs"]["value"] = "one shot"
            for j in range(6):
                for val in (None, 1, 0, "False"):
                    with self.assertRaises(ValueError):
                        self.obj.assemble(wire, self.outer, "x", **{**self.flags,f"flag{j}":val})
            spec["outside_triple"]["order"].append("b")
            changed = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(changed, self.outer, "x", **self.flags)

    def test_product_scope_pair_preserves_non_target_branches(self):
        spec = json.loads(self.plan)
        self.outer["232"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}}
        spec["fields"] = {"232": "value"}
        clean = {"x": ["Fixture", {"plan": ""}], "232": ["PrimitiveStringMultiline", {"value": None}]}
        spec["outer"] = digest(json.dumps(clean, sort_keys=True, separators=(",", ":")))
        spec["outside_triple"] = {"order": ["a","c"], "links":{"c":{"image":["a",0]}}, "end":["c",0]}
        wire = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(wire, self.outer, "x", **self.flags)
        with patch.object(route, "_PRODUCT_SCOPE_PAIR_SHA256", digest(wire)):
            for txt, eligible in [
                ("",False), ("  ",False), ("[Shot 1]",True), ("[Shot 3]",False),
                ("[ſhot 3]",False), ("[SHOT 3] [sHoT 4]",True), ("a"*160000,True), ("a"*160001,False), ("[Shot 3] [Shot 4]",True), ("[sHOT 3]",False),
            ]:
                self.outer["232"]["inputs"]["value"] = txt
                for mask in (*range(64),0,1,0):
                    flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                    nodes = self.obj.assemble(wire, self.outer, "x", **flags)["expand"]
                    port = ["local.a",1] if mask==1 else ["local.a",0] if mask==0 and eligible else ["local.b",0]
                    self.assertEqual(nodes["c"].inputs["image"], port)
                    self.assertEqual("b" in nodes, port[0]=="local.b")
            for v in [None, False, 1, ["other",0]]:
                self.outer["232"]["inputs"]["value"] = v
                with self.assertRaises(ValueError):
                    self.obj.assemble(wire, self.outer, "x", **self.flags)
            self.outer["232"]["inputs"]["value"] = "one shot"
            for j in range(6):
                for val in (None, 1, 0, "False"):
                    with self.assertRaises(ValueError):
                        self.obj.assemble(wire, self.outer, "x", **{**self.flags,f"flag{j}":val})
            spec["outside_triple"]["order"].append("b")
            changed = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(changed, self.outer, "x", **self.flags)

    def test_quiet_scene_pair_preserves_other_branches_and_strict_guards(self):
        self._check_scoped_scene_routes("_QUIET_SCENE_PAIR_SHA256")

    def test_carried_scene_pair_preserves_other_branches_and_strict_guards(self):
        self._check_scoped_scene_routes("_CARRIED_SCENE_PAIR_SHA256")

    def _check_scoped_scene_routes(self, identity):
        spec = json.loads(self.plan)
        self.outer["232"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}}
        spec["fields"] = {"232": "value"}
        clean = {"x": ["Fixture", {"plan": ""}], "232": ["PrimitiveStringMultiline", {"value": None}]}
        spec["outer"] = digest(json.dumps(clean, sort_keys=True, separators=(",", ":")))
        spec["outside_triple"] = {"order": ["a","c"], "links":{"c":{"image":["a",0]}}, "end":["c",0]}
        wire = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
        with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
            self.obj.assemble(wire, self.outer, "x", **self.flags)
        with patch.object(route, identity, digest(wire)):
            for txt, eligible in [
                ("",False), ("  ",False), ("[Shot 1]",True), ("[Shot 3]",False),
                ("[ſhot 3]",False), ("[SHOT 3] [sHoT 4]",True), ("a"*160000,True), ("a"*160001,False), ("[Shot 3] [Shot 4]",True), ("[sHOT 3]",False), ("[Shot 3] [Shot 4] [Shot 7]",True), ("[Shot 2] [Shot 3]",False),
            ]:
                self.outer["232"]["inputs"]["value"] = txt
                for mask in (*range(64),0,1,0):
                    flags = {f"flag{i}": bool(mask & (32 >> i)) for i in range(6)}
                    nodes = self.obj.assemble(wire, self.outer, "x", **flags)["expand"]
                    port = ["local.a",1] if mask==1 else ["local.a",0] if mask==0 and eligible else ["local.b",0]
                    self.assertEqual(nodes["c"].inputs["image"], port)
                    self.assertEqual("b" in nodes, port[0]=="local.b")
            for v in [None, False, 1, ["other",0]]:
                self.outer["232"]["inputs"]["value"] = v
                with self.assertRaises(ValueError):
                    self.obj.assemble(wire, self.outer, "x", **self.flags)
            self.outer["232"]["inputs"]["value"] = "one shot"
            for j in range(6):
                for val in (None, 1, 0, "False"):
                    with self.assertRaises(ValueError):
                        self.obj.assemble(wire, self.outer, "x", **{**self.flags,f"flag{j}":val})
            spec["outside_triple"]["order"].append("b")
            changed = self.outer["x"]["inputs"]["plan"] = json.dumps(spec)
            with self.assertRaisesRegex(ValueError, "Unrecognized video plan"):
                self.obj.assemble(changed, self.outer, "x", **self.flags)


class NativeTakeSelectionTests(unittest.TestCase):
    def setUp(self):
        fake = SimpleNamespace(GraphBuilder=Graph, is_link=lambda v: isinstance(v, list))
        mock = patch.dict(sys.modules, {"comfy_execution.graph_utils": fake})
        mock.start()
        self.addCleanup(mock.stop)
        self.words = "甲乙丙丁" * 6
        self.script = "bright blue\nvoice: gentle " + self.words
        self.inv = "verified\n" + self.script
        self.flags = {"flag%d" % j: False for j in range(6)}
        self.spec = {
            "fields": {"a": "image", "b": "image", "t": "value", "c": "value",
                       "v": "audio", "e": "image", "m": "index"},
            "routes": {}, "base": {"z": ["Classic", {}]}, "default": ["z", 0],
            "native": {"t1": ["Text", {}], "m1": ["Model", {"line": ["t1", 0]}]},
            "native_end": ["m1", 0],
            "profile": {
                "inputs": ["a", "b", "t", "c"], "bindings": ["m1", "t1"],
                "limit": 15, "summary": "verified", "excluded": "blocked",
                "template": r"(?P<look>[a-z ]+)\nvoice: (?P<style>[a-z ]+) (?P<line>[甲乙丙丁，]+)",
                "marker": "\nvoice: ", "groups": {"visual": ["look"], "voice": ["style"]},
                "visual": "bright blue white hidden", "voice": "gentle bright low high",
                "conflict": "hidden", "pose": [], "pose_text": "still",
                "contradictions": [["low", "high"]]
            },
        }
        raw = {"a": "api/" + "a"*64 + ".png", "b": "openapi/" + "b"*64 + ".jpg",
               "t": self.script, "c": 15, "v": "None", "e": "None", "m": 0}
        self.graph = {"x": {"class_type": "Fixture", "inputs": {"plan": ""}}}
        for k, field in self.spec["fields"].items():
            kind = "PrimitiveStringMultiline" if k == "t" else "Fixture"
            self.graph[k] = {"class_type": kind, "inputs": {field: raw[k]}}
        self.graph["m"]["inputs"].update(value0=0, value1=1)
        clean = {k: [n["class_type"], dict(n["inputs"])] for k, n in self.graph.items()}
        for k, field in self.spec["fields"].items():
            clean[k][1][field] = None
        self.spec["outer"] = digest(json.dumps(clean, sort_keys=True, separators=(",", ":")))
        self.plan = json.dumps(self.spec)
        self.graph["x"]["inputs"]["plan"] = self.plan
        self.route = route.PPCFixedVideoRoute()

    def take(self, **extra):
        args = dict(self.flags, inventory=self.inv)
        args.update(extra)
        with patch.object(route, "_NATIVE_TAKE_SHA256", digest(self.plan)):
            return self.route.assemble(self.plan, self.graph, "x", **args)["expand"]

    def test_native_one_branch_no_state_persists(self):
        before = json.dumps(self.graph)
        for _ in range(3):
            selected = self.take()
            self.assertEqual(set(selected), {"t1", "m1"})
            self.assertEqual(selected["m1"].inputs["line"], ["local.t1", 0])
            self.assertEqual(selected["m1"].inputs["length"], 158)
            self.assertEqual(selected["t1"].inputs["value"], "bright blue still\nvoice: gentle " + self.words)
            for val in (None, True, "verified\n", self.inv + "!", "unknown\n" + self.script):
                self.assertEqual(set(self.take(inventory=val)), {"z"})
        self.assertEqual(before, json.dumps(self.graph))

    def test_native_ineligible_inputs(self):
        for k, value in (("v", "sample"), ("m", 1), ("e", "present"), ("c", 14),
                         ("a", "None"), ("b", "api/" + "a"*64 + ".jpg")):
            args = self.graph[k]["inputs"]
            name = self.spec["fields"][k]
            original = args[name]
            args[name] = value
            self.assertEqual(set(self.take()), {"z"})
            args[name] = original
        for a, b in (("blue", "hidden"), ("blue", "unexpected"), ("bright", "blocked"),
                     ("gentle", "low high"), ("gentle", "foreign"), (self.words, "甲"*15),
                     (self.words, "甲"*59), (self.words, "甲"*18 + "，"*11), ("blue", "blue\0")):
            line = self.graph["t"]["inputs"]["value"] = self.script.replace(a, b)
            self.assertEqual(set(self.take(inventory="verified\n" + line)), {"z"})

    def test_native_plan_bound_to_outer(self):
        for idx in range(1, 64):
            with self.assertRaises(ValueError):
                self.take(**{"flag%d" % j: bool(idx & (1 << j)) for j in range(6)})
        for value in (0, 1, "false", None):
            with self.assertRaises(ValueError):
                self.take(flag0=value)
        for value in (True, False, "false", 0):
            with self.assertRaises(ValueError):
                self.take(continuous_dialogue=value)
        self.graph["x"]["inputs"]["extra"] = 1
        with self.assertRaises(ValueError):
            self.take()
        with self.assertRaises(ValueError):
            self.route.assemble(self.plan + " ", self.graph, "x", **self.flags)


class BoundedSelectionTests(unittest.TestCase):
    def sample(self, with_voice=False):
        source = "subject_definitions:\n<Subject 1> (S1)\ndetailed_description:\n[Shot 1]\n<Subject 1> (S1) <d>[English]Hello.</d>\noverall_soundscape:\nRoom."
        if with_voice:
            source = source.replace("(S1)\n", "(S1) <Audio 1>\n", 1)
        graph = {
            "232": dict(class_type="PrimitiveStringMultiline", inputs={"value": source}),
            "picture": dict(inputs={"image": "api/" + "c" * 64 + ".png"}),
            "speech": dict(inputs={"audio": "api/" + "b" * 64 + ".wav" if with_voice else "None"}),
            "menu": dict(inputs={"index": 0}),
        }
        spec = dict(fields={"232": "value", "picture": "image", "speech": "audio", "menu": "index"},
                    slots={"image": ["picture"], "audio": ["speech"]})
        inventory = dict(images=[1], audios=[1] if with_voice else [], videos=[])
        timing = dict(schema="rh-native-source-v1", mode="with_voice" if with_voice else "without_voice",
                      inventory=inventory, subject_defs={"1": {}},
                      source=source.replace("detailed_description:", "Declared uploaded references, with their original user roles: <Picture 1>.\ndetailed_description:"),
                      shots=[dict(shot=0, visual_only=False, source_blocks=[0])],
                      rows=[dict(text="Hello.", subject="1", source_block=0, shot=0, voice=1 if with_voice else None)])
        row = timing["rows"][0]
        row.update(language="English", raw_dialogue="<d>[English]Hello.</d>")
        timing["shots"][0].update(text=row["text"], parts=[row], body=source[source.index("[Shot 1]"):])
        timing.update(header=timing["source"].split("detailed_description:")[0], tail="\nRoom.",
                      subject_defs={"1": ["<Subject 1> (S1)" + (" <Audio 1>" if with_voice else "")]})
        row.update(action="[Shot 1]\n<Subject 1> (S1) ")
        timing["shots"][0].update(body=row["action"] + row["raw_dialogue"] + "\n", tail="\n", global_action="\n")
        return spec, graph, timing

    def test_control_matrix(self):
        for voice in (True, False):
            spec, graph, timing = self.sample(voice)
            for bits in range(64):
                control = "|".join(str(bool(bits & (1 << i))) for i in range(6))
                choice = route._ordinary_section(spec, graph, json.dumps(timing), control)
                self.assertEqual(choice, ("voiced" if voice else "plain") if bits == 2 * voice else "routes")

    def test_preserve_uncertain_inputs(self):
        for value in (True, 0.0, -1, 1, "0", None):
            spec, graph, timing = self.sample()
            graph["menu"]["inputs"]["index"] = value
            self.assertFalse(route._ordinary_entry(spec, graph))
        for where, key, value in [
            ("rows", "voice", True), ("rows", "shot", False), ("rows", "source_block", 0.0),
            ("shots", "source_blocks", [False]), ("shots", "visual_only", 0),
            ("shots", "authored_start", 1), ("rows", "text", " "), ("rows", "subject", "2")
        ]:
            spec, graph, timing = self.sample(True)
            timing[where][0][key] = value
            control = "False|True|False|False|False|False"
            self.assertEqual(route._ordinary_section(spec, graph, json.dumps(timing), control), "routes")

    def test_clock_and_attachment(self):
        spec, graph, timing = self.sample()
        control = "|".join(["False"] * 6)
        for start, end, expected in [(0, 15, "plain"), (1, 15, "routes"), (0, 16, "routes"), (0, 0, "routes")]:
            spec, graph, timing = self.sample()
            mark = "[Shot 1]"
            cut = mark + " From 00:%02d.000 to 00:%02d.000," % (start, end)
            for d, k in ((graph["232"]["inputs"], "value"), (timing, "source"),
                         (timing["shots"][0], "body"), (timing["rows"][0], "action")):
                d[k] = d[k].replace(mark, cut)
            timing["shots"][0].update(authored_start=start, authored_end=end)
            self.assertEqual(route._ordinary_section(spec, graph, json.dumps(timing), control), expected)
        spec, graph, timing = self.sample()
        raw = json.dumps(timing)
        for broken in ("", "[]", "null", raw[:-1] + ', "mode": "without_voice"}', raw + "x"):
            self.assertEqual(route._ordinary_section(spec, graph, broken, control), "routes")
        graph["speech"]["inputs"]["audio"] = "api/" + "c" * 64 + ".wav"
        self.assertEqual(route._ordinary_section(spec, graph, raw, control), "routes")

    def test_authored_words_and_blocks(self):
        context = "|".join(["False"] * 6)

        def choose(graph, timing):
            return route._ordinary_section(spec, graph, json.dumps(timing), context)

        for mode in range(7):
            spec, graph, timing = self.sample()
            row, shot = timing["rows"][0], timing["shots"][0]
            self.assertEqual(choose(graph, timing), "plain")
            if mode == 0:
                row["text"] = shot["text"] = "Wrong."
                row["raw_dialogue"] = "<d>[English]Wrong.</d>"
            elif mode == 1:
                raw = graph["232"]["inputs"]
                raw["value"] = raw["value"].replace("Hello.", "词" * 81)
                timing["source"] = timing["source"].replace("Hello.", "词" * 81)
                shot["body"] = shot["body"].replace("Hello.", "词" * 81)
            elif mode == 2:
                row["language"] = "Other"
            elif mode == 3:
                shot["parts"] = [dict(row, source_block=False)]
            elif mode == 4:
                row["raw_dialogue"] = "<d>[English]Wrong.</d>"
            elif mode == 5:
                row["text"] = "Wrong."
            else:
                shot["body"] = "[Shot 1]"
            self.assertEqual(choose(graph, timing), "routes")

    def test_two_shot_assignment(self):
        for voice in (True, False):
            spec, graph, timing = self.sample(voice)
            context = "|".join(str(x) for x in (False, voice, False, False, False, False))
            added = "[Shot 2]\n<Subject 1> (S1) <d>[English]Next.</d>\n"
            raw = graph["232"]["inputs"]
            raw["value"] = raw["value"].replace("overall_soundscape:", added + "overall_soundscape:")
            timing["source"] = timing["source"].replace("overall_soundscape:", added + "overall_soundscape:")
            row = dict(timing["rows"][0], shot=1, source_block=1, text="Next.", action="[Shot 2]\n<Subject 1> (S1) ",
                       raw_dialogue="<d>[English]Next.</d>")
            timing["shots"].append(dict(shot=1, body=added, global_action="\n", tail="\n", parts=[row], text="Next.",
                                        visual_only=False, source_blocks=[1]))
            timing["rows"].append(row)

            def choose():
                return route._ordinary_section(spec, graph, json.dumps(timing), context)

            self.assertEqual(choose(), "voiced" if voice else "plain")
            for i, shot in enumerate(timing["shots"]):
                shot["source_blocks"] = [1 - i]
                shot["parts"][0]["source_block"] = 1 - i
            timing["rows"].reverse()
            self.assertEqual(choose(), "routes")

    def test_body_and_roles(self):
        for voice in (False, True):
            control = "|".join(str(x) for x in (False, voice, False, False, False, False))
            for cue in ("<Subject 2>", "<Audio 2>", "(S2)", "<Picture 2>", "<Subject 01>", "(s 3)"):
                spec, graph, timing = self.sample(voice)
                raw = graph["232"]["inputs"]
                for d, key in [(raw, "value"), (timing, "source"), (timing["shots"][0], "body"),
                               (timing["rows"][0], "action")]:
                    d[key] = d[key].replace("[Shot 1]", "[Shot 1]\n" + cue)
                self.assertEqual(route._ordinary_section(spec, graph, json.dumps(timing), control), "routes")
            for location in ("", "overall_soundscape:", "[Shot 1]"):
                spec, graph, timing = self.sample(voice)
                cue = "The speaker exits. Hold for 20 seconds."
                for d, key in [(graph["232"]["inputs"], "value"), (timing, "source")]:
                    d[key] = d[key].replace(location, cue + location) if location else d[key] + cue
                self.assertEqual(route._ordinary_section(spec, graph, json.dumps(timing), control), "routes")

    def test_declared_role_and_clock_must_agree(self):
        for voice in (True, False):
            control = "|".join(str(x) for x in (False, voice, False, False, False, False))
            for mismatch in (None, 10, 20, "identity", "fragment", "repeated"):
                spec, graph, timing = self.sample(voice)
                if mismatch in ("identity", "fragment", "repeated"):
                    defs = timing["subject_defs"]["1"]
                    timing["subject_defs"]["1"] = {
                        "identity": ["<Picture 1>"], "fragment": ["<Subject 1>"], "repeated": defs + defs
                    }[mismatch]
                else:
                    cut = "[Shot 1] From 00:00.000 to 00:20.000,"
                    for d, key in ((graph["232"]["inputs"], "value"), (timing, "source"),
                                   (timing["shots"][0], "body"), (timing["rows"][0], "action")):
                        d[key] = d[key].replace("[Shot 1]", cut)
                    if mismatch:
                        timing["shots"][0].update(authored_start=0, authored_end=mismatch)
                self.assertEqual(route._ordinary_section(spec, graph, json.dumps(timing), control), "routes")

    def test_batched_fixed_parent_and_child_are_bound(self):
        self.assertRegex(route._BATCHED_ORIGINAL_SHA256, r"^[a-f0-9]{64}$")
        self.assertNotEqual(route._BATCHED_ORIGINAL_SHA256, route._BOUNDED_ORIGINAL_SHA256)
        for name in ("_BATCHED_ORIGINAL_SHA256", "_BOUNDED_ORIGINAL_SHA256"):
            for voice in (True, False):
                self.check_bounded_parent(name, voice)

    def check_bounded_parent(self, constant, voice):
        spec, graph, timing = self.sample(voice)
        graph["menu"]["inputs"].update(value0="standard", value1="other")
        graph["menu"]["class_type"] = "Menu"
        graph["speech"]["class_type"] = "Sound"
        graph["picture"]["class_type"] = "Picture"
        graph["parent"] = {"class_type": "PPCFixedVideoRoute", "inputs": {"plan": ""}}
        clean = {k: [v["class_type"], dict(v["inputs"])] for k, v in graph.items()}
        for k, field in spec["fields"].items():
            clean[k][1][field] = None
        spec["outer"] = digest(json.dumps(clean, sort_keys=True, separators=(",", ":")))
        spec["base"] = {"a": ["A", {}], "b": ["B", {}], "c": ["C", {"text": ["a", 0]}]}
        spec["default"] = ["c", 0]
        spec["partition"] = dict(timing="a", context="b", selectors=["000000"], child="next")
        for section in ("routes", "plain", "voiced"):
            spec[section] = {"000000": dict(
                order=["a", "b", "c"], end=["c", 0], links={},
                extra={"c": ["Final", {"text": ["a", 0], "mode": section}]})}
        plan = json.dumps(spec)
        graph["parent"]["inputs"]["plan"] = plan
        bits = {"flag" + str(i): False for i in range(6)}
        env = SimpleNamespace(GraphBuilder=Graph, is_link=lambda v: isinstance(v, list))
        parent, child = route.PPCFixedVideoRoute(), route.PPCFixedVideoContinuation()
        with patch.dict(sys.modules, {"comfy_execution.graph_utils": env}), patch.object(route, constant, digest(plan)):
            first = parent.assemble(plan, graph, "parent", **bits)
            self.assertEqual(set(first["expand"]), {"a", "b", "next"})
            wires = first["expand"]["next"].inputs
            dyn = SimpleNamespace(
                get_original_prompt=lambda: graph, get_parent_node_id=lambda key: "parent",
                get_node=lambda key: dict(class_type="PPCFixedVideoContinuation", inputs=wires))
            frame = json.dumps(timing)
            control = "|".join(str(x) for x in (False, voice, False, False, False, False))

            def resume(context, section="routes"):
                return child.resume(frame, context, section, "000000", dyn, "local.next")

            result = resume(control)["expand"]
            self.assertEqual(set(result), {"c"})
            self.assertEqual(result["c"].inputs, {"text": frame, "mode": "voiced" if voice else "plain"})
            self.assertEqual(resume("bad")["expand"]["c"].inputs["mode"], "routes")
            with self.assertRaises(ValueError):
                resume(control, "ordinary")
            with self.assertRaises(ValueError):
                parent.assemble(plan, graph, "parent", **dict(bits, flag0=0))
            with self.assertRaises(ValueError):
                parent.assemble(plan, graph, "parent", **dict(bits, flag1=True))
            with self.assertRaises(ValueError):
                parent.assemble(plan + " ", graph, "parent", **bits)
            with self.assertRaises(ValueError):
                wires["timing"][1] = False
                resume(control)
            wires["timing"][1] = 0
            graph["picture"]["inputs"]["extra"] = 1
            with self.assertRaises(ValueError):
                resume(control)
            with self.assertRaises(ValueError):
                parent.assemble(plan, graph, "parent", **bits)

    def test_presentation_does_not_change_earlier_parent_selection(self):
        names = ("_CHECKED_PRESENTATION_SHA256", "_BATCHED_ORIGINAL_SHA256", "_BOUNDED_ORIGINAL_SHA256")
        self.assertEqual(len({getattr(route, name) for name in names}), 3)
        for name in names:
            self.assertRegex(getattr(route, name), r"^[a-f0-9]{64}$")
            for voice in (False, True):
                self.check_bounded_parent(name, voice)

    def test_presentation_ambiguous_clock_before_vertical_falls_back(self):
        for voice in (False, True):
            control = "|".join(map(str, (False, voice, False, False, False, False)))
            for heading in ("summary:\n", "Frame and look: ", "audio:\n"):
                for instruction in (
                        "9:16 vertical pan begins at this timestamp (minutes:seconds).",
                        "9:16 vertical camera movement, not an aspect ratio.",
                        "9:16 vertical clip, play this at the given time.",
                        "9:16 vertical, reset the camera.",
                        "9:16 vertical picture",
                        "9:16 vertical clip",
                        "9:16 vertical",
                        "9:16 vertical, 480P",
                        "9:16 vertical motion begins."):
                    spec, graph, timing = self.sample(voice)
                    cue = heading + instruction
                    text = graph["232"]["inputs"]
                    text["value"] = text["value"].replace("detailed_description:", cue + "\ndetailed_description:")
                    for part in ("source", "header"):
                        timing[part] = timing[part].replace("Declared uploaded", cue + "\nDeclared uploaded")
                    self.assertEqual(route._ordinary_section(spec, graph, json.dumps(timing), control), "routes")

    def test_presentation_preserves_ordinary_size_limit(self):
        spec, graph, _ = self.sample()
        text = graph["232"]["inputs"]
        original = text["value"]
        for size in (6400, 6401, 8192, 8193):
            text["value"] = original.ljust(size, "a")
            self.assertEqual(route._ordinary_entry(spec, graph), size <= 6400)

    def test_compact_fallback_retains_prior_controls(self):
        names = ("_COMPACT_FALLBACK_SHA256", "_CHECKED_PRESENTATION_SHA256")
        self.assertNotEqual(*(getattr(route, name) for name in names))
        for name in names:
            self.assertRegex(getattr(route, name), r"^[a-f0-9]{64}$")
            for voice in (False, True):
                self.check_bounded_parent(name, voice)

    def test_compact_fallback_does_not_relax_menu_or_count(self):
        for voice in (False, True):
            spec, graph, _ = self.sample(voice)
            self.assertTrue(route._ordinary_entry(spec, graph))
            before = graph["232"]["inputs"]["value"]
            for more in ("\n[Shot 3]", "\n[Shot 1]", "\n[Shot 49]"):
                graph["232"]["inputs"]["value"] = before + more
                self.assertFalse(route._ordinary_entry(spec, graph))
            graph["232"]["inputs"]["value"] = before
            for k, field in spec["fields"].items():
                if field != "index":
                    continue
                original = graph[k]["inputs"][field]
                for v in (False, True, 1, 0.0, "0", None):
                    graph[k]["inputs"][field] = v
                    self.assertFalse(route._ordinary_entry(spec, graph))
                graph[k]["inputs"][field] = original

    def test_preparation_routes_retain_old_and_new_parent(self):
        names = ("_SHARED_PREPARATION_SHA256", "_COMPACT_FALLBACK_SHA256")
        self.assertNotEqual(*(getattr(route, name) for name in names))
        for name in names:
            self.assertRegex(getattr(route, name), r"^[a-f0-9]{64}$")
            for voice in (False, True):
                self.check_bounded_parent(name, voice)

    def test_preparation_special_voice_path_keeps_fallback(self):
        for voice in (False, True):
            spec, graph, timing = self.sample(voice)
            for index in (0, 2, 3, 4, 5):
                flags = [False, voice, False, False, False, False]
                flags[index] = True
                self.assertEqual(route._ordinary_section(spec, graph, json.dumps(timing),
                                                         "|".join(map(str, flags))), "routes")

    def scene_parent(self, voice, direct):
        spec, graph, timing = self.sample(voice)
        graph["menu"]["inputs"].update(value0="a", value1="b", index=int(direct))
        for key in ("menu", "speech", "picture"):
            graph[key]["class_type"] = key.title()
        graph["parent"] = {"class_type": "PPCFixedVideoRoute", "inputs": {"plan": ""}}
        clean = {k: [v["class_type"], dict(v["inputs"])] for k, v in graph.items()}
        for k, field in spec["fields"].items():
            clean[k][1][field] = None
        spec["outer"] = digest(json.dumps(clean, sort_keys=True, separators=(",", ":")))
        spec["base"] = {"a": ["A", {}], "c": ["C", {"text": ["a", 0]}], "d": ["D", {}]}
        spec["default"] = ["d", 0]
        spec["partition"] = dict(timing="a", context="b", selectors=["000000", "000010"], child="next")
        for section in ("routes", "plain", "voiced"):
            spec[section] = {"000000": dict(order=["a", "c", "b"], end=["c", 0],
                                               links={"c": {"branch": section}}, extra={"b": ["B", {}]})}
        spec["routes"]["000010"] = dict(order=["a", "c", "d", "b"], end=["d", 0],
                                        links={}, extra={"b": ["B", {}]})
        plan = json.dumps(spec)
        graph["parent"]["inputs"]["plan"] = plan
        return plan, graph, json.dumps(timing)

    def test_early_scene_direct_and_partition(self):
        env = SimpleNamespace(GraphBuilder=Graph, is_link=lambda v: isinstance(v, list))
        parent, child = route.PPCFixedVideoRoute(), route.PPCFixedVideoContinuation()
        for voice in (False, True):
            for direct in (False, True):
                plan, graph, timing = self.scene_parent(voice, direct)
                with patch.dict(sys.modules, {"comfy_execution.graph_utils": env}), \
                        patch.object(route, "_EARLY_SCENE_GATE_SHA256", digest(plan)):
                    for number in range(64):
                        bits = {"flag" + str(i): bool(number & (32 >> i)) for i in range(6)}
                        if number not in (0, 2):
                            with self.assertRaises(ValueError):
                                parent.assemble(plan, graph, "parent", **bits)
                            continue
                        first = parent.assemble(plan, graph, "parent", **bits)
                        last = "d" if number else "c"
                        expected = {"a", "c", "d"} if number else {"a", "c"}
                        if direct:
                            self.assertEqual(set(first["expand"]), expected)
                            self.assertEqual(first["result"][0], ["local." + last, 0])
                            continue
                        self.assertEqual(set(first["expand"]), {"a", "b", "next"})
                        wires = first["expand"]["next"].inputs
                        dyn = SimpleNamespace(get_original_prompt=lambda: graph, get_parent_node_id=lambda key: "parent",
                                              get_node=lambda key: dict(class_type="PPCFixedVideoContinuation", inputs=wires))
                        selector = "000010" if number else "000000"
                        for gate in (False, True):
                            context = "|".join(str(x) for x in (False, voice, False, False, gate, False))
                            args = timing, context, "routes", selector, dyn, "local.next"
                            if bool(number) != gate:
                                with self.assertRaises(ValueError):
                                    child.resume(*args)
                                continue
                            result = child.resume(*args)
                            self.assertEqual(result["result"][0], ["local." + last, 0])
                            self.assertEqual(set(result["expand"]), expected - {"a"})
                            if not number:
                                self.assertEqual(result["expand"]["c"].inputs["branch"], "voiced" if voice else "plain")
                            for bad in ("", context + "|False", context.replace("False", "0", 1)):
                                with self.assertRaises(ValueError):
                                    child.resume(timing, bad, *args[2:])

    def test_early_scene_keeps_prior_parent_and_refuses_foreign_inputs(self):
        self.assertIn(route._EARLY_SCENE_GATE_SHA256, route.PPCFixedVideoRoute.DESCRIPTION)
        for voice in (False, True):
            self.check_bounded_parent("_SHARED_PREPARATION_SHA256", voice)
        plan, graph, timing = self.scene_parent(True, False)
        bits = {"flag" + str(i): False for i in range(6)}
        with patch.object(route, "_EARLY_SCENE_GATE_SHA256", digest(plan)):
            for invalid in (0, 1, "True", None, []):
                with self.assertRaises(ValueError):
                    route.PPCFixedVideoRoute().assemble(plan, graph, "parent", **{**bits, "flag4": invalid})
            with self.assertRaises(ValueError):
                route.PPCFixedVideoRoute().assemble(plan, graph, "parent", continuous_dialogue=False, **bits)
            graph["menu"]["inputs"]["value1"] = "changed"
            with self.assertRaises(ValueError):
                route.PPCFixedVideoRoute().assemble(plan, graph, "parent", **bits)
