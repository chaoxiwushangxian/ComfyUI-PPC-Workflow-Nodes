import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from yunlu_nodes.reference_slot_batch import PPCReferenceSlotBatch as Batch
from yunlu_nodes.reference_slot_image import PPCReferenceSlotImage as Single


def controls(n):
    return {f"{key}{i}": val for i in range(9)
            for key, val in (("position", (i+n) % 10), ("compose", False), ("crop", False))}


class BatchTest(unittest.TestCase):
    def test_inputs(self):
        required = Batch.INPUT_TYPES()["required"]
        self.assertEqual(len(required), 39)
        self.assertEqual(Batch.RETURN_TYPES, ("IMAGE",) * 9)
        self.assertEqual(sum(v[1].get("lazy", False) for v in required.values()), 12)

    def test_all_positions_and_crops(self):
        node = Batch()
        sources = {"value" + str(n): object() for n in range(10)}
        sources["cropped"] = object()
        for n in range(10):
            for flag in (True, False):
                for i in range(9):
                    args = controls(n)
                    args["crop" + str(i)] = flag
                    want = []
                    for j in range(9):
                        key, _ = Single.pick(args[f"position{j}"], args[f"crop{j}"], False)
                        want.append(key)
                    requested = node.check_lazy_status(**args)
                    self.assertEqual(requested, list(dict.fromkeys(want)))
                    selected = {key: sources[key] for key in requested}
                    self.assertEqual(node.check_lazy_status(**args, **selected), [])
                    self.assertEqual(node.select(None, None, **args, **selected),
                                     tuple(sources[key] for key in want))

    def test_repeated(self):
        args = controls(0)
        args.update({f"position{i}": 4 for i in range(9)})
        self.assertEqual(Batch().check_lazy_status(**args), ["value4"])

    def test_invalid_types(self):
        for key, value in (("position5", -1), ("position2", 10), ("position1", True),
                           ("compose8", 0), ("crop1", "false")):
            with self.assertRaises(ValueError):
                Batch().check_lazy_status(**{**controls(0), key: value})

    def test_current_dynamic_links(self):
        class Builder:
            def __init__(self):
                self.nodes = []

            def node(self, name, **values):
                index = len(self.nodes)
                self.nodes.append((name, values))
                return SimpleNamespace(out=lambda port: [str(index), port])

            def finalize(self):
                return self.nodes

        stub = SimpleNamespace(GraphBuilder=Builder)
        inputs = Batch.INPUT_TYPES()["required"]
        args = controls(1)
        args.update(compose0=True, compose6=True, crop6=True)
        self.assertNotIn("cropped", Batch().check_lazy_status(**args))
        with patch.dict(sys.modules, {"comfy_execution.graph_utils": stub}):
            for parent in ("a", "b"):
                raw = {key: [parent+key, 0] for key in inputs}
                dyn = SimpleNamespace(get_node=lambda uid: {"inputs": raw})
                selected = {key: object() for key in Batch().check_lazy_status(**args)}
                result = Batch().select(dyn, parent, **args, **selected)
                self.assertEqual(len(result["expand"]), 2)
                for index, slot in enumerate((0, 6)):
                    name, links = result["expand"][index]
                    self.assertEqual(name, "PPCReferenceSlotImage")
                    self.assertEqual(len(links), 15)
                    for key in links:
                        suffix = str(slot) if key in ("crop", "compose", "position") else ""
                        self.assertEqual(links[key], raw[key + suffix])
                    self.assertEqual(result["result"][slot], [str(index), 0])
                self.assertIs(result["result"][1], selected["value2"])
