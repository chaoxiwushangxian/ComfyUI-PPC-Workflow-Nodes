import unittest
from itertools import product
from yunlu_nodes.reference_slot_image import PPCReferenceSlotImage


class Slots(unittest.TestCase):
    def test_source(self):
        node = PPCReferenceSlotImage()
        for index, cut, scene in product(range(10), (False, True), (False, True)):
            value = "cropped" if cut else "value" + str(index)
            self.assertEqual(node.pick(index, cut, scene), (value, scene))
            self.assertEqual(
                node.check_lazy_status(index, cut, scene), [] if scene else [value]
            )
            self.assertEqual(
                node.check_lazy_status(index, cut, scene, **{value: object()}), []
            )
            if not scene:
                sentinel = object()
                self.assertIs(
                    node.select(index, cut, scene, None, "id", **{value: sentinel})[0],
                    sentinel,
                )

    def test_invalid(self):
        for i in (True, 10, -1, "2", None):
            with self.assertRaises(ValueError):
                PPCReferenceSlotImage.pick(i, False, False)
        for v in ("false", None, 1):
            with self.assertRaises(ValueError):
                PPCReferenceSlotImage.pick(0, v, False)
            with self.assertRaises(ValueError):
                PPCReferenceSlotImage.pick(0, False, v)

    def test_scene(self):
        try:
            from comfy_execution.graph_utils import GraphBuilder
        except ImportError:
            self.skipTest("requires ComfyUI")

        class Dynamic:
            def get_node(self, key):
                return {"inputs": {"scene": ["back", 0], "value4": ["item", 0]}}

        out = PPCReferenceSlotImage().select(4, False, True, Dynamic(), "id")
        nodes = out["expand"]
        self.assertEqual(
            [n["class_type"] for n in nodes.values()],
            ["GetImageSize", "ImageScale", "RMBG", "ImageCompositeMasked"],
        )
        last = nodes[out["result"][0][0]]["inputs"]
        self.assertEqual(last["source"], ["item", 0])
        self.assertEqual(nodes[last["destination"][0]]["inputs"]["image"], ["back", 0])
        self.assertEqual(last["mask"][1], 1)
        self.assertEqual(nodes[last["mask"][0]]["inputs"]["image"], ["item", 0])
