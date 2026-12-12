"""Check reference packing against uncached bytes and active slot names."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from ppc_workflow_nodes import refmod_consumer as refmod


@unittest.skipIf(np is None, "requires numpy")
class ReferencePackingTests(unittest.TestCase):
    def test_size_content_and_current_slot(self):
        pixels = np.linspace(0, 1, 16 * 32 * 3, dtype=np.float32).reshape(16, 32, 3)
        changed = pixels.copy()
        changed[-1] = 0
        cache = {}
        for image, slot, count in [
            (pixels, "vip_img1", 1),
            (pixels.reshape(32, 16, 3), "vip_img1", 2),
            (pixels[None], "vip_img6", 2),
            (pixels.copy(), "vip_scene", 2),
            (changed, "vip_scene", 3),
        ]:
            with self.subTest(slot=slot, shape=image.shape):
                self.assertEqual(refmod._vip_encode_image(image, slot, cache),
                                 refmod._vip_encode_image(image, slot))
                self.assertEqual(len(cache), count)
