import unittest

import torch

from yunlu_nodes.product_refmod import NODE_CLASS_MAPPINGS
from yunlu_nodes.product_refmod_asset import MAX_ALL_IMAGE_BYTES, MAX_IMAGE_BYTES, _encode_product_sources


class ProductRefModV3Test(unittest.TestCase):
    def test_registration_preserves_v2_contract_with_separate_v3_budget(self):
        v2 = NODE_CLASS_MAPPINGS["MAXAPIProductRefModMakerV2"]
        v3 = NODE_CLASS_MAPPINGS["MAXAPIProductRefModMakerV3"]
        self.assertEqual(v2.INPUT_TYPES(), v3.INPUT_TYPES())
        self.assertEqual(v2.RETURN_TYPES, v3.RETURN_TYPES)
        self.assertEqual(v2.ENCODER.MAX_INPUT_BYTES, MAX_ALL_IMAGE_BYTES)
        self.assertEqual(v3.ENCODER.MAX_INPUT_BYTES, 8 * MAX_IMAGE_BYTES)

    def test_eight_sources_respect_decoded_budget_and_keep_slot_order(self):
        images = [torch.full((1, 32, 32, 3), index / 8) for index in range(8)]
        total_bytes = sum(image.numel() * image.element_size() for image in images)

        def encode(image):
            return torch.full((1, 24, 1, 2, 2), image[0, 0, 0, 0].item())

        def resize(image, _resolution, *, canvas):
            self.assertEqual(canvas, (32, 32))
            return image

        with self.assertRaisesRegex(ValueError, "Decoded image budget exceeded at source 8"):
            _encode_product_sources(images, encode, resize, max_input_bytes=total_bytes - 1)
        latents, bindings, _, _, slots = _encode_product_sources(
            images, encode, resize, max_input_bytes=total_bytes,
        )
        self.assertEqual(slots, list(range(1, 9)))
        self.assertEqual([binding["slot"] for binding in bindings], slots)
        self.assertEqual(latents[0, 0, :, 0, 0].tolist(), [index / 8 for index in range(8)])
