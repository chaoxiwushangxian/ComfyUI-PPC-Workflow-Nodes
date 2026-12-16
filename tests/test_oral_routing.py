import unittest
from ppc_workflow_nodes import oral_reference, refmod_consumer


class OralRoutingTests(unittest.TestCase):
    def test_legacy_and_new_consumer_agree(self):
        routing = '{"ip_oral":1,"wardrobe":true,"route_slot_1":1}'
        self.assertTrue(refmod_consumer.invoke(refmod_consumer._oral_mode,
                                              {"reference_routing_json": routing}))
        text, applied = refmod_consumer._vip_single_authored_prompt(
            "scene", "<Picture 1> as wardrobe only", 2, [1], routing)
        self.assertTrue(applied)
        self.assertIn("<Picture 1> supplies clothing only", text)
        self.assertNotIn("<Picture 2> supplies clothing only", text)
        self.assertIsNone(refmod_consumer._oral_mode())

    def test_unknown_errors_do_not_leak(self):
        self.assertNotIn("private", oral_reference.public(ValueError("private")))
        with self.assertRaisesRegex(ValueError, "VIP_PRODUCT_INVALID"):
            oral_reference.validate("product", "invalid!", "", 1)
