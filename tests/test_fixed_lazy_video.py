import unittest
from yunlu_nodes.fixed_lazy_video import PPCFixedLazyVideo8 as Node


class LazyVideoTest(unittest.TestCase):
    def test_contract(self):
        expected = ["merged", "plan"] + [f"flag{i}" for i in range(7)]
        self.assertEqual(list(Node.INPUT_TYPES()["required"]), expected)
        self.assertEqual(Node.RETURN_TYPES, ("VIDEO",))

    def test_rejects_untrusted_or_inactive_plan(self):
        for merged in (True, False, None):
            with self.assertRaisesRegex(RuntimeError, "PRIVATE_PLAN_GUARD"):
                Node().expand(merged, "{}")


    def test_silent_insert_revision_is_separate(self):
        from yunlu_nodes.fixed_lazy_video import PPCFixedLazyVideo13 as Revised
        self.assertEqual(Node.INPUT_TYPES(), Revised.INPUT_TYPES())
        self.assertEqual(Node.RETURN_TYPES, Revised.RETURN_TYPES)
        self.assertNotEqual(Node._plan_digest, Revised._plan_digest)
        for merged in (True, False, None):
            with self.assertRaisesRegex(RuntimeError, "PRIVATE_PLAN_GUARD"):
                Revised().expand(merged, "{}")
