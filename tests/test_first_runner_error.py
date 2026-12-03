import unittest

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from ppc_workflow_nodes.first_error import PPCRequireRunnerSuccess, STAGES


class FirstRunnerErrorTest(unittest.TestCase):
    def test_registered_and_passes_success_through(self):
        name = "PPCRequireRunnerSuccess"
        node = NODE_CLASS_MAPPINGS[name]
        self.assertIs(node, PPCRequireRunnerSuccess)
        self.assertIn(name, NODE_DISPLAY_NAME_MAPPINGS)
        required = node.INPUT_TYPES()["required"]
        self.assertEqual(tuple(required), ("result_text", "has_error", "source_node"))
        self.assertEqual(required["source_node"], (list(STAGES),))
        self.assertEqual(len(STAGES), 14)
        self.assertEqual(node().run(' {"value": 1} ', False, "500024"), (' {"value": 1} ',))

    def test_failure_keeps_first_node_and_known_code(self):
        node = PPCRequireRunnerSuccess()
        with self.assertRaises(ValueError) as raised:
            node.run("AssertionError: silent_hold_without_duration: private detail", True, "500024")
        self.assertEqual(str(raised.exception),
                         "PPC_FIRST_ERROR node=500024 type=AssertionError silent_hold_without_duration")

    def test_unknown_type_or_detail_cannot_be_echoed(self):
        node = PPCRequireRunnerSuccess()
        for message, flag, kind in (
            ("RuntimeError: https://example.invalid/private", True, "RuntimeError"),
            ("PrivateOrderError: customer script", True, "RunnerError"),
            (None, None, "RunnerError"),
        ):
            with self.subTest(kind=kind), self.assertRaises(ValueError) as raised:
                node.run(message, flag, "500009")
            self.assertEqual(str(raised.exception), f"PPC_FIRST_ERROR node=500009 type={kind}")
        with self.assertRaisesRegex(ValueError, "^PPC_FIRST_ERROR: invalid_source_node$"):
            node.run("{}", False, "400232")
