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
        self.assertEqual(len(STAGES), 16)
        self.assertIn("414013", STAGES)
        self.assertIn("7801602", STAGES)
        self.assertEqual(node().run(' {"value": 1} ', False, "500024"), (' {"value": 1} ',))

    def test_failure_keeps_first_node_and_known_code(self):
        node = PPCRequireRunnerSuccess()
        with self.assertRaises(ValueError) as raised:
            node.run("AssertionError: silent_hold_without_duration: private detail", True, "500024")
        diagnostic, hint = str(raised.exception).splitlines()
        self.assertEqual(diagnostic, "PPC_FIRST_ERROR node=500024 type=AssertionError silent_hold_without_duration")
        self.assertIn("有一个无对白镜头缺少可用的时长", hint)
        self.assertNotIn("private detail", hint)

    def test_hint_identifies_the_failed_shot_and_masks_extra_context(self):
        node = PPCRequireRunnerSuccess()
        for detail, expected in (("shot=7", "第 7 镜"), ("shot=7: private detail", "有一个无对白镜头")):
            with self.subTest(detail=detail), self.assertRaises(ValueError) as raised:
                node.run(f"AssertionError: silent_hold_without_duration: {detail}", True, "500024")
            message = str(raised.exception)
            self.assertIn(expected, message)
            self.assertIn("本镜无对白，停留 2 秒", message)
            self.assertNotIn("private detail", message)

    def test_reuses_actionable_hints_for_known_input_errors(self):
        node = PPCRequireRunnerSuccess()
        for source, error, hint in (
            ("500000", "ValueError: missing_reference", "对应编号槽位"),
            ("500009", "AssertionError: dialogue_tag_boundaries", "<d> 和 </d>"),
            ("500024", "AssertionError: invalid_silent_hold", "结束时间晚于开始时间"),
        ):
            with self.subTest(error=error), self.assertRaises(ValueError) as raised:
                node.run(error, True, source)
            self.assertIn(hint, str(raised.exception))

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
