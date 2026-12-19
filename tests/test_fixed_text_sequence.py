import unittest
from unittest.mock import patch

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS
from ppc_workflow_nodes.fixed_text_sequence import PPCFixedTextSequence, _GROUPS


class FixedSequenceTests(unittest.TestCase):
    def test_contract(self):
        self.assertIs(NODE_CLASS_MAPPINGS["PPCFixedTextSequence"], PPCFixedTextSequence)
        self.assertEqual(len(_GROUPS), 9)
        for group, keys in _GROUPS.items():
            self.assertEqual(keys[-1], group)
            for key in keys:
                op = NODE_CLASS_MAPPINGS["PPCFixed" + key]
                self.assertEqual(op.RETURN_TYPES, PPCFixedTextSequence.RETURN_TYPES)
                self.assertEqual(set(op.INPUT_TYPES()["required"]),
                                 {"input_text"} if group == "799251" and key != group else {"input_text", "input_json"})

    def test_equivalent(self):
        for group, keys in _GROUPS.items():
            for text, env in (("{}", "{}"), ("null", "[]"), ("bad", "bad"), ('{"clean":"abc"}', "{}")):
                with self.subTest(group=group, text=text):
                    value = text
                    for key in keys:
                        result = NODE_CLASS_MAPPINGS["PPCFixed" + key]().run(value) if group == "799251" and key != group else NODE_CLASS_MAPPINGS["PPCFixed" + key]().run(value, env)
                        value = result[0]
                    self.assertEqual(PPCFixedTextSequence().run(group, text, env), result)

    def test_order_and_error_forwarding(self):
        for group, keys in _GROUPS.items():
            calls = []

            def make(key):
                class Op:
                    def run(self, input_text, input_json=None):
                        calls.append((key, input_text, input_json))
                        return (key, "field", True)
                return Op

            with patch.dict("ppc_workflow_nodes.fixed_text_sequence.FIXED_TEXT_CLASS_MAPPINGS",
                            {"PPCFixed" + key: make(key) for key in keys}):
                result = PPCFixedTextSequence().run(group, "start", "context")
                self.assertEqual(result, (group, "field", True))
                self.assertEqual(calls, list(zip(keys, ("start",) + keys[:-1], [None] * 10 + ["context"] if group == "799251" else ["context"] * len(keys))))

    def test_unknown_group(self):
        for group in ("", None, [], 1, False, "custom", "500100 "):
            with self.assertRaises(ValueError):
                PPCFixedTextSequence().run(group, "", "")
