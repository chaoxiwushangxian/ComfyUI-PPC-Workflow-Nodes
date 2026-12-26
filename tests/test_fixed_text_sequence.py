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

class CheckedSequenceTests(unittest.TestCase):
    steps = ("799253", "978001", "978005", "978003", "979001", "979003")

    def test_checked_group_appended_without_changing_old_menu(self):
        req = PPCFixedTextSequence.INPUT_TYPES()["required"]
        self.assertEqual(req["group"][0], list(_GROUPS) + ["979003"])
        for key in self.steps:
            cls = NODE_CLASS_MAPPINGS["PPCFixed" + key]
            self.assertEqual(cls.RETURN_TYPES, PPCFixedTextSequence.RETURN_TYPES)
            self.assertEqual(set(cls.INPUT_TYPES()["required"]),
                             {"input_text"} if key == "978005" else {"input_text", "input_json"})
        for val in ("979003 ", 979003, True, "978005", "979005", None):
            with self.assertRaises(ValueError):
                PPCFixedTextSequence().run(val, "input", "env")

    def test_each_first_error_and_success(self):
        for failed in (*self.steps, None):
            with self.subTest(failed=failed):
                calls = []

                def make(key):
                    class Op:
                        def run(self, **kwargs):
                            calls.append((key, kwargs))
                            return (key, "json:" + key, failed == key)
                    return Op

                with patch.dict("ppc_workflow_nodes.fixed_text_sequence.FIXED_TEXT_CLASS_MAPPINGS",
                                {"PPCFixed" + k: make(k) for k in self.steps}):
                    output = PPCFixedTextSequence().run("979003", "initial", "context")
                expected = []
                prev = "initial"
                for k in self.steps:
                    args = {"input_text": prev}
                    if k != "978005":
                        args["input_json"] = "context"
                    expected.append((k, args))
                    prev = k
                    if failed == k:
                        break
                self.assertEqual(calls, expected)
                self.assertEqual(output, (prev, "json:" + prev, failed is not None))

    def test_invalid_step_result_never_falls_through(self):
        for value in (None, ("x", "y"), ("x", "y", 0), ("x", "y", None), ("x", "y", "false")):
            class Bad:
                def run(self, **kwargs):
                    return value
            with patch.dict("ppc_workflow_nodes.fixed_text_sequence.FIXED_TEXT_CLASS_MAPPINGS",
                            {"PPCFixed799253": Bad}):
                with self.assertRaises(ValueError):
                    PPCFixedTextSequence().run("979003", "", "")

    def test_real_steps_match_individual_execution(self):
        for initial, env in (("bad", "{}"), ("null", "[]"), ("{}", "not json"),
                             ('{"prompt":"A shot."}', '{"segment":{}}')):
            text = initial
            for key in self.steps:
                args = {"input_text": text}
                if key != "978005":
                    args["input_json"] = env
                result = NODE_CLASS_MAPPINGS["PPCFixed" + key]().run(**args)
                if result[2]:
                    break
                text = result[0]
            self.assertEqual(PPCFixedTextSequence().run("979003", initial, env), result)
