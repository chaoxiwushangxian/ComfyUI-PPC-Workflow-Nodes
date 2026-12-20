"""Regression coverage for local serialization reuse, including legacy fallbacks."""
import json
import unittest
from unittest.mock import patch

from ppc_workflow_nodes import serialize


class OutputReuseTests(unittest.TestCase):
    def test_native_values_are_dumped_once(self):
        for value in ({}, [], {"a": [None, True, 1.5, "中文\n🥛"]}, [{"b": "x"}, 0]):
            expected = json.dumps(value, ensure_ascii=False, indent=2)
            with patch.object(serialize.json, "dumps", wraps=json.dumps) as dump:
                self.assertEqual(serialize.pack_success(value), (expected, expected, False))
                dump.assert_called_once_with(value, ensure_ascii=False, indent=2)

    def test_does_not_cache_mutable_results(self):
        data = {"items": []}
        before = serialize.pack_success(data)
        data["items"].append("new")
        after = serialize.pack_success(data)
        self.assertNotEqual(before, after)
        self.assertEqual(json.loads(before[0]), {"items": []})
        self.assertEqual(json.loads(after[1]), data)

    def test_valid_text_is_not_reformatted_on_first_port(self):
        original = '  {"b":1,"a":"\\u6c49"}\n'
        self.assertEqual(serialize.pack_success(original),
                         (original, '{\n  "b": 1,\n  "a": "汉"\n}', False))

    def test_plain_and_empty_text(self):
        for text in ("", "  ", "broken {", "plain text"):
            self.assertEqual(serialize.pack_success(text), (text, "", False))

    def test_scalars_and_tuples(self):
        for value in (None, True, 3, 1.5, ("x", None), float("inf")):
            expected = json.dumps(value, indent=2)
            self.assertEqual(serialize.pack_success(value), (expected, expected, False))

    def test_invalid_native_container_still_raises(self):
        with self.assertRaises(TypeError):
            serialize.pack_success({"value": object()})
        recursive = []
        recursive.append(recursive)
        with self.assertRaises(ValueError):
            serialize.pack_success(recursive)

    def test_subclasses_keep_original_two_pass_behavior(self):
        class Dynamic(dict):
            def items(self):
                self["i"] += 1
                return super().items()
        first, second, failed = serialize.pack_success(Dynamic(i=0))
        self.assertEqual((json.loads(first)["i"], json.loads(second)["i"], failed), (1, 2, False))

    def test_nested_dynamic_values(self):
        class Dynamic(dict):
            def items(self):
                self["i"] += 1
                return super().items()

        for wrap in (lambda v: [{"nested": v}], lambda v: {"x": [(v,)]}):
            obj = Dynamic(i=0)
            first, second, failed = serialize.pack_success(wrap(obj))
            self.assertIn('"i": 1', first)
            self.assertIn('"i": 2', second)
            self.assertFalse(failed)

    def test_nested_dynamic_list(self):
        class Dynamic(list):
            def __iter__(self):
                self[0] += 1
                return super().__iter__()

        first, second, failed = serialize.pack_success({"x": [Dynamic([0])]})
        self.assertEqual(json.loads(first)["x"], [[1]])
        self.assertEqual(json.loads(second)["x"], [[2]])
        self.assertFalse(failed)

    def test_error_contract(self):
        self.assertEqual(serialize.pack_error(ValueError("bad input")),
                         ("ValueError: bad input", "", True))
