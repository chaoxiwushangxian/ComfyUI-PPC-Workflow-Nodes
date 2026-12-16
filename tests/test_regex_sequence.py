import json
import re
import unittest

from yunlu_nodes.regex_sequence import PPCRegexSequence


def rule(pattern, replacement, **overrides):
    data = dict(regex_pattern=pattern, replace=replacement, count=0,
                case_insensitive=False, multiline=False, dotall=False)
    return dict(data, **overrides)


class TestSequence(unittest.TestCase):
    def run_rules(self, text, *rules):
        return PPCRegexSequence().apply(text, json.dumps(rules))

    def test_order_and_count(self):
        self.assertEqual(self.run_rules("aaa", rule("a", "b", count=2),
                                        rule("bb", "x")), ("xa",))

    def test_capture_and_flags(self):
        text = "A1\na2\nEND"
        self.assertEqual(self.run_rules(text, rule(r"^a(\d)", r"[\1]",
                         multiline=True, case_insensitive=True),
                         rule(r"2.+END", "二", dotall=True)), ("[1]\n[二",))

    def test_blank_and_unchanged(self):
        self.assertEqual(self.run_rules("", rule("^$", "✓")), ("✓",))
        self.assertEqual(self.run_rules("a\r\nb", rule("X", "x")), ("a\r\nb",))

    def test_bad_rules(self):
        r = rule("x", "")
        for data in ([], [r] * 17, [dict(r, count=True)], [dict(r, count=-1)],
                     [dict(r, count=101)], [dict(r, dotall=0)], [dict(r, extra=1)],
                     [dict(r, replace=0)], [{}], ["x"], [{}] * 2):
            with self.assertRaises(ValueError):
                self.run_rules("x", *data)
        for raw in ('[{"count":1,"count":2}]', " " * 65537, "{}", "oops"):
            with self.assertRaises(ValueError):
                PPCRegexSequence().apply("x", raw)

    def test_errors_propagate(self):
        with self.assertRaises(re.error):
            self.run_rules("a", rule("a", "b"), rule("(", "x"))
