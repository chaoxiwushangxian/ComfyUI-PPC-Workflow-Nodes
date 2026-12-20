"""Synthetic conditional selection. No workflow or media required."""
import itertools
import unittest

from yunlu_nodes.ordered_choice import PPCOrderedChoice


class OrderedChoiceTests(unittest.TestCase):
    def test_order(self):
        op = PPCOrderedChoice()
        for length in range(2, 10):
            for bits in itertools.product("01", repeat=length):
                pattern = "".join(bits)
                for winner in range(length + 1):
                    args = {}
                    for i, bit in enumerate(bits, 1):
                        if i > 1:
                            self.assertEqual(op.check_lazy_status(pattern, **args), ["flag" + str(i)])
                        args["flag" + str(i)] = (bit == "1") == (winner == i)
                        if winner == i:
                            break
                    key = "pick" + str(winner) if winner else "fallback"
                    self.assertEqual(op.check_lazy_status(pattern, **args), [key])
                    args[key] = object()
                    self.assertEqual(op.check_lazy_status(pattern, **args), [])
                    self.assertIs(op.select(pattern, **args)[0], args[key])

    def test_false_values_are_not_missing(self):
        op = PPCOrderedChoice()
        for val in (False, 0, "", [], {}):
            self.assertEqual(op.check_lazy_status("01", flag1=False, pick1=val), [])
            self.assertIs(op.select("01", flag1=False, pick1=val)[0], val)

    def test_incomplete(self):
        op = PPCOrderedChoice()
        for pattern in ("", "1", "12", None, "1" * 10):
            with self.assertRaises(ValueError):
                op.select(pattern, flag1=True, pick1=True)
        with self.assertRaises(ValueError):
            op.select("11", flag1=False, fallback=True)
