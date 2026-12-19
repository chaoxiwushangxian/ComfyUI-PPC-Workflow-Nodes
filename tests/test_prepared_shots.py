import unittest
from unittest.mock import patch

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS
from ppc_workflow_nodes import prepared_shots as ps


class TestPreparedShots(unittest.TestCase):
    def setUp(self):
        self.prepare = NODE_CLASS_MAPPINGS["PPCPrepareShotTexts"]().run
        self.read = NODE_CLASS_MAPPINGS["PPCReadShotText"]().run
        self.args = dict(source="{}", context="{}", message="invalid sections", plan="p1")

    def test_original_plan_and_order(self):
        def row(index, src, ctx, plans, msg):
            self.assertEqual(plans, ("p1",) * 9)
            return str(index), src, False
        with patch.object(ps, "_row", side_effect=row) as op:
            bank, = self.prepare(3, **self.args)
            for i in (2, 0, 1, 0):
                self.assertEqual(self.read(bank, i), (str(i), "{}", False))
            self.assertEqual(op.call_count, 3)

    def test_phase_order(self):
        options = {"phase_" + str(i): "p" + str(i) for i in range(2, 10)}
        with patch.object(ps, "_row", return_value=("a", "b", False)) as op:
            self.prepare(1, **self.args, **options)
            self.assertEqual(op.call_args.args[3], tuple("p" + str(i) for i in range(1, 10)))
        with self.assertRaises(ValueError):
            self.prepare(1, **self.args, phase_2="x")

    def test_index_and_count(self):
        for value in (-1, 0, True, 1.0):
            with self.assertRaises(ValueError):
                self.prepare(value, **self.args)
        with patch.object(ps, "_row", return_value=("a", "b", False)):
            bank, = self.prepare(2, **self.args)
            for value in (-1, 2, True, 1.0):
                with self.assertRaises(ValueError):
                    self.read(bank, value)

    def test_block_signal(self):
        with patch.object(ps, "_row", return_value=("a", "b", True)) as op:
            bank, = self.prepare(3, **self.args)
            self.assertEqual(self.read(bank, 0), ("a", "b", True))
            self.assertEqual(op.call_count, 1)

    def test_no_duration_ceiling(self):
        with patch.object(ps, "_row", side_effect=lambda i, *a: (str(i), "", False)):
            bank, = self.prepare(200, **self.args)
            self.assertEqual(len(bank.rows), 120)
            self.assertEqual(self.read(bank, 199)[0], "199")

    def test_failure_stays_at_original_index(self):
        def row(index, *args):
            if index == 1:
                raise ValueError("invalid sections")
            return "a", "b", False
        with patch.object(ps, "_row", side_effect=row):
            bank, = self.prepare(4, **self.args)
            self.assertEqual(self.read(bank, 0), ("a", "b", False))
            with self.assertRaisesRegex(ValueError, "invalid sections"):
                self.read(bank, 1)

    def test_native_block(self):
        with patch.object(ps.FIXED_TEXT_CLASS_MAPPINGS["PPCFixed798241"], "run",
                          return_value=("blocked", "", True)):
            bank, = self.prepare(2, **self.args)
            self.assertEqual(self.read(bank, 0)[1:], ("blocked", True))

    def test_native_section_guard(self):
        with patch.object(ps.FIXED_TEXT_CLASS_MAPPINGS["PPCFixed798241"], "run",
                          return_value=("{}", "", False)), patch.object(
                ps.PPCShotOpening, "run", return_value=("AssertionError: shot_start_sections",)):
            bank, = self.prepare(1, **self.args)
            with self.assertRaisesRegex(ValueError, "invalid sections"):
                self.read(bank, 0)
