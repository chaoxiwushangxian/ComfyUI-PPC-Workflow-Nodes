import math
import unittest

from yunlu_nodes.window_math import (
    NODE_CLASS_MAPPINGS, PPCWindowHoldBounds, PPCWindowBedBounds, PPCWindowCropBounds,
)


class WindowBoundsTest(unittest.TestCase):
    def test_registered_ports(self):
        self.assertEqual(len(NODE_CLASS_MAPPINGS), 3)
        for name, cls in NODE_CLASS_MAPPINGS.items():
            self.assertEqual(name, cls.__name__)
            self.assertEqual(len(cls.RETURN_NAMES), len(cls.RETURN_TYPES))
            self.assertTrue(all(v[1]["forceInput"] for v in cls.INPUT_TYPES()["required"].values()))

    def test_hold_nearest_frame(self):
        hold = PPCWindowHoldBounds().measure
        self.assertEqual(hold(1.0625, 1.0625, 30, 0, 30), (True, 26))
        self.assertEqual(hold(0.001, 0.001, 30, 0, 30), (False, 0))

    def test_hold_room_and_offset(self):
        hold = PPCWindowHoldBounds().measure
        self.assertEqual(hold(2., 2., 49, 4, 52), (True, 48))
        self.assertEqual(hold(2., 2., 49, 5, 52), (False, 48))
        self.assertEqual(hold(2., 2., 48, 0, 52), (False, 48))

    def test_hold_measured_duration(self):
        hold = PPCWindowHoldBounds().measure
        self.assertFalse(hold(2., 2.001, 52, 0, 52)[0])
        self.assertTrue(hold(2., 2.00009, 52, 0, 52)[0])

    def test_crop(self):
        crop = PPCWindowCropBounds().measure
        self.assertEqual(crop(54, 6, 47), (True, 0.25, 48, 2.0))
        self.assertEqual(crop(54, 6, 48), (False, 0.25, 48, 2.0))

    def test_bed_offsets(self):
        self.assertEqual(PPCWindowBedBounds().measure(1., 2., 3., 4.),
                         (True, 1., 1. - .056, 2., 2. + .032))

    def test_bed_limits(self):
        bed = PPCWindowBedBounds().measure
        for args in [(.42, 1., 2., 3.), (1., 1.05, 2., 3.),
                     (1., 5.1, 6., 7.), (1., 2., 2.4, 3.), (1., 2., 3., 2.9999)]:
            self.assertFalse(bed(*args)[0])
        self.assertTrue(bed(1., 5., 6., 6.)[0])

    def test_invalid_numbers(self):
        for x in (False, math.inf, math.nan, "2", None):
            with self.assertRaises(ValueError):
                PPCWindowBedBounds().measure(1., x, 3., 4.)
            with self.assertRaises(ValueError):
                PPCWindowHoldBounds().measure(x, 2., 49, 0, 52)
            with self.assertRaises(ValueError):
                PPCWindowCropBounds().measure(x, 0, 24)
