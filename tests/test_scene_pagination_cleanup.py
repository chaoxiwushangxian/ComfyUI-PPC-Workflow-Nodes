import unittest

import torch

from yunlu_nodes.scene_pagination_cleanup import PPCScenePaginationCleanup


class ScenePaginationTest(unittest.TestCase):
    def image(self, rows=(578,), count=7):
        canvas = torch.full((1, 600, 435, 3), 0.35)
        for y in rows:
            for i in range(count):
                x = 217 + 15 * (i - count // 2)
                canvas[:, y-3:y+4, x-3:x+4] = 0.85
        return canvas

    def test_confirmed_row_and_repeat(self):
        node = PPCScenePaginationCleanup()
        src = self.image()
        clean, count = node.clean(src, "ordinary_scene", True)
        self.assertEqual(count, 7)
        self.assertEqual(float(src.max()), float(torch.tensor(.85)))
        self.assertTrue(torch.allclose(clean, torch.full_like(clean, .35)))
        same, count = node.clean(clean, "ordinary_scene", True)
        self.assertIs(same, clean)
        self.assertEqual(count, 0)

    def test_geometry_and_provenance_guards(self):
        node = PPCScenePaginationCleanup()
        original = self.image()
        for source, role, confirmed in (
            (original, "ordinary_scene", False),
            (original, "authored_insert", True),
            (original, "first_frame", True),
            (original, "product", True),
            (original, "subject", True),
            (self.image(rows=(560, 580)), "ordinary_scene", True),
            (self.image(rows=(270,)), "ordinary_scene", True),
            (self.image(count=3), "ordinary_scene", True),
        ):
            with self.subTest(role=role, confirmed=confirmed):
                result, count = node.clean(source, role, confirmed)
                self.assertIs(result, source)
                self.assertEqual(count, 0)
