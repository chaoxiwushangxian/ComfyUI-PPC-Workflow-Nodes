"""Generated geometric fixtures only."""
import unittest
from unittest import mock

import cv2
import numpy as np
import torch

from yunlu_nodes import still_detail_margin as margin


def scene():
    image = np.full((1216, 672, 3), 210, np.uint8)
    cv2.rectangle(image, (240, 500), (430, 730), (145, 180, 170), -1)
    return image


class DetailTests(unittest.TestCase):
    def setUp(self):
        self.node = margin.PPCStillDetailMargin()

    def test_registered(self):
        self.assertIs(margin.NODE_CLASS_MAPPINGS["PPCStillDetailMargin"], type(self.node))
        self.assertEqual(self.node.RETURN_TYPES, ("BOOLEAN", "BOOLEAN"))
        ports = self.node.INPUT_TYPES()
        self.assertTrue(ports["required"]["guide"][1]["lazy"])
        self.assertIs(ports["optional"]["inspect_margin"][1]["default"], False)

    def test_strict_and_lazy(self):
        self.assertEqual(self.node.check_lazy_status(True, None, True), ["guide"])
        self.assertEqual(self.node.check_lazy_status(True, object(), True), [])
        with mock.patch.object(margin, "_room_for_detail", side_effect=AssertionError):
            for value in (None, False, 0, 1, "true", [], {}):
                self.assertEqual(self.node.check_lazy_status(True, None, value), [])
                self.assertEqual(self.node.check_lazy_status(value, None, True), [])
                self.assertEqual(self.node.choose(True, None, value), (True, False))
                self.assertEqual(self.node.choose(value, None, True), (False, False))
            self.assertEqual(self.node.choose(True), (True, False))
            self.assertEqual(self.node.choose(False), (False, False))

    def test_tensor_and_input_unchanged(self):
        guide = torch.from_numpy(scene()).unsqueeze(0).float() / 255
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            image = guide.to(dtype)
            old = image.clone()
            self.assertEqual(self.node.choose(True, image, True), (False, False))
            self.assertTrue(torch.equal(image, old))
        with mock.patch.object(margin, "_room_for_detail", side_effect=cv2.error()):
            self.assertEqual(self.node.choose(True, guide, True), (True, True))

    def test_invalid_input_keeps_margin(self):
        guide = torch.from_numpy(scene()).unsqueeze(0).float() / 255
        for item in (None, guide[0], guide[:, :-1], guide.byte(),
                     guide.expand(2, -1, -1, -1), guide[:, :, :, 0:1]):
            self.assertEqual(self.node.choose(True, item, True), (True, True))
        for value in (float("inf"), float("nan"), -1., 1.5):
            guide[0, 0, 0, 0] = value
            self.assertEqual(self.node.choose(True, guide, True), (True, True))

    def test_sides_and_empty(self):
        self.assertFalse(margin._room_for_detail(np.zeros_like(scene())))
        self.assertTrue(margin._room_for_detail(scene()))
        for p in ((85, 710), (600, 600), (330, 140), (330, 1075)):
            img = scene()
            cv2.circle(img, p, 14, (50, 125, 180), -1)
            self.assertFalse(margin._room_for_detail(img))

    def test_faint_contours(self):
        for width in (1, 7, 20):
            for start, end in (((72, 551), (72, 604)), ((316, 110), (363, 110)),
                               ((41, 400), (90, 449)), ((598, 753), (647, 704))):
                for color in ((207, 207, 207), (207, 211, 210)):
                    img = scene()
                    cv2.line(img, start, end, color, width)
                    self.assertFalse(margin._room_for_detail(img), (width, start, color))

    def test_one_level_table_and_intrusion(self):
        img = scene()
        img[755:] = 168
        self.assertTrue(margin._room_for_detail(img))
        cv2.rectangle(img, (30, 742), (99, 766), (88, 88, 88), -1)
        self.assertFalse(margin._room_for_detail(img))
        img = scene()
        img[750:760] = 80
        self.assertFalse(margin._room_for_detail(img))

    def assert_margin(self, guide, extent, note):
        # Measure the remaining gap against the actual source bounds of
        # the attachment, including line thickness, on either mirror.
        wide, full = self.node.choose(True, guide, True)
        self.assertIs(wide, True, note)
        self.assertIs(type(full), bool)
        left, top = (0, 0) if full else (32, 58)
        self.assertGreaterEqual(extent[0] - left, 6, note)
        self.assertGreaterEqual(extent[1] - top, 6, note)

    def test_soft_handle_both_sides(self):
        for sigma in (0, 3, 6, 7, 9, 12, 16):
            for level in (178, 186, 192):
                a = scene()
                cv2.rectangle(a, (45, 540), (250, 670), (level,) * 3, -1)
                cv2.rectangle(a, (79, 574), (239, 636), (210,) * 3, -1)
                if sigma:
                    a = cv2.GaussianBlur(a, (0, 0), sigma)
                for img in (a, a[:, ::-1].copy()):
                    guide = torch.from_numpy(img).float()[None] / 255
                    self.assert_margin(guide, (45, 540), (level, sigma))

    def test_soft_edges_across_all_four_cuts(self):
        for x, y in ((80, 598), (592, 640), (328, 144), (312, 1072)):
            frame = scene()
            cv2.circle(frame, (x, y), 30, (210, 210, 192), -1)
            self.assertFalse(margin._room_for_detail(cv2.GaussianBlur(frame, (0, 0), 9)))

    def test_connected_soft_fixtures(self):
        for start, end in (((30, 600), (245, 600)), ((330, 75), (330, 510)),
                           ((30, 552), (245, 665)), ((370, 65), (295, 518))):
            for sigma in (0, 3, 4, 5, 6):
                f = scene()
                cv2.line(f, start, end, (188,) * 3, 3)
                if sigma:
                    f = cv2.GaussianBlur(f, (0, 0), sigma)
                for img in (f, cv2.flip(f, -1)):
                    g = torch.from_numpy(img).float()[None] / 255
                    self.assert_margin(g, (start[0]-2, start[1]-2), (start, sigma))

    def test_soft_contours_parallel_and_slanted(self):
        for start, end in (((2, 522), (158, 678)), ((80, 490), (80, 710)),
                           ((52, 494), (108, 706)), ((25, 505), (135, 695))):
            for width in (3, 5):
                f = scene()
                cv2.line(f, start, end, (188,) * 3, width)
                f = cv2.GaussianBlur(f, (0, 0), 6)
                for img in (f, cv2.flip(f, -1)):
                    self.assertFalse(margin._room_for_detail(img), (start, width))

    def test_isoluminant_accessories(self):
        for rgb in ((188, 221, 210), (210, 206, 231), (225, 202, 210)):
            for start, end in (((30, 600), (245, 600)), ((330, 75), (330, 510))):
                f = scene()
                cv2.line(f, start, end, rgb, 3)
                for img in (f, cv2.GaussianBlur(f, (0, 0), 4)):
                    for view in (img, cv2.flip(img, -1)):
                        g = torch.from_numpy(view).float()[None] / 255
                        self.assert_margin(g, (start[0]-2, start[1]-2), (rgb, start))

    def test_uncertain_table_edge(self):
        for edge in (598, 600, 606, 608, 610, 612, 620):
            img = scene()
            img[edge:] = 180
            cv2.rectangle(img, (240, 500), (430, 730), (145, 180, 170), -1)
            self.assertTrue(margin._room_for_detail(img))
            cv2.line(img, (30, 600), (245, 600), (188,) * 3, 3)
            for a in (img, cv2.GaussianBlur(img, (0, 0), 4)):
                for view in (a, cv2.flip(a, 1)):
                    self.assertFalse(margin._room_for_detail(view), edge)

    def test_faint_table_near_an_accessory(self):
        for shade in (196, 197, 198, 204, 214):
            for edge in (606, 608):
                img = scene()
                img[edge:] = shade
                cv2.rectangle(img, (240, 500), (430, 730), (145, 180, 170), -1)
                cv2.line(img, (30, 600), (245, 600), (188,) * 3, 3)
                for f in (img, cv2.GaussianBlur(img, (0, 0), 4)):
                    for view in (f, cv2.flip(f, 1)):
                        guide = torch.from_numpy(view).float()[None] / 255
                        self.assertEqual(self.node.choose(True, guide, True), (True, True), (shade, edge))

    def test_unpaired_step_is_not_a_table(self):
        for a, b in ((197, 210), (180, 240), (210, 192)):
            f = scene()
            f[752:, :160] = a
            f[752:, -160:] = b
            self.assertTrue(margin._unclear_boundary(f))

    def test_disguised_tabletop_attachment(self):
        cases = [(160, edge, 188, 1, 0) for edge in range(601, 605)]
        cases.append((160, 601, 194, 2, 0))
        cases.extend((shade, edge, 188, 3, 4)
                     for shade in (180, 188) for edge in (601, 602, 603))
        for shade, edge, level, width, sigma in cases:
            f = scene()
            f[edge:] = shade
            cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
            mask = np.zeros(f.shape[:2], dtype=np.uint8)
            cv2.line(mask, (30, 600), (245, 600), 255, width)
            if sigma:
                mask = cv2.GaussianBlur(mask, (0, 0), sigma)
            a = np.rint(f + (level - f.astype(np.float32)) * (mask[..., None] / 255))
            for view in (a, a[:, ::-1]):
                guide = torch.from_numpy(view.copy()).float()[None] / 255
                self.assertEqual(self.node.choose(True, guide, True), (True, True), (shade, edge))

    def test_uneven_sampling_of_same_soft_transition(self):
        f = scene()
        edge = np.arange(len(f))[:, None] - 754
        outer = (160 + 60 * np.clip((edge + 1) / 3, 0, 1)).astype(np.uint8)
        inner = ((outer.astype(np.int16) + np.roll(outer, -1, axis=0)) // 2).astype(np.uint8)
        f[:, :96] = outer[:, None]
        f[:, -96:] = outer[:, None]
        # A gradual subpixel slope, with a little texture in the flanks.
        fraction = np.clip((np.arange(96) - 15) / 54, 0, 1)[None, :, None]
        f[:, :96] = (1 - fraction) * outer[:, None] + fraction * inner[:, None]
        f[:, :96:2] += 2
        self.assertTrue(margin._same_seam(f, 754))

    def test_joint_soft_edge(self):
        cases = [(1, 160, 188, 601, .8), (1, 160, 188, 601, 1),
                 (1, 160, 188, 602, 1), (2, 160, 194, 602, 1.5),
                 (3, 180, 188, 601, 1.5)]
        for width, shade, level, edge, sigma in cases:
            f = scene()
            f[edge:] = shade
            cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
            cv2.line(f, (30, 600), (245, 600), (level,) * 3, width)
            for a in (f, cv2.GaussianBlur(f, (0, 0), sigma)):
                for view in (a, cv2.flip(a, 1)):
                    guide = torch.from_numpy(view).float()[None] / 255
                    self.assertEqual(self.node.choose(True, guide, True), (True, True), (edge, sigma))

    def test_soft_detail_against_textured_edge(self):
        for edge, sigma in [(601, 1.5), (603, 1.5), (604, 1.5), (602, 2), (604, 2)]:
            f = scene()
            f[edge:] = 160
            cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
            cv2.line(f, (30, 600), (245, 600), (188,) * 3, 1)
            blurred = cv2.GaussianBlur(f, (0, 0), sigma)
            h, w = blurred.shape[:2]
            for texture in (((np.arange(w) % 2 == 0) * 2).astype(np.uint8)[None, :, None],
                            np.random.default_rng(5).integers(0, 4, (h, w, 1), dtype=np.uint8),
                            (np.arange(w) // 24).astype(np.uint8)[None, :, None]):
                a = blurred + texture
                for view in (a, cv2.flip(a, 1)):
                    guide = torch.from_numpy(view).float()[None] / 255
                    self.assertEqual(self.node.choose(True, guide, True), (True, True), (edge, sigma))

    def test_edge_attachment_and_unobstructed_seam(self):
        for edge, sigma in [(601, 1.5), (603, 1.5), (604, 1.5), (602, 2), (604, 2)]:
            for wire in (False, True):
                f = scene()
                f[edge:] = 160
                cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
                if wire:
                    cv2.line(f, (5, 600), (245, 600), (188,) * 3, 1)
                blurred = cv2.GaussianBlur(f, (0, 0), sigma)
                h, w = blurred.shape[:2]
                for texture in (((np.arange(w) % 2 == 0) * 2).astype(np.uint8)[None, :, None],
                                np.random.default_rng(5).integers(0, 4, (h, w, 1), dtype=np.uint8),
                                (np.arange(w) // 24).astype(np.uint8)[None, :, None]):
                    a = blurred + texture
                    for view in (a, cv2.flip(a, 1)):
                        guide = torch.from_numpy(view).float()[None] / 255
                        self.assertEqual(self.node.choose(True, guide, True), (wire, wire), (edge, sigma))

    def test_wide_when_only_trimmed_space_is_clear(self):
        for side in (0, 1):
            image = scene()
            cv2.rectangle(image, (58, 560), (250, 644), (100, 120, 160), -1)
            guide = torch.from_numpy(cv2.flip(image, 1) if side else image).float()[None] / 255
            self.assertEqual(self.node.choose(True, guide, True), (True, False))

    def test_full_preserves_connected_ends_in_both_axes(self):
        for point in [(0, 610), (5, 610), (660, 610), (320, 3), (320, 1202)]:
            image = scene()
            cv2.line(image, point, (320, 610), (185, 219, 207), 3)
            for f in (image, cv2.GaussianBlur(image, (0, 0), 4)):
                self.assertEqual(self.node.choose(True, torch.from_numpy(f).float()[None] / 255,
                                                  True), (True, True))

    def test_no_ambiguous_return_type(self):
        self.assertEqual(self.node.RETURN_NAMES, ("keep_wide", "keep_full"))
        for frame in [scene(), np.zeros_like(scene())]:
            values = self.node.choose(True, torch.from_numpy(frame).float()[None] / 255, True)
            self.assertTrue(all(type(value) is bool for value in values))
            self.assertFalse(values[1] and not values[0])

    def test_symmetric_attachments_and_uneven_lighting(self):
        for edge, sigma in [(601, 1.5), (603, 1.5), (604, 1.5), (602, 2), (604, 2)]:
            for uneven in (False, True):
                for attach in (False, True):
                    f = scene()
                    f[edge:] = 160
                    if uneven:
                        f[edge:] += (np.arange(672) // 120).astype(np.uint8)[None, :, None]
                    cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
                    if attach:
                        cv2.line(f, (5, 600), (245, 600), (188,) * 3, 1)
                        if not uneven:
                            cv2.line(f, (666, 600), (426, 600), (188,) * 3, 1)
                    b = cv2.GaussianBlur(f, (0, 0), sigma)
                    h, w = b.shape[:2]
                    for noise in (((np.arange(w) % 2 == 0) * 2).astype(np.uint8)[None, :, None],
                                  np.random.default_rng(5).integers(0, 4, (h, w, 1), dtype=np.uint8),
                                  (np.arange(w) // 24).astype(np.uint8)[None, :, None]):
                        view = b + noise
                        for image in (view, cv2.flip(view, 1)):
                            guide = torch.from_numpy(image).float()[None] / 255
                            self.assertEqual(self.node.choose(True, guide, True),
                                             (attach, attach), (edge, sigma, uneven))

    def test_flat_seam_without_visible_endpoints(self):
        # An accessory may extend out of frame, even on both sides.
        # Exercise the same seam gate over an interval, not a single gap.
        for edge, sigma in [(601, 1.5), (603, 1.5), (604, 1.5), (602, 2), (604, 2)]:
            for start in [0, 1, 2, 3, 18, 24]:
                f = scene()
                f[edge:] = 160
                cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
                cv2.line(f, (start, 600), (245, 600), (188,) * 3, 1)
                cv2.line(f, (671 - start, 600), (426, 600), (188,) * 3, 1)
                b = cv2.GaussianBlur(f, (0, 0), sigma)
                b[:, ::2] += 2
                self.assertTrue(margin._unclear_boundary(b), (edge, sigma, start))

    def test_lighting_slope_on_flat_seam(self):
        ramp = np.clip((np.arange(1216) - 550) // 6, 0, 16).astype(np.uint8)
        for edge in range(600, 606):
            for attach in (True, False):
                f = scene()
                f[edge:] = 160
                cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
                if attach:
                    cv2.line(f, (1, 600), (245, 600), (188,) * 3, 1)
                    cv2.line(f, (670, 600), (426, 600), (188,) * 3, 1)
                blurred = cv2.GaussianBlur(f, (0, 0), 1.5)
                blurred[:, ::2] += 2
                for light in (ramp, 16 - ramp):
                    frame = blurred + light[:, None, None]
                    self.assertEqual(self.node.choose(True, torch.from_numpy(frame).float()[None] / 255,
                                                      True), (attach, attach))

    def test_light_change_between_two_surfaces(self):
        for edge, sigma in [(601, 1.5), (603, 1.5), (604, 1.5), (602, 2), (604, 2)]:
            frame = scene()
            frame[edge:] = 160
            cv2.rectangle(frame, (240, 500), (430, 730), (145, 180, 170), -1)
            for start, end in [(1, 245), (670, 426)]:
                cv2.line(frame, (start, 600), (end, 600), (188,) * 3, 1)
            blurred = cv2.GaussianBlur(frame, (0, 0), sigma)
            blurred[:, ::2] += 2
            for origin in (594, 600, 603, 608, 620):
                light = np.clip((np.arange(1216) - origin) // 6, 0, 16).astype(np.uint8)
                image = blurred + light[:, None, None]
                self.assertEqual(self.node.choose(True, torch.from_numpy(image).float()[None] / 255,
                                                  True), (True, True))

    def test_lateral_wire_under_curved_lighting(self):
        for kind in ('roll', 'spot'):
            t = np.arange(1216, dtype=np.float32) - 605
            lamp = (8 * np.tanh((t + 5) / 19) if kind == 'roll' else
                    12 * np.exp(-((t - 1) / 20) ** 2))
            for has_wire in (True, False):
                f = scene()
                f[605:] = 160
                cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
                if has_wire:
                    cv2.line(f, (1, 600), (245, 600), (188,) * 3, 1)
                    cv2.line(f, (670, 600), (426, 600), (188,) * 3, 1)
                img = cv2.GaussianBlur(f, (0, 0), 1.85)
                img[:, ::2] += 2
                guide = img.astype(np.int16) + np.rint(lamp).astype(np.int16)[:, None, None]
                choice = self.node.choose(True, torch.from_numpy(guide).float()[None] / 255, True)
                if has_wire:
                    self.assertEqual(choice, (True, True))
                elif kind == 'roll':
                    self.assertEqual(choice, (False, False))

    def test_table_height_mismatch(self):
        for shift in (1, 2, 3, 4):
            for edge, sigma in ((601, 1.5), (604, 2)):
                x = np.arange(672)
                boundary = edge + np.rint(shift * x / 671)
                for mode in (0, 1, 2):
                    image = scene()
                    image[:] = np.where(np.arange(1216)[:, None] < boundary, 210, 160 + x // 120)[..., None]
                    cv2.rectangle(image, (240, 500), (430, 730), (145, 180, 170), -1)
                    if mode:
                        cv2.line(image, (1, 600), (245, 600), (188,) * 3, 1)
                    if mode == 2:
                        cv2.line(image, (670, 600 + shift), (426, 600 + shift), (188,) * 3, 1)
                    f = cv2.GaussianBlur(image, (0, 0), sigma)
                    f[:, ::2] += 2
                    for frame in (f, cv2.flip(f, 1)):
                        result = self.node.choose(True, torch.from_numpy(frame).float()[None] / 255, True)
                        if mode:
                            self.assertEqual(result, (True, True))
                        elif shift <= 3:
                            self.assertEqual(result, (False, False))

    def test_local_slope_when_opposite_end_differs(self):
        x = np.arange(672)
        for shift in (2, 3, 4):
            image = scene()
            mask = np.arange(1216)[:, None] >= 601 + np.rint(shift * x / 671)
            image[:] = np.where(mask, 160 + x // 120, 210)[..., None]
            cv2.rectangle(image, (240, 500), (430, 730), (145, 180, 170), -1)
            cv2.line(image, (1, 600), (245, 600), (188,) * 3, 1)
            smoothed = cv2.GaussianBlur(image, (0, 0), 1.25)
            smoothed += np.minimum(x // 34, 12).astype(np.uint8)[None, :, None]
            for view in (smoothed, cv2.flip(smoothed, 1)):
                guide = torch.from_numpy(view).float()[None] / 255
                self.assertEqual(self.node.choose(True, guide, True), (True, True))

    def test_reflected_lines_across_seam(self):
        for sigma in (1.5, 2):
            for offset in range(5):
                image = scene()
                edge = 601 + offset
                image[edge:] = 160
                cv2.rectangle(image, (240, 500), (430, 730), (145, 180, 170), -1)
                for attach in (False, True):
                    if attach:
                        for y in (edge-offset-1, edge+offset):
                            cv2.line(image, (1,y), (245,y), (185,)*3, 1)
                            cv2.line(image, (670,y), (426,y), (185,)*3, 1)
                    view = cv2.GaussianBlur(image, (0,0), sigma)
                    view[:,::2] += 2
                    self.assertEqual(self.node.choose(True, torch.from_numpy(view).float()[None]/255, True),
                                     (attach, attach))

    def test_reference_veto(self):
        guide = torch.from_numpy(scene()).float()[None] / 255
        original = guide.clone()
        self.assertTrue(self.node.INPUT_TYPES()["optional"]["reference"][1]["lazy"])
        self.assertEqual(self.node.check_lazy_status(True, None, True, None), ["guide", "reference"])
        self.assertEqual(self.node.check_lazy_status(False, None, True, None), [])
        self.assertEqual(self.node.choose(True, guide, True, original), (False, False))
        for bad in (None, False, torch.zeros_like(guide), guide.repeat(2, 1, 1, 1),
                    guide[:, :40], guide * float("nan"), guide * 3):
            self.assertEqual(self.node.choose(True, guide, True, bad), (True, True))
        for p in [(0, 550), (671, 550), (340, 0), (340, 1215)]:
            f = scene()
            cv2.line(f, p, (320, 560), (165, 200, 210), 1)
            self.assertEqual(self.node.choose(True, guide, True, torch.from_numpy(f).float()[None]/255),
                             (True, True))
        with mock.patch.object(margin, "_source_room", side_effect=AssertionError):
            for bad in (None, 1, False, "True"):
                self.assertEqual(self.node.choose(True, guide, bad, original), (True, False))
                self.assertEqual(self.node.choose(bad, guide, True, original), (False, False))
        self.assertTrue(torch.equal(original, guide))

    def test_different_focus(self):
        ref = torch.from_numpy(scene()).float()[None] / 255
        for sigma in (1.5, 2):
            for edge in range(601, 606):
                img = scene()
                img[edge:] = 160
                cv2.rectangle(img, (240, 500), (430, 730), (145, 180, 170), -1)
                for y in (600, 2*edge-601):
                    cv2.line(img, (1, y), (245, y), (185,)*3, 1)
                    cv2.line(img, (670, y), (426, y), (185,)*3, 1)
                frame = cv2.GaussianBlur(img, (0, 0), sigma)
                frame[:, ::2] += 2
                for blur in (1.5, 2.5):
                    f = frame.copy()
                    f[:, 128:-128] = cv2.GaussianBlur(frame[:, 128:-128], (0, 0), blur)
                    self.assertEqual(self.node.choose(True, torch.from_numpy(f).float()[None]/255, True, ref),
                                     (True, True))

    def test_chromatic_detail_with_clean_reference(self):
        photo = torch.from_numpy(scene()).float()[None] / 255
        for shade in ((0,25,25), (25,0,25), (25,25,0), (0,15,0), (30,0,0)):
            for edge, sigma in ((601, 2), (603, 1), (604, 1.5)):
                src = scene()
                src[edge:] = 160
                cv2.rectangle(src, (240,500), (430,730), (145,180,170), -1)
                for y, rgb in ((600, tuple(210-k for k in shade)),
                               (2*edge-601, tuple(160+k for k in shade))):
                    cv2.line(src, (1,y), (245,y), rgb, 1)
                    cv2.line(src, (426,y), (670,y), rgb, 1)
                frame = cv2.GaussianBlur(src, (0,0), sigma)
                frame[:,::2] += 2
                guide = torch.from_numpy(frame).float()[None]/255
                self.assertEqual(self.node.choose(True, guide, True, photo), (True,True))
                self.assertEqual(self.node.choose(True, guide, True), (True,True))
                self.assertEqual(self.node.choose(True, guide, False, photo), (True,False))

    def test_chroma_sign_change_and_cut(self):
        photo = torch.from_numpy(scene()).float()[None]/255
        for rgb in ((160,160,160), (160,172,180)):
            for start in (1, 70, 76):
                for strength in (12, 28):
                    f = scene()
                    f[603:] = rgb
                    cv2.rectangle(f, (240,500), (430,730), (145,180,170), -1)
                    for j in range(start,246):
                        s = strength if start > 1 else round(strength*np.clip((j-40)/64, -1, 1))
                        f[600, [j,671-j]] = (210,210-s,210-s)
                        f[605, [j,671-j]] = (rgb[0],rgb[1]+s,rgb[2]+s)
                    guide = cv2.GaussianBlur(f, (0,0), 1.5)
                    guide[:,::2] += 2
                    x = torch.from_numpy(guide).float()[None]/255
                    self.assertEqual(self.node.choose(True, x, True, photo), (True,True))
                    self.assertEqual(self.node.choose(False, x, True, photo), (False,False))


    def test_neutral_detail_at_trim(self):
        reference = torch.from_numpy(scene()).float()[None]/255
        for edge, sigma in ((603,1.5),(605,2)):
            for start in (1,64,70,74,76):
                img = scene()
                img[edge:] = 160
                cv2.rectangle(img, (240,500), (430,730), (145,180,170), -1)
                for y, tone in ((600,190), (2*edge-601,180)):
                    cv2.line(img, (start,y), (245,y), (tone,)*3, 1)
                    cv2.line(img, (671-start,y), (426,y), (tone,)*3, 1)
                frame = cv2.GaussianBlur(img, (0,0), sigma)
                frame[:, ::2] += 2
                guide = torch.from_numpy(frame).float()[None]/255
                self.assertEqual(self.node.choose(True, guide, True, reference), (True, True))

    def test_shared_exposure_is_not_an_accessory(self):
        photo = torch.from_numpy(scene()).float()[None] / 255
        t = np.arange(1216, dtype=np.float32) - 605
        for lamp in (11*np.sin((t+3)/28), 12*np.exp(-((t-1)/20)**2)):
            for attach in (False, True):
                f = scene()
                f[605:] = 160
                cv2.rectangle(f, (240,500), (430,730), (145,180,170), -1)
                if attach:
                    cv2.line(f, (1,600), (245,600), (188,)*3, 1)
                    cv2.line(f, (670,600), (426,600), (188,)*3, 1)
                img = cv2.GaussianBlur(f, (0,0), 1.85)
                img[:, ::2] += 2
                raw = img.astype(np.int16) + np.rint(lamp).astype(np.int16)[:, None, None]
                guide = torch.from_numpy(raw).float()[None] / 255
                copy = guide.clone()
                self.assertEqual(self.node.choose(True, guide, True, photo), (attach, attach))
                self.assertTrue(torch.equal(guide, copy))

    def test_exposure_must_be_common(self):
        img = scene()
        img[605:] = 160
        cv2.rectangle(img, (240,500), (430,730), (145,180,170), -1)
        img = cv2.GaussianBlur(img, (0,0), 1.85)
        t = np.arange(1216, dtype=np.float32) - 605
        level = np.rint(11*np.sin((t+3)/28)).astype(np.int16)[:, None, None]
        frame = (img + level).astype(np.uint8)
        self.assertIsNotNone(margin._common_light(frame))
        for sl in (slice(0,110), slice(-110,None), slice(240,430)):
            local = img.copy()
            local[:, sl] = frame[:, sl]
            self.assertIsNone(margin._common_light(local))
        for y in (144,1072):
            local = frame.copy()
            local[y-2:y+3, 280:380] -= 5
            self.assertIsNone(margin._common_light(local))

    def test_reversed_neutral_detail(self):
        blank = torch.from_numpy(scene()).float()[None]/255
        for edge, sigma in ((603, 1.5), (605, 2)):
            for start in (64, 76):
                f = scene()
                f[edge:] = 160
                cv2.rectangle(f, (240,500), (430,730), (145,180,170), -1)
                j = np.arange(start, 246)
                s = np.rint(25*np.clip((j-83.5)/24, -1, 1)).astype(int)
                for x in (j, 671-j):
                    f[600, x] = (210-s)[:, None]
                    f[2*edge-601, x] = (160+s)[:, None]
                g = cv2.GaussianBlur(f, (0,0), sigma)
                g[:, ::2] += 2
                guide = torch.from_numpy(g).float()[None]/255
                self.assertEqual(self.node.choose(True, guide, True, blank), (True, True))
                self.assertEqual(self.node.choose(True, guide, True), (True, True))

    def test_both_contrast_directions(self):
        blank = torch.from_numpy(scene()).float()[None]/255
        for polarity in (-1, 1):
            for edge, sigma in ((603,1.5), (605,2)):
                for start in (64,76):
                    f = scene()
                    f[edge:] = 160
                    cv2.rectangle(f, (240,500), (430,730), (145,180,170), -1)
                    j = np.arange(start, 246)
                    s = np.rint(12*np.clip((j-83.5)/24, -1, 1)).astype(int)
                    for x in (j, 671-j):
                        f[600, x] = (210-s)[:, None]
                        f[2*edge-601, x] = (160 + polarity*s)[:, None]
                    g = cv2.GaussianBlur(f, (0,0), sigma)
                    g[:,::2] += 2
                    guide = torch.from_numpy(g).float()[None]/255
                    self.assertEqual(self.node.choose(True, guide, True, blank), (True, True))

    def test_broad_soft_handle(self):
        blank = torch.from_numpy(scene()).float()[None]/255
        for radius, sigma, depth in ((180,30,16), (190,24,24), (200,30,32)):
            mask = np.zeros((1216,672), np.uint8)
            cv2.ellipse(mask, (240,615), (radius,80), 0, 90,270,255,36)
            shade = np.rint(cv2.GaussianBlur(mask.astype(np.float32), (0,0), sigma)*depth/255)
            f = scene() - shade.astype(np.uint8)[:, :, None]
            cv2.rectangle(f, (240,500), (430,730), (145,180,170), -1)
            for img in (f, cv2.flip(f, 1)):
                x = torch.from_numpy(img).float()[None]/255
                self.assertEqual(self.node.choose(True, x, True, blank), (True, True))
                self.assertEqual(self.node.choose(True, x, False, blank), (True, False))

    def test_detail_against_background_ramp(self):
        blank = torch.from_numpy(scene()).float()[None]/255
        for sigma in (1.5, 2):
            for offset in (64, 76):
                f = scene()
                col = np.arange(f.shape[1])
                ramp = np.minimum(7, np.minimum(col, 671-col)//16)
                f[605:] = (160+ramp)[None, :, None]
                cv2.rectangle(f, (240,500), (430,730), (145,180,170), -1)
                j = np.arange(offset, 246)
                s = np.rint(20*np.clip((j-83.5)/24, -1, 1)).astype(int)
                for x in (j, 671-j):
                    f[600, x] = (210-s)[:, None]
                    f[609, x] = (160+ramp[x]-s)[:, None]
                g = cv2.GaussianBlur(f, (0,0), sigma)
                g[:, ::2] += 2
                self.assertEqual(self.node.choose(True, torch.from_numpy(g).float()[None]/255,
                                                  True, blank), (True, True))

    def test_soft_coloured_handle(self):
        empty = torch.from_numpy(scene()).float()[None]/255
        mask = np.zeros((1216, 672), np.uint8)
        cv2.ellipse(mask, (240, 615), (200, 80), 0, 90, 270, 255, 36)
        band = np.rint(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 30)*32/255).astype(np.uint8)
        for channel in range(3):
            for polarity in (-1, 1):
                f = scene()
                f[..., channel] = (f[..., channel].astype(np.int16) + polarity*band.astype(np.int16)).astype(np.uint8)
                cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
                for view in (f, cv2.flip(f, 1)):
                    guide = torch.from_numpy(view).float()[None]/255
                    keep = guide.clone()
                    self.assertEqual(self.node.choose(True, guide, True, empty), (True, True))
                    self.assertTrue(torch.equal(keep, guide))

    def test_colour_switch_on_handle(self):
        empty = torch.from_numpy(scene()).float()[None]/255
        m = np.zeros((1216, 672), np.uint8)
        cv2.ellipse(m, (240, 615), (200, 80), 0, 90, 270, 255, 36)
        f = scene()
        band = np.rint(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 24)*32/255).astype(np.uint8)
        for k, rows in enumerate((slice(None, 610), slice(610, 625), slice(625, None))):
            f[rows, :, k] -= band[rows]
        cv2.rectangle(f, (240, 500), (430, 730), (145, 180, 170), -1)
        guide = torch.from_numpy(f).float()[None]/255
        self.assertEqual(self.node.choose(True, guide, True, empty), (True, True))
        self.assertEqual(self.node.choose(True, empty, True, empty), (False, False))

    def test_unrelated_table_edge_cannot_hide_a_handle(self):
        blank = torch.from_numpy(scene()).float()[None]/255
        mask = np.zeros((1216, 672), np.uint8)
        cv2.ellipse(mask, (240, 615), (220, 80), 0, 90, 270, 255, 36)
        alpha = np.rint(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 30)*32/255).astype(np.uint8)
        for edge in (410, 800, 850, 900):
            empty = scene()
            empty[edge:] = 160
            cv2.rectangle(empty, (240, 500), (430, 730), (145, 180, 170), -1)
            ref = torch.from_numpy(empty).float()[None]/255
            self.assertEqual(self.node.choose(True, ref, True, blank), (False, False))
            for k in (None, 1):
                frame = empty.copy()
                if k is None:
                    frame -= alpha[..., None]
                else:
                    frame[..., k] -= alpha
                cv2.rectangle(frame, (240, 500), (430, 730), (145, 180, 170), -1)
                for view in (frame, cv2.flip(frame, 1)):
                    guide = torch.from_numpy(view).float()[None]/255
                    self.assertEqual(self.node.choose(True, guide, True, blank), (True, True))
                    self.assertEqual(self.node.choose(True, guide, True, ref), (True, True))

    def test_bilateral_shadow_with_added_loop(self):
        ref = torch.from_numpy(scene()).float()[None]/255
        for edge, radius, sigma, level in ((460,200,30,16),(480,220,24,24),(490,210,30,32)):
            mask = np.zeros((1216,672),np.uint8)
            cv2.ellipse(mask,(240,edge+108),(radius,32),0,90,270,255,36)
            alpha = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(0,0),sigma)*level/255).astype(np.uint8)
            falloff = np.exp(-.5*((np.arange(1216)-edge-80)/27)**2)
            for gradient in (0,8,11,19):
                blank = scene()
                blank[edge:] = 160
                blank -= np.rint(12*falloff).astype(np.uint8)[:,None,None]
                blank -= np.rint(falloff[:,None]*np.linspace(0,gradient,672)).astype(np.uint8)[:,:,None]
                for count in (0,1,2):
                    f = blank.copy()
                    if count:
                        f -= alpha[:,:,None]
                    if count==2:
                        f -= alpha[:,::-1,None]
                    cv2.rectangle(f,(240,500),(430,730),(145,180,170),-1)
                    for view in (f,cv2.flip(f,1)):
                        guide = torch.from_numpy(view).float()[None]/255
                        self.assertEqual(self.node.choose(True, guide, True, ref), (bool(count),bool(count)), (edge,radius,gradient,count))

    def test_wide_loop_crossing_horizontal_margin(self):
        ref = torch.from_numpy(scene()).float()[None]/255
        for radius, sigma, depth in ((144,24,16),(160,30,16),(174,36,16),(184,36,20)):
            mask = np.zeros((1216,672),np.uint8)
            cv2.rectangle(mask,(336-radius,60),(336+radius,530),255,-1)
            cv2.rectangle(mask,(394-radius,190),(278+radius,420),0,-1)
            alpha = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(0,0),sigma)*depth/255)
            for sign in (-1,1):
                f = (scene().astype(np.float32)+sign*alpha[...,None]).astype(np.uint8)
                cv2.rectangle(f,(240,500),(430,730),(145,180,170),-1)
                for view in (f,cv2.flip(f,0)):
                    guide = torch.from_numpy(view).float()[None]/255
                    self.assertEqual(self.node.choose(True,guide,True,ref),(True,True))
        self.assertEqual(self.node.choose(True,ref,True,ref),(False,False))

    def test_side_loop_with_broad_support(self):
        ref = torch.from_numpy(scene()).float()[None]/255
        for radius, sigma, level in ((160,24,16),(192,36,24),(230,42,20)):
            mask = np.zeros((1216,672),np.uint8)
            cv2.rectangle(mask,(16,610-radius),(285,610+radius),255,-1)
            cv2.rectangle(mask,(118,680-radius),(211,540+radius),0,-1)
            alpha = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(0,0),sigma)*level/255)
            for sign in (-1,1):
                frame = (scene().astype(np.float32) + sign * alpha[...,None]).astype(np.uint8)
                cv2.rectangle(frame,(240,500),(430,730),(145,180,170),-1)
                for view in (frame,cv2.flip(frame,1)):
                    guide = torch.from_numpy(view).float()[None]/255
                    self.assertEqual(self.node.choose(True,guide,True,ref),(True,True))

    def test_handle_spanning_table(self):
        ref = torch.from_numpy(scene()).float()[None]/255
        for edge in (540,683):
            mask = np.zeros((1216,672),np.uint8)
            cv2.rectangle(mask,(18,edge-170),(290,edge+170),255,-1)
            cv2.rectangle(mask,(165,edge-85),(312,edge+85),0,-1)
            alpha = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(0,0),32)*22/255)
            for change in (0,-alpha,alpha,-alpha-alpha[:,::-1]):
                frame = scene().astype(np.float32)
                frame[edge:] = 162
                if isinstance(change,np.ndarray):
                    frame += change[...,None]
                cv2.rectangle(frame,(240,355),(430,870),(145,180,170),-1)
                for view in (frame,cv2.flip(frame,1)):
                    guide = torch.from_numpy(view).float()[None]/255
                    orig = guide.clone()
                    self.assertEqual(self.node.choose(True,guide,True,ref),
                                     (True,True) if isinstance(change,np.ndarray) else (False,False))
                    self.assertTrue(torch.equal(guide,orig))
                    self.assertEqual(self.node.choose(True,guide,False,ref),(True,False))

    def test_opening_displaced_from_boundary(self):
        ref = torch.from_numpy(scene()).float()[None]/255
        mask = np.zeros((1216,672),np.uint8)
        cv2.rectangle(mask,(27,480),(315,780),255,-1)
        cv2.rectangle(mask,(162,552),(325,706),0,-1)
        a = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(0,0),33)*20/255)
        for seam in (535,706):
            for sign in (-1,0,1):
                view = scene().astype(np.float32)
                view[seam:] = 168
                view += sign*(a+a[:,::-1])[...,None]
                cv2.rectangle(view,(240,410),(430,850),(145,180,170),-1)
                guide = torch.from_numpy(view).float()[None]/255
                self.assertEqual(self.node.choose(True,guide,True,ref),(bool(sign),bool(sign)))

    def test_deep_handle_is_not_evidence_of_shared_light(self):
        ref = torch.from_numpy(scene()).float()[None]/255
        for y, inner in ((540,205),(683,210),(604,232)):
            mask = np.zeros((1216,672),np.uint8)
            cv2.rectangle(mask,(18,y-170),(290,y+170),255,-1)
            cv2.rectangle(mask,(inner,y-85),(312,y+85),0,-1)
            a = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(0,0),32)*22/255)
            for sign in (0,-1,1):
                frame = scene().astype(np.float32)
                frame[y:] = 162
                frame += sign*(a+a[:,::-1])[...,None]
                cv2.rectangle(frame,(240,355),(430,870),(145,180,170),-1)
                guide = torch.from_numpy(frame).float()[None]/255
                before = guide.clone()
                self.assertEqual(self.node.choose(True,guide,True,ref),(bool(sign),bool(sign)))
                self.assertTrue(torch.equal(before,guide))

    def test_shadow_and_attachment_can_coexist(self):
        ref = torch.from_numpy(scene()).float()[None]/255
        for edge, pos in ((536,210),(690,236)):
            mask = np.zeros((1216,672),np.uint8)
            cv2.rectangle(mask,(12,edge-175),(292,edge+175),255,-1)
            cv2.rectangle(mask,(pos,edge-85),(318,edge+85),0,-1)
            a = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(0,0),33)*20/255)
            for sign in (0,-1,1):
                frame = scene().astype(np.float32)
                frame[edge:] = 162
                frame += sign*(a+a[:,::-1])[...,None]
                frame -= np.rint(12*np.exp(-.5*((np.arange(1216)-edge-86)/19)**2))[:,None,None]
                cv2.rectangle(frame,(240,355),(430,870),(145,180,170),-1)
                guide = torch.from_numpy(frame).float()[None]/255
                self.assertEqual(self.node.choose(True,guide,True,ref),(bool(sign),bool(sign)))

    def test_tall_handles_across_shadowed_table(self):
        ref = torch.from_numpy(scene()).float()[None]/255
        for edge, height in ((760,455), (807,509), (736,410)):
            mask = np.zeros((1216,672),np.uint8)
            cv2.rectangle(mask,(18,edge-height),(290,edge+170),255,-1)
            cv2.rectangle(mask,(210,edge-height+105),(312,edge+85),0,-1)
            a = np.rint(cv2.GaussianBlur(mask.astype(np.float32),(0,0),32)*22/255)
            for sign in (0,-1,1):
                frame = scene().astype(np.float32)
                frame[edge:] = 162
                frame += sign*(a+a[:,::-1])[...,None]
                frame -= np.rint(10*np.exp(-.5*((np.arange(1216)-edge-90)/20)**2))[:,None,None]
                cv2.rectangle(frame,(240,300),(430,990),(145,180,170),-1)
                guide = torch.from_numpy(frame).float()[None]/255
                self.assertEqual(self.node.choose(True,guide,True,ref),(bool(sign),bool(sign)))

    def test_opposed_surface_contrast_with_and_without_cast_shadow(self):
        for x in (0, 32, 48):
            mask = np.zeros((1216, 672), np.uint8)
            cv2.rectangle(mask, (x, 305), (290, 930), 255, -1)
            cv2.rectangle(mask, (210, 410), (312, 845), 0, -1)
            a = np.rint(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), (36 if x == 48 else 32))*(16 if x == 48 else 28)/255)
            base = np.full((1216, 672, 3), 210, np.float32)
            base[760:] = 162
            rows = np.arange(1216)
            for light in (0, 10):
                scene = base - np.rint(light*np.exp(-.5*((rows-850)/20)**2))[:, None, None]
                cv2.rectangle(scene, (240, 300), (430, 990), (145, 180, 170), -1)
                ref = torch.from_numpy(scene).float()[None]/255
                self.assertEqual(self.node.choose(True, ref, True, ref), (False, False))
                for top, bottom in ((1, .2), (.2, 1), (1, -.2), (-1, .2)):
                    delta = (a + a[:, ::-1])[..., None]*np.where(rows < 760, top, bottom)[:, None, None]
                    frame = scene - np.rint(delta)
                    cv2.rectangle(frame, (240, 300), (430, 990), (145, 180, 170), -1)
                    guide = torch.from_numpy(frame).float()[None]/255
                    for source in (ref, guide):
                        self.assertEqual(self.node.choose(True, guide, True, source), (True, True))

    def test_soft_outer_edge_and_focused_aperture(self):
        ref = np.full((1216,672,3),210,np.float32)
        ref[760:] = 162
        cv2.rectangle(ref,(240,300),(430,990),(145,180,170),-1)
        base = torch.from_numpy(ref).float()[None]/255
        self.assertEqual(self.node.choose(True,base,True,base),(False,False))
        for x,k in ((0,165),(18,210)):
            outer = np.zeros((1216,672),np.float32)
            inside = outer.copy()
            cv2.rectangle(outer,(x,120),(290,930),255,-1)
            cv2.rectangle(inside,(k,240),(312,845),255,-1)
            a = np.rint(cv2.GaussianBlur(outer,(0,0),72)*20/255)
            a *= 1-cv2.GaussianBlur(inside,(0,0),4)/255
            delta = (a+a[:,::-1])[...,None]*np.where(np.arange(1216)<760,1,.2)[:,None,None]
            f = ref - np.rint(delta)
            cv2.rectangle(f,(240,300),(430,990),(145,180,170),-1)
            for image in (f,cv2.flip(f,1)):
                guide = torch.from_numpy(image).float()[None]/255
                for pic in (guide,base):
                    self.assertEqual(self.node.choose(True,guide,True,pic),(True,True))

    def test_inner_return_below_table(self):
        ref = np.full((1216,672,3),210,np.float32)
        ref[625:] = 162
        cv2.rectangle(ref,(240,300),(430,990),(145,180,170),-1)
        base = torch.from_numpy(cv2.flip(ref,-1))[None]/255
        for k in (155,210):
            m = np.zeros(ref.shape[:2],np.float32)
            h = m.copy()
            cv2.rectangle(m,(12,120),(290,930),255,-1)
            cv2.rectangle(h,(k,240),(312,845),255,-1)
            a = np.rint(cv2.GaussianBlur(m,(0,0),55)*18/255)
            a *= 1-cv2.GaussianBlur(h,(0,0),6)/255
            f = ref - np.rint((a+a[:,::-1])[...,None]*np.where(np.arange(1216)<625,1,.2)[:,None,None])
            cv2.rectangle(f,(240,300),(430,990),(145,180,170),-1)
            guide = torch.from_numpy(cv2.flip(f,-1)).float()[None]/255
            self.assertEqual(self.node.choose(True,guide,True,base),(True,True))
