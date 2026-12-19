import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from yunlu_nodes import stationary_foreground as mod

try:
    import cv2
except ImportError:
    cv2 = None


class TestStationaryForeground(unittest.TestCase):
    def setUp(self):
        self.node = mod.PPCStationaryForeground()
        self.data = dict(shot=1, segment_index=1, source_blocks=[1], output_start=35,
                         keep_start=0, keep_count=16, model_frames=16, boundary_image_inherit=True,
                         first_frame_enabled=True, native_audio=True, guide_enabled=False,
                         continuation=False, visual_only=False, identity_subjects=["2"],
                         declared_subjects=["2"], speaker_units=[dict(subject="2", source_block=1)],
                         boundary_image_policy_v1=dict(reason="explicit_previous_boundary_geometry"))

    def test_explicit_activation(self):
        obj = object()
        for args in ((), (True,), (False, True), (True, False), (1, True), (True, 'true')):
            self.assertEqual(self.node.apply(obj, '{}', *args), (obj, False))
        for key in ('enabled', 'stationary_authorized'):
            self.assertFalse(self.node.INPUT_TYPES()['required'][key][1]['default'])

    def test_guard(self):
        self.assertTrue(mod._segment_ok(json.dumps(self.data), 16))
        for key in self.data:
            self.assertFalse(mod._segment_ok(json.dumps({k: v for k, v in self.data.items() if k != key}), 16))
        for bad in ('', 'null', '[]', '{', None, '{"shot":true}'):
            self.assertFalse(mod._segment_ok(bad, 16))
        for key, val in [('shot', 2), ('guide_enabled', True), ('first_frame_enabled', False),
                         ('identity_subjects', []), ('output_start', 0), ('source_blocks', [1, 2]),
                         ('crop_source', 1), ('carry_image', True), ('continuation', True),
                         ('authored_insert_windows', [1]), ('model_frames', 18), ('visual_only', True),
                         ('speaker_units', []), ('last_frame_enabled', True), ('raw_passthrough', True)]:
            self.assertFalse(mod._segment_ok(json.dumps({**self.data, key: val}), 16), key)

    @unittest.skipIf(cv2 is None, 'optional OpenCV missing')
    def test_passthrough(self):
        a = torch.zeros((16, 320, 180, 3))
        for x in (a, a[:15], a.transpose(1, 2), a[0], a.to(torch.uint8), a + float("nan")):
            y, changed = self.node.apply(x, json.dumps(self.data), True, True)
            self.assertIs(y, x)
            self.assertFalse(changed)
        a[8:] = 1
        self.assertIs(self.node.apply(a, json.dumps(self.data), True, True)[0], a)

    @unittest.skipIf(cv2 is None, 'optional OpenCV missing')
    def test_composite(self):
        x = torch.zeros((16, 320, 180, 3))
        x[7:, 240:290, 50:120] = .8
        x[8:, 90:120, 60:95] = .6
        old = x.clone()
        with patch.object(cv2, 'CascadeClassifier') as factory:
            detector = factory.return_value
            detector.empty.return_value = False
            detector.detectMultiScale.return_value = [(55, 45, 65, 65)]
            y, changed = self.node.apply(x, json.dumps(self.data), True, True)
            self.assertTrue(changed)
            self.assertTrue(torch.equal(x, old))
            self.assertTrue(torch.equal(y[:, :125], old[:, :125]))
            self.assertTrue(torch.equal(y[:, 240:], old[:1, 240:].expand_as(y[:, 240:])))
            for faces in ([], [(40, 130, 60, 60)], [(20, 20, 30, 30), (90, 40, 40, 40)]):
                detector.detectMultiScale.return_value = faces
                self.assertFalse(self.node.apply(x, json.dumps(self.data), True, True)[1])

    @unittest.skipIf(cv2 is None, 'optional OpenCV missing')
    def test_fine_path_with_steep_corridor(self):
        d = np.zeros((320, 180), dtype=np.uint8)
        d[230:290, 60:120] = 160
        region = d > 0
        # The only quiet corridor rises too fast for the coarse grid.
        d[160:225, 70:90] = 155
        for x in range(70, 90):
            y = 167 + min(29, (x - 70) * 2)
            d[y-3:y+4, x] = 0
        coarse = mod._path(d, 160, 205)
        self.assertGreater(d[coarse, np.arange(180)].max(), 85)
        fine = mod._fine_path(d, 160, region, 672)
        self.assertEqual(fine.shape, (672,))
        self.assertGreaterEqual(fine.min(), 160)
        self.assertLess(fine.max(), 205)
        self.assertLessEqual(np.abs(np.diff(fine)).max(), 3)
        self.assertIsNone(mod._fine_path(d, 160, region, 360))
        self.assertIsNone(mod._fine_path(d, 160, region, 2000))
        self.assertIsNone(mod._fine_path(d, 160, region & False, 672))
        self.assertIsNone(mod._fine_path(d, 160, ~region, 672))
        d[160:225, 75:80] = 200
        self.assertIsNone(mod._fine_path(d, 160, region, 672))

    @unittest.skipIf(cv2 is None, 'optional OpenCV missing')
    def test_separate_motion_requires_isolated_upper_track(self):
        option = self.node.INPUT_TYPES()['optional']['separate_motion']
        self.assertIs(option[1]['default'], False)
        d = np.zeros((320, 180), dtype=np.int16)
        d[60:176, 62:115] = 140
        d[222:262, 53:126] = 180
        region = cv2.blur((d > 64).astype('float32'), (9, 9)) > .18
        region[:167] = False
        centers = [(100, 85), (115, 90)]
        path = mod._separate_path(d, 153, region, 672, centers)
        self.assertEqual(path.shape, (672,))
        self.assertGreater(path.min(), 180)
        self.assertLess(path.max(), 205)
        for bad in ([], [(42, 30)], centers + [(240, 75)]):
            self.assertIsNone(mod._separate_path(d, 153, region, 672, bad))
        self.assertIsNone(mod._separate_path(d, 153, region, 320, centers))
        self.assertIsNone(mod._separate_path(d, 153, region & False, 672, centers))
        joined = d.copy()
        joined[170:235, 78:98] = 180
        self.assertIsNone(mod._separate_path(joined, 153, region, 672, centers))
        blocked = d.copy()
        blocked[151:210, 5:15] = 180
        self.assertIsNone(mod._separate_path(blocked, 153, region, 672, centers))
