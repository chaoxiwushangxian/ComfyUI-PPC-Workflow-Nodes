import unittest, json
from unittest.mock import patch
import torch
import numpy as np
from yunlu_nodes.visual_opening_guard import PPCVisualOnlyOpeningGuard as Node
from yunlu_nodes import return_panel as m


class ReturnPanelTests(unittest.TestCase):
    def setUp(self):
        self.s = dict(
            prompt="[Shot 1] Hard cut to a medium shot of <Subject 1>.",
            bindings=[dict(subject_ids=["1"], subject_roles=["person"])],
            identity_subjects=["1"],
            declared_subjects=["1"],
            subject_roles={"1": "person"},
            speaker_units=[dict(subject="1")],
            c1_authored_cut_v1=True,
            keep_start=0,
            output_start=10,
            keep_count=36,
            source_blocks=[2],
            native_audio=True,
            boundary_image_policy_v1=dict(reason="explicit_camera_or_scene_change"),
            visual_only=False,
            continuation=False,
            guide_enabled=False,
            first_frame_enabled=False,
            carry_image=False,
            boundary_image_inherit=False,
        )

    def test_contract(self):
        self.assertIs(
            Node.INPUT_TYPES()["optional"]["repair_return_panel"][1]["default"], False
        )
        self.assertEqual(
            list(Node.INPUT_TYPES()["optional"])[-4:],
            ["repair_offscreen_portrait", "repair_return_panel", "smooth_confirmed_prefix", "repair_single_flash"],
        )
        self.assertTrue(m.scope(self.s))

    def test_intent(self):
        for text in [
            "screen capture",
            "opening shot",
            "product",
            "cutaway",
            "first frame",
            "two people",
            "insert",
            "picture in picture",
            "poster",
            "包装",
            "录屏",
            "镜头先拍",
        ]:
            self.assertFalse(
                m.scope(dict(self.s, prompt=self.s["prompt"] + " " + text))
            )

    def test_metadata(self):
        for x in [
            None,
            {},
            dict(self.s, bindings=[None]),
            dict(self.s, declared_subjects=["1", "2"]),
            dict(self.s, subject_roles={"1": "person", "2": "person"}),
            dict(self.s, bindings=[]),
            dict(self.s, carry_image=True),
            dict(self.s, guide_enabled=True),
            dict(self.s, first_frame_enabled=True),
            dict(self.s, output_start=0),
        ]:
            self.assertFalse(m.scope(x))

    def test_disabled(self):
        x = torch.zeros((3, 16, 16, 3))
        with patch.object(m, "repair_return", side_effect=AssertionError):
            for flag in [False, 0, 1, "true", None]:
                self.assertIs(
                    Node().apply(x, json.dumps(self.s), 24, repair_return_panel=flag)[
                        0
                    ],
                    x,
                )

    def test_center(self):
        for x in (10, 85):
            self.assertFalse(m.centered([[x, 20, 10]] * 3, 100))
        self.assertTrue(m.centered([[50, 20, 10]] * 3, 100))

    @unittest.skipIf(m.cv2 is None, "opencv unavailable")
    def test_second_cut(self):
        x = np.zeros((36, 180, 180), np.uint8)
        x[2:] = 170
        self.assertTrue(m.continuous(x, 24))
        x[12:] = 30
        self.assertFalse(m.continuous(x, 24))

    @unittest.skipIf(m.cv2 is None, "opencv unavailable")
    def test_indices(self):
        for n in (36, 72, 121):
            for k in (2, 3, 4):
                x = np.random.default_rng(1).integers(
                    0, 256, (n, 160, 96), dtype=np.uint8
                )
                base, ids, _, _ = m.choose(x, k)
                self.assertEqual(set(ids), set(range(k, n)))
                self.assertEqual(len(ids), n)
                self.assertTrue(np.max(abs(base - ids)) <= 1)
                self.assertTrue(np.isin(np.diff(ids), [0, 1]).all())

    @unittest.skipIf(m.cv2 is None, "opencv unavailable")
    def test_apply(self):
        x = torch.linspace(0, 1, 36).reshape(36, 1, 1, 1).expand(36, 180, 180, 3)
        with patch.object(m, "guarded", return_value=2):
            y, k = Node().apply(x, json.dumps(self.s), 24, repair_return_panel=True)
            self.assertEqual(k, 2)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(torch.equal(y[0], x[2]) and torch.equal(y[-1], x[-1]))
            self.assertEqual(m.repair_return(x[:-1], self.s, 24)[1], 0)

    def test_unavailable(self):
        with patch.object(m, "cv2", None):
            x = torch.zeros((36, 180, 180, 3))
            self.assertIs(m.repair_return(x, self.s, 24)[0], x)
