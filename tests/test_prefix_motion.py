import unittest
from unittest.mock import patch
import torch
from yunlu_nodes.visual_opening_guard import PPCVisualOnlyOpeningGuard
from yunlu_nodes.silent_boundary_portrait import PPCSilentBoundaryPortrait
from yunlu_nodes.prefix_motion import smooth_prefix


class TestMotion(unittest.TestCase):
    def setUp(self):
        self.x = (
            torch.rand(1, 96, 128, 3, generator=torch.Generator().manual_seed(7)) * 0.05
        )
        self.x = torch.cat([self.x + i * 0.01 for i in range(14)])
        self.fallback = self.x.clone()

    def test_defaults(self):
        for node in (PPCVisualOnlyOpeningGuard, PPCSilentBoundaryPortrait):
            self.assertIs(
                node.INPUT_TYPES()["optional"]["smooth_confirmed_prefix"][1]["default"],
                False,
            )

    def test_switch(self):
        node = PPCVisualOnlyOpeningGuard()
        with (
            patch(
                "yunlu_nodes.offscreen_portrait.repair", return_value=(self.fallback, 2)
            ),
            patch(
                "yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.x
            ) as call,
        ):
            for opt in (
                {},
                *[dict(smooth_confirmed_prefix=v) for v in (False, 1, "true", None)],
            ):
                self.assertIs(
                    node.apply(self.x, "{}", 24, repair_offscreen_portrait=True, **opt)[
                        0
                    ],
                    self.fallback,
                )
            call.assert_not_called()
            node.apply(
                self.x,
                "{}",
                24,
                repair_offscreen_portrait=True,
                smooth_confirmed_prefix=True,
            )
            call.assert_called_once()

    def test_no_detection(self):
        with patch("yunlu_nodes.prefix_motion.smooth_prefix") as call:
            node = PPCSilentBoundaryPortrait()
            y, _, k = node.apply(self.x, self.x[:1], "{}", 24, True, True)
            self.assertIs(y, self.x)
            self.assertEqual(k, 0)
            call.assert_not_called()

    def test_preserve(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV unavailable")
        old = self.x.clone()
        result = smooth_prefix(self.x, 2, self.fallback)
        self.assertIsNot(result, self.fallback)
        self.assertEqual(result.shape, self.x.shape)
        self.assertTrue(torch.equal(old, self.x))
        self.assertTrue(torch.equal(result[-1], old[-1]))
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(
                    result[[0, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13]], old[2:]
                )
            )
        )

    def test_fallback(self):
        for x in (
            torch.zeros_like(self.x),
            self.x[:4],
            self.x * float("nan"),
            self.x.byte(),
        ):
            self.assertIs(smooth_prefix(x, 2, self.fallback), self.fallback)
        self.assertIs(
            smooth_prefix(self.x, 3, self.fallback, speaking=True), self.fallback
        )
        self.x[3:] = 1
        self.assertIs(smooth_prefix(self.x, 2, self.fallback), self.fallback)

    def test_return_retains_surviving_lips(self):
        node = PPCVisualOnlyOpeningGuard()
        with (
            patch(
                "yunlu_nodes.return_panel.repair_return",
                return_value=(self.fallback, 2),
            ),
            patch(
                "yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.x
            ) as call,
        ):
            node.apply(
                self.x, "{}", 24, repair_return_panel=True, smooth_confirmed_prefix=True
            )
            self.assertTrue(call.call_args.kwargs["speaking"])
        self.assertIs(
            smooth_prefix(self.x, 2, self.fallback, speaking=True), self.fallback
        )

    def test_silent_false_and_true(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV unavailable")
        node = PPCSilentBoundaryPortrait()
        with (
            patch("yunlu_nodes.silent_boundary_portrait.find_prefix", return_value=2),
            patch(
                "yunlu_nodes.prefix_motion.smooth_prefix", return_value=self.x
            ) as call,
        ):
            old = node.apply(self.x, self.x[:1], "{}", 24, True)[0]
            for flag in [False, 0, 1, "true", None]:
                actual = node.apply(self.x, self.x[:1], "{}", 24, True, flag)[0]
                self.assertTrue(torch.equal(actual, old))
            call.assert_not_called()
            self.assertIs(
                node.apply(self.x, self.x[:1], "{}", 24, True, True)[0], self.x
            )
            call.assert_called_once()

    def test_parallel_matches_serial_on_thread_exhaustion(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV unavailable")
        x = self.x.repeat(1, 4, 3, 1)
        fallback = x.clone()
        got = smooth_prefix(x, 2, fallback)
        self.assertIsNot(got, fallback)
        with patch(
            "yunlu_nodes.prefix_motion.ThreadPoolExecutor.submit",
            side_effect=RuntimeError("busy"),
        ) as submit:
            expected = smooth_prefix(x, 2, fallback)
            self.assertTrue(submit.called)
        self.assertTrue(torch.equal(got, expected))

    def test_small_flow_avoids_thread_start(self):
        with patch("yunlu_nodes.prefix_motion.ThreadPoolExecutor.submit") as submit:
            smooth_prefix(self.x, 2, self.fallback)
            submit.assert_not_called()
