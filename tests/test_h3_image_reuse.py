import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from yunlu_nodes import h3_image_reuse as h


class Encoder:
    def __init__(self):
        self.count = 0

    def encode(self, x):
        self.count += 1
        return x.clone()


class Graph:
    def has_node(self, n):
        return n != "gone"

    def get_node(self, n):
        return {
            "class_type": "MiniMaxH3ReferenceToVideo" if n != "other" else "VAEDecode",
            "inputs": {"ref_videos.ref_video_0": None} if n == "video" else {},
        }


class Reuse(unittest.TestCase):
    def setUp(self):
        self.v = Encoder()
        self.g = Graph()
        self.x = torch.zeros(1, 4, 4, 3)
        self.node = h.PPCScopedH3ImageReuse()

    def test_linked_enable_refreshes_without_opting_in(self):
        for value in (True, None):
            self.assertTrue(math.isnan(self.node.IS_CHANGED(enabled=value)))
        for value in (False, 0, 1, "true"):
            self.assertIs(self.node.IS_CHANGED(enabled=value), False)
        self.assertIs(self.node.IS_CHANGED(), False)
        self.assertIs(self.node.bind(self.v, None, self.g)[0], self.v)

    def test_opt_in(self):
        for flag in [False, None, 1, "true"]:
            self.assertIs(self.node.bind(self.v, flag, self.g)[0], self.v)
        self.assertIs(self.node.bind(self.v, True, self.g)[0], self.v)
        self.assertFalse(self.node.INPUT_TYPES()["required"]["enabled"][1]["default"])

    @torch.inference_mode()
    def test_bytes_and_mutation(self):
        m = h.ShotImageMemo(self.v, frozen=True)
        m.encode(self.x).fill_(1)
        self.assertTrue(torch.equal(m.encode(self.x.clone()), self.x))
        self.x[0, 0, 0, 0] = -0.0
        m.encode(self.x)
        m.encode(self.x.view(1, 2, 8, 3))
        self.assertEqual((m.hits, self.v.count), (1, 3))

    @torch.inference_mode()
    def test_eviction(self):
        m = h.ShotImageMemo(self.v, frozen=True, limit=400)
        for i in range(5):
            m.encode(self.x + i)
        self.assertEqual(len(m.rows), 1)
        self.assertLessEqual(m.peak, 400)
        m.encode(self.x)
        self.assertEqual(m.hits, 0)

    @torch.inference_mode()
    def test_routes(self):
        w = h.TaskImages(self.v, self.g, "A", 1)
        with patch.object(h, "signature", return_value=1):
            for pid, n in [
                ("A", "ok"),
                ("B", "ok"),
                ("A", "gone"),
                ("A", "other"),
                ("A", "video"),
                ("A", "ok"),
            ]:
                with patch.object(h, "context_id", return_value=(pid, n)):
                    w.encode(self.x)
        self.assertEqual((self.v.count, w.memo.hits), (5, 1))
        with (
            patch.object(h, "context_id", return_value=("A", "ok")),
            patch.object(h, "signature", return_value=2),
        ):
            w.encode(self.x)
        self.assertTrue(w.memo.closed)
        self.assertEqual(w.memo.rows, [])

    @torch.inference_mode()
    def test_end_and_interruption(self):
        for delivered in [True, False]:
            callbacks = []
            task = SimpleNamespace(add_done_callback=callbacks.append)
            with (
                patch.object(h, "active_run", return_value=task),
                patch.object(h, "signature", return_value=1),
                patch.object(h, "context_id", return_value=("A", "ok")),
            ):
                w = self.node.bind(self.v, True, self.g)[0]
                w.encode(self.x)
                self.assertTrue(w.memo.rows)
                video = object()
                if delivered:
                    self.assertIs(h.PPCReleaseH3ImageReuse().finish(video, w)[0], video)
                    self.assertTrue(w.memo.closed)
                callbacks[0](None)
                self.assertTrue(w.memo.closed)
                self.assertFalse(w.memo.rows)

    def test_no_execution_scope(self):
        with (
            patch.object(h, "signature", return_value=1),
            patch.object(h, "context_id", return_value=("A", "ok")),
        ):
            self.assertIs(self.node.bind(self.v, True, self.g)[0], self.v)

    def test_loader_context(self):
        import sys

        class Loader:
            def load_vae(self, name):
                return (torch.is_inference_mode_enabled(), torch.is_grad_enabled())

        with (
            torch.inference_mode(),
            patch.dict(sys.modules, {"nodes": SimpleNamespace(VAELoader=Loader)}),
        ):
            load = h.PPCTrackedH3Loader().load
            self.assertEqual(load("test.safetensors", True), (False, False))
            self.assertEqual(load("test.safetensors", 1), (True, False))
            self.assertEqual(load("other.pt", True), (True, False))
            self.assertTrue(torch.is_inference_mode_enabled())
