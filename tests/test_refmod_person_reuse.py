import base64
import hashlib
import json
import unittest
from unittest.mock import patch

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS as nodes
from ppc_workflow_nodes import refmod_consumer as mod

try:
    import torch
except ImportError:
    torch = None

OLD = nodes["PPCRefModMultiWindow"]
NEW = nodes["PPCRefModPersonReuseV1"]


class Decoder:
    def __init__(self):
        self.calls = 0

    def decode(self, value):
        self.calls += 1
        return value[:, 0].unsqueeze(-1).repeat(1, 1, 1, 1, 3)


def run_example(node, mode):
    decoder = Decoder()
    images = [torch.full((1, 128, 128, 3), i / 8) for i in (1, 2, 3)]
    n = 1 if mode == "single" else 8
    labels = ["<Picture 2>: scene reference for [Shot 1, Shot 3, Shot 5, Shot 7]",
              "<Picture 3>: scene reference for [Shot 2, Shot 4, Shot 6, Shot 8]"]
    segments = []
    for i in range(n):
        text = f"Setting: park as in <Picture {2+i%2}>.\n<Subject 1> <d>Line {i}</d>"
        if mode == "compare":
            text += f" Compare <Picture {3-i%2}>."
        segments.append(dict(shot=i, prompt=text, model_frames=90, source_blocks=[i]))
    inputs = dict(unique_id="123.4", idenode_loop_guard="3.1", use_character=True,
                  use_product=mode == "dual", width=672, height=1216, window_count=n,
                  plan_json=json.dumps(dict(count=n, segments=segments)), clip=None,
                  authored_prompt="\n".join(labels), character_transport="base64",
                  character_file="", vae=decoder, audio_vae=None)
    if mode == "room":
        inputs["authored_prompt"] += " same room"
    if mode == "missing":
        inputs["authored_prompt"] = ""
    for role in ("character", "product"):
        raw = ("test-" + role).encode()
        inputs[role + "_bytes"] = len(raw)
        inputs[role + "_base64"] = base64.b64encode(raw).decode()
        inputs[role + "_sha256"] = hashlib.sha256(raw).hexdigest()
    for j, image in enumerate(images, 1):
        inputs[f"user_image_{j}"] = image
    for j, image in enumerate(images[1:], 1):
        inputs[f"scene_image_{j}"] = image * .9 if mode == "different" else image.clone()
    records = []

    def capture(**kw):
        value = 1 + len(records) if mode == "changed" else 1
        pixels = kw["vae"].decode(torch.ones((1, 24, 3, 5, 6)) * value)
        assert pixels.mean().item() == value
        pixels.zero_()
        records.append((kw["generation_prompt"], [kw[f"image_{i}"] for i in range(1, 10)
                                                  if kw[f"image_{i}"]]))
        return {"positive": [("test", {})]}

    with torch.no_grad(), patch.object(mod, "_maxapi_safe_bundle", capture), \
            patch.object(mod, "_dual_safe_bundle", capture), \
            patch("ppc_workflow_nodes.rejection.host_execution_blocker", return_value=object):
        result, edges = node().run(**inputs)
    assert len(records) == n, result.get("error")
    return records, edges, decoder.calls


class TestPersonReuse(unittest.TestCase):
    def test_ports(self):
        self.assertEqual(OLD.INPUT_TYPES(), NEW.INPUT_TYPES())
        for attr in ("RETURN_TYPES", "RETURN_NAMES", "FUNCTION"):
            self.assertEqual(getattr(OLD, attr), getattr(NEW, attr))

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_routes(self):
        for mode in ("distinct", "room", "compare", "different", "missing", "single", "dual", "changed"):
            with self.subTest(mode=mode):
                old, a, calls = run_example(OLD, mode)
                new, b, actual = run_example(NEW, mode)
                self.assertEqual(a, b)
                self.assertEqual(actual, calls if mode in ("dual", "changed") else 1)
                if mode not in ("distinct", "changed"):
                    self.assertEqual(old, new)
                    continue
                for j, ((s, x), (t, y)) in enumerate(zip(old, new)):
                    self.assertIn("another angle of the same room", s)
                    self.assertNotIn("another angle of the same room", t)
                    self.assertIn(f"<d>Line {j}</d>", t)
                    self.assertEqual(x[:3] + x[-1:], y)
                    self.assertEqual(len(y), 4)
