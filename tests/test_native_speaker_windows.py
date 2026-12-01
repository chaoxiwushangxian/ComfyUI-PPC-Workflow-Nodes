
import copy
import importlib.util
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
import unittest

import torch

from yunlu_nodes.native_speaker_windows import PPCNativeSpeakerWindows
from yunlu_nodes.native_speaker_windows import parse_turns, windows_for
from yunlu_nodes.native_speaker_windows.speaker_route import VoiceWindow


A = "A alone speaks with <Audio 1> from 0:00.025, finishes by 0:00.05: <d>Alpha.</d>"
B = "B alone speaks with <Audio 2> from 0:00.075, finishes by 0:00.10: <d>Beta.</d>"
PROMPT = A + "\n" + B


class Model:
    def __init__(self):
        self.model_options = {"transformer_options": {"patches_replace": {"dit": {}}}}

    @property
    def patches(self):
        return self.model_options["transformer_options"]["patches_replace"]["dit"]

    def clone(self):
        return copy.deepcopy(self)

    def get_model_object(self, name):
        if name != "diffusion_model":
            raise AssertionError(name)
        return SimpleNamespace(blocks=[None, None])

    def set_model_patch_replace(self, patch, layer, name, index):
        if layer != "dit":
            raise AssertionError(layer)
        self.patches[name, index] = patch


def _sageattn_int8_fp8_nhd(qkv, dtype):
    query, keys, values = qkv
    qkv.clear()
    # Match the consuming and mutating contract of the KJNodes Sage helper.
    keys.sub_(keys.mean(dim=1, keepdim=True))
    return torch.nn.functional.scaled_dot_product_attention(
        *(tensor.transpose(1, 2) for tensor in (query, keys, values))
    ).transpose(1, 2).to(dtype)


def minimax_sageattn_forward(self, qkv, rope_freqs=None, transformer_options=None):
    self.forward_calls += 1
    return _sageattn_int8_fp8_nhd(qkv, qkv[0].dtype)


minimax_sageattn_forward.__module__ = "ComfyUI-KJNodes.nodes.ltxv_nodes"


class SageModel(Model):
    def __init__(self):
        super().__init__()
        self.attention = SimpleNamespace(forward_calls=0)
        self.forward = MethodType(minimax_sageattn_forward, self.attention)

    def get_model_object(self, name):
        if name == "diffusion_model":
            return SimpleNamespace(blocks=[SimpleNamespace(attn=self.attention)])
        if name == "diffusion_model.blocks.0.attn.forward":
            return self.forward
        raise AssertionError(name)


class NativeSpeakerWindowsTest(unittest.TestCase):
    def test_repo_import_and_schema(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "ppc_nodes_test", root / "__init__.py", submodule_search_locations=[str(root)]
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        try:
            spec.loader.exec_module(package)
            node = package.NODE_CLASS_MAPPINGS["PPCNativeSpeakerWindows"]
            self.assertEqual(tuple(node.INPUT_TYPES()["required"]), ("model", "prompt"))
            self.assertEqual(node.RETURN_TYPES, ("MODEL",))
            self.assertEqual(node.FUNCTION, "apply")
        finally:
            sys.modules.pop(spec.name, None)

    def test_missing_timing_reuses_model(self):
        model = Model()
        for prompt in ("<d>Untimed.</d>", A, A + "\n<d>Partial.</d>\n" + B):
            with self.subTest(prompt=prompt):
                self.assertIs(PPCNativeSpeakerWindows().apply(model, prompt)[0], model)
                self.assertFalse(model.patches)

    def test_token_windows_and_invalid_intervals(self):
        self.assertEqual(windows_for(parse_turns(PROMPT), 5), [
            VoiceWindow(0, 1, None), VoiceWindow(1, 2, "A"),
            VoiceWindow(2, 3, None), VoiceWindow(3, 4, "B"),
            VoiceWindow(4, 5, None),
        ])
        for prompt in (PROMPT.replace("Audio 2", "Audio 1"), PROMPT.replace("0:00.075", "0:00.025")):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                parse_turns(prompt)
        with self.assertRaisesRegex(ValueError, "outside"):
            windows_for(parse_turns(PROMPT), 3)

    def test_native_replacement_uses_exact_audio_visibility(self):
        original = Model()
        clone, = PPCNativeSpeakerWindows().apply(original, PROMPT)
        self.assertFalse(original.patches)
        self.assertEqual(set(clone.patches), {("double_block", 0), ("double_block", 1)})
        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=15,
                                 segments=((0, 1, "text"), (1, 3, "ref_audio"),
                                           (3, 4, "ref_audio"), (4, 14, "audio"),
                                           (14, 15, "video")))
        q = torch.zeros((1, 5, 15, 2))
        v = torch.arange(15, dtype=torch.float32).reshape(1, 1, 15, 1).expand_as(q)
        args = {"layout": layout, "transformer_options": {}}

        def native_block(parameters):
            route = parameters["transformer_options"]["optimized_attention_override"]
            return route(None, q, q, v, 5, skip_reshape=True)

        patch = clone.patches["double_block", 0]
        output = patch(args, {"original_block": native_block})
        expected = []
        for row in range(15):
            keys = set(range(15))
            if 4 <= row < 14:
                time = (row - 4) % 5
                if time != 1:
                    keys.difference_update((1, 2))
                if time != 3:
                    keys.discard(3)
            expected.append(sum(keys) / len(keys))
        torch.testing.assert_close(output, torch.tensor(expected).reshape(1, 15, 1).expand(1, 15, 10))
        self.assertEqual(args["transformer_options"], {})
        with self.assertRaisesRegex(RuntimeError, "bypassed"):
            patch(args, {"original_block": lambda _: None})
        with self.assertRaisesRegex(ValueError, "override"):
            patch({**args, "transformer_options": {"optimized_attention_override": object()}},
                  {"original_block": native_block})
        original.patches["double_block", 1] = object()
        with self.assertRaisesRegex(ValueError, "Existing DiT block"):
            PPCNativeSpeakerWindows().apply(original, PROMPT)


    def test_minimax_sage_forward_routes_through_original_kernel(self):
        original = SageModel()
        clone, = PPCNativeSpeakerWindows().apply(original, PROMPT)
        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=15,
                                 segments=((0, 1, "text"), (1, 3, "ref_audio"),
                                           (3, 4, "ref_audio"), (4, 14, "audio"),
                                           (14, 15, "video")))
        generator = torch.Generator().manual_seed(42)
        query, keys, values = (torch.randn(1, 15, 5, 3, generator=generator) for _ in range(3))
        args = {"layout": layout, "transformer_options": {}}

        def block_with_attention(parameters):
            replacement = parameters["attention"]
            return replacement([query, keys, values], transformer_options=parameters["transformer_options"])

        patch = clone.patches["double_block", 0]
        original_keys = keys.clone()
        routed = patch(args, {"original_block": block_with_attention})
        allowed = torch.ones(15, 15, dtype=torch.bool)
        for row in range(4, 14):
            time = (row - 4) % 5
            allowed[row, 1:3] = time == 1
            allowed[row, 3] = time == 3
        expected = torch.nn.functional.scaled_dot_product_attention(
            *(tensor.transpose(1, 2) for tensor in (query, keys, values)),
            attn_mask=allowed,
        ).transpose(1, 2)
        torch.testing.assert_close(routed, expected)
        torch.testing.assert_close(keys, original_keys)
        self.assertEqual(args["transformer_options"], {})
        self.assertEqual(clone.attention.forward_calls, 1)
        self.assertEqual(original.attention.forward_calls, 0)
        self.assertIs(minimax_sageattn_forward.__globals__["_sageattn_int8_fp8_nhd"],
                      _sageattn_int8_fp8_nhd)
        with self.assertRaisesRegex(RuntimeError, "bypassed"):
            patch(args, {"original_block": lambda _: None})
        with self.assertRaisesRegex(ValueError, "attention replacement"):
            patch({**args, "attention": object()}, {"original_block": block_with_attention})
        self.assertEqual(clone.attention.forward_calls, 1)
