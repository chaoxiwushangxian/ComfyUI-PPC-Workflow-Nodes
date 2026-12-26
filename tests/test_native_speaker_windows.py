
import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
from threading import Barrier
import sys
from types import MethodType, SimpleNamespace
import unittest

import torch

from yunlu_nodes.native_speaker_windows import PPCNativeSpeakerWindows
from yunlu_nodes.native_speaker_windows import PPCNativeSpeakerCapture, PPCNativeSpeakerReport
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

    def set_model_unet_function_wrapper(self, wrapper):
        self.model_options["model_function_wrapper"] = wrapper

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
            self.assertEqual(package.NODE_CLASS_MAPPINGS["PPCNativeSpeakerCapture"].RETURN_TYPES,
                             ("MODEL", "PPC_SPEAKER_REPORT"))
            self.assertEqual(package.NODE_CLASS_MAPPINGS["PPCNativeSpeakerReport"].RETURN_TYPES,
                             ("STRING",))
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

    def test_legacy_turns_follow_explicit_slots_across_repeated_roles(self):
        last_a = A.replace("0:00.025", "0:00.125").replace("0:00.05", "0:00.15")
        script = PROMPT + "\n" + last_a
        swapped = "\n".join((
            A.replace("<Audio 1>", "<Audio 2>"),
            B.replace("<Audio 2>", "<Audio 1>"),
            last_a.replace("<Audio 1>", "<Audio 2>"),
        ))
        for prompt, slots in ((script, ["A", "B", "A"]), (swapped, ["B", "A", "B"])):
            with self.subTest(slots=slots):
                windows = windows_for(parse_turns(prompt), 6)
                self.assertEqual([window.speaker for window in windows if window.speaker is not None], slots)
                model = Model()
                self.assertIsNot(PPCNativeSpeakerWindows().apply(model, prompt)[0], model)

    def test_legacy_invalid_reference_bindings_keep_original_model(self):
        last_a = A.replace("0:00.025", "0:00.125").replace("0:00.05", "0:00.15")
        for prompt in (
            PROMPT.replace("<Audio 2>", "<Audio 1>"),
            PROMPT + "\n" + last_a.replace("<Audio 1>", "<Audio 2>"),
            PROMPT.replace("0:00.075", "0:00.025"),
        ):
            with self.subTest(prompt=prompt):
                model = Model()
                self.assertIs(PPCNativeSpeakerWindows().apply(model, prompt)[0], model)
                self.assertFalse(model.patches)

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
        args = {"layout": layout, "transformer_options": {"cond_or_uncond": [0]}}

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
        self.assertEqual(args["transformer_options"], {"cond_or_uncond": [0]})
        with self.assertRaisesRegex(RuntimeError, "bypassed"):
            patch(args, {"original_block": lambda _: None})
        with self.assertRaisesRegex(ValueError, "override"):
            patch({**args, "transformer_options": {"cond_or_uncond": [0], "optimized_attention_override": object()}},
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
        query, keys, values = (torch.randn(1, 15, 9, 3, generator=generator) for _ in range(3))
        args = {"layout": layout, "transformer_options": {"cond_or_uncond": [0]}}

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
        capture_node = PPCNativeSpeakerCapture()
        self.assertEqual(capture_node.INPUT_TYPES()["optional"]["head_tile"][1]["default"], 4)
        for head_tile in (4, 8):
            with self.subTest(head_tile=head_tile):
                capture_model, report = capture_node.capture(original, PROMPT, head_tile=head_tile)
                capture_patch = capture_model.patches["double_block", 0]
                result = capture_model.model_options["model_function_wrapper"](
                    lambda *_: capture_patch(args, {"original_block": block_with_attention}),
                    {"input": None, "timestep": None, "c": {}, "cond_or_uncond": [0]},
                )
                torch.testing.assert_close(result, routed)
                captured, = json.loads(report.to_json())["packed_routes"]
                self.assertEqual(captured["head_tile"], head_tile)
                self.assertEqual(captured["attention_backends"], {"sage": 1})
        torch.testing.assert_close(keys, original_keys)
        self.assertEqual(args["transformer_options"], {"cond_or_uncond": [0]})
        self.assertEqual(clone.attention.forward_calls, 1)
        self.assertEqual(original.attention.forward_calls, 0)
        self.assertIs(minimax_sageattn_forward.__globals__["_sageattn_int8_fp8_nhd"],
                      _sageattn_int8_fp8_nhd)
        with self.assertRaisesRegex(RuntimeError, "bypassed"):
            patch(args, {"original_block": lambda _: None})
        with self.assertRaisesRegex(ValueError, "attention replacement"):
            patch({**args, "attention": object()}, {"original_block": block_with_attention})
        self.assertEqual(clone.attention.forward_calls, 1)

    def test_sampling_diagnostics_isolate_parallel_forwards_and_keep_existing_wrapper(self):
        model = Model()

        def previous(function, arguments):
            return function(arguments["input"], arguments["timestep"], **arguments["c"])

        model.set_model_unet_function_wrapper(previous)
        clone, = PPCNativeSpeakerWindows().apply(model, PROMPT, diagnose_sampling=True)
        self.assertIs(model.model_options["model_function_wrapper"], previous)
        self.assertIs(PPCNativeSpeakerWindows().apply(model, PROMPT)[0]
                      .model_options["model_function_wrapper"], previous)
        observe = clone.model_options["model_function_wrapper"]
        patch = clone.patches["double_block", 0]
        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=15,
                                 segments=((0, 1, "text"), (1, 3, "ref_audio"),
                                           (3, 4, "ref_audio"), (4, 14, "audio"),
                                           (14, 15, "video")))
        tensors = torch.zeros((1, 1, 15, 2))
        barrier = Barrier(2)

        def sample(_input, _timestep, **_options):
            def block(arguments):
                route = arguments["transformer_options"]["optimized_attention_override"]
                result = route(None, tensors, tensors, tensors, 1, skip_reshape=True)
                barrier.wait(timeout=5)
                return result
            return patch({"layout": layout, "transformer_options": {"cond_or_uncond": [0]}}, {"original_block": block})

        arguments = {"input": None, "timestep": None, "c": {}, "cond_or_uncond": [0]}
        with self.assertLogs(level="WARNING") as logs:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(observe, sample, arguments) for _ in range(2)]
                for future in futures:
                    future.result(timeout=10)
            observe(lambda *args: None, arguments)
        rows = [json.loads(line.split(".sampling.v1 ", 1)[1]) for line in logs.output]
        self.assertEqual(len({row["forward_id"] for row in rows}), 3)
        for row in rows[:2]:
            self.assertTrue(row["positive_only"])
            self.assertTrue(row["route_called"])
            route, = row["packed_routes"]
            self.assertEqual(route["attention_backends"], {"native": 1})
            self.assertEqual(route["references"], {
                "A": {"audio_slot": 1, "packed_keys": [1, 3]},
                "B": {"audio_slot": 2, "packed_keys": [3, 4]},
            })
            turns = [window for window in route["windows"] if window["role"]]
            self.assertEqual([(w["role"], w["packed_queries"], w["applications"]) for w in turns], [
                ("A", [[5, 6], [10, 11]], 1), ("B", [[7, 8], [12, 13]], 1),
            ])
        self.assertFalse(rows[-1]["route_called"])
        self.assertEqual(rows[-1]["packed_routes"], [])

    def test_export_isolates_captures_and_distinguishes_no_evidence_from_bypass(self):
        model = Model()
        capture_node = PPCNativeSpeakerCapture()
        report_node = PPCNativeSpeakerReport()
        routed, captured = capture_node.capture(model, PROMPT)
        fallback, bypassed = capture_node.capture(model, "<d>Untimed.</d>")
        _, unused = capture_node.capture(model, PROMPT)
        self.assertNotEqual(capture_node.IS_CHANGED(), capture_node.IS_CHANGED())
        self.assertEqual(PPCNativeSpeakerWindows.RETURN_TYPES, ("MODEL",))
        self.assertNotIn("model_function_wrapper", model.model_options)
        self.assertEqual(report_node.INPUT_TYPES()["required"]["sampled_latent"], ("LATENT",))
        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=15,
                                 segments=((0, 1, "text"), (1, 3, "ref_audio"),
                                           (3, 4, "ref_audio"), (4, 14, "audio"), (14, 15, "video")))
        tensors = torch.zeros((1, 1, 15, 2))
        args = {"input": None, "timestep": None, "c": {}, "cond_or_uncond": [0]}

        def run_routed(_input, _timestep, **_options):
            def block(arguments):
                attention = arguments["transformer_options"]["optimized_attention_override"]
                return attention(None, tensors, tensors, tensors, 1, skip_reshape=True)

            return routed.patches["double_block", 0](
                {"layout": layout, "transformer_options": {"cond_or_uncond": [0]}},
                {"original_block": block},
            )

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(routed.model_options["model_function_wrapper"], run_routed, args),
                pool.submit(routed.model_options["model_function_wrapper"], run_routed, args),
                pool.submit(fallback.model_options["model_function_wrapper"], lambda *_: None, args),
            ]
            for future in futures:
                future.result(timeout=10)

        routed_report, fallback_report, empty_report = (
            json.loads(report_node.report(token, {"samples": None})[0])
            for token in (captured, bypassed, unused)
        )
        self.assertEqual(len({row["run_id"] for row in (routed_report, fallback_report, empty_report)}), 3)
        self.assertTrue(routed_report["route_called"])
        self.assertEqual(routed_report["forwards"], {"returned": 2})
        self.assertEqual(routed_report["attention_calls"], 2)
        route, = routed_report["packed_routes"]
        self.assertEqual([span["packed_keys"] for span in route["references"].values()], [[1, 3], [3, 4]])
        windows = [window for window in route["windows"] if window["audio_slot"]]
        self.assertEqual([(window["audio_slot"], window["applications"]) for window in windows], [(1, 2), (2, 2)])
        self.assertFalse(fallback_report["route_called"])
        self.assertEqual(fallback_report["bypass_reasons"], {"incomplete_or_conflicting_timing": 1})
        self.assertEqual(empty_report["status"], "no_sampling_evidence")
        self.assertIsNone(empty_report["route_called"])

    def test_sage_diagnostics_count_successful_calls_and_report_bypass(self):
        model, = PPCNativeSpeakerWindows().apply(SageModel(), PROMPT, diagnose_sampling=True)
        patch = model.patches["double_block", 0]
        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=15,
                                 segments=((0, 1, "text"), (1, 3, "ref_audio"),
                                           (3, 4, "ref_audio"), (4, 14, "audio"), (14, 15, "video")))
        observe = model.model_options["model_function_wrapper"]
        context = {"input": None, "timestep": None, "c": {}, "cond_or_uncond": [0]}

        def sample(block):
            return observe(lambda *args: patch(
                {"layout": layout, "transformer_options": {"cond_or_uncond": [0]}}, {"original_block": block}), context)

        def route_twice(arguments):
            tensor = torch.zeros(1, 15, 1, 2)
            for _ in range(2):
                arguments["attention"]([tensor.clone() for _ in range(3)])
        with self.assertLogs(level="WARNING") as logs:
            sample(route_twice)
            with self.assertRaisesRegex(RuntimeError, "bypassed"):
                sample(lambda arguments: None)
        routed, bypass = [json.loads(line.split(".sampling.v1 ", 1)[1]) for line in logs.output]
        self.assertEqual(routed["packed_routes"][0]["attention_backends"], {"sage": 2})
        self.assertEqual([cell["applications"] for cell in routed["packed_routes"][0]["windows"]], [2] * 5)
        self.assertEqual(bypass["outcome"], "failed")
        self.assertFalse(bypass["route_called"])
        self.assertEqual(bypass["packed_routes"][0]["blocks_entered"], {"0": 1})

    def test_named_chinese_and_compiled_lines_map_actual_audio_slots(self):
        dialogue = (
            "0–3 秒：动作描述。\n"
            "小岚（内心独白）：先等等。\n"
            "3–7 秒：动作描述。\n"
            "Within this shot, 林川 is the speaker for this exact line: <d>说吧。</d>. Listeners stay silent.\n"
            "7–11 秒：台词（小岚）：<d>好的。</d>\nPerformance: Keep the scene continuous."
        )
        binding = "小岚 = <Audio 2>；林川使用 <Audio 1> 作为音色\n"
        expected = [(0, 3, "B"), (3, 7, "A"), (7, 11, "B")]
        self.assertEqual(parse_turns(binding + dialogue), expected)
        self.assertEqual(parse_turns(binding.replace("Audio 2", "Audio 0")
                                    .replace("Audio 1", "Audio 2").replace("Audio 0", "Audio 1") + dialogue),
                         [(0, 3, "A"), (3, 7, "B"), (7, 11, "A")])
        original = Model()
        routed, = PPCNativeSpeakerWindows().apply(original, binding + dialogue)
        self.assertIsNot(routed, original)
        self.assertFalse(original.patches)
        self.assertEqual(len(routed.patches), 2)

    def test_named_english_windows_and_legacy_three_turn_order(self):
        prompt = ("<Audio 1> = Jo\nSam (voice: <Audio 2>)\n"
                  "from 00:00.000 to 00:01.250:\nJo (inner monologue): Take a breath.\n"
                  "1.250–2.5 seconds: Within this shot, Sam is the speaker for this exact line: <d>Ready?</d>")
        self.assertEqual(parse_turns(prompt), [(0, 1.25, "A"), (1.25, 2.5, "B")])
        legacy = "\n".join((B, A, B))
        legacy = legacy.replace("0:00.075, finishes by 0:00.10", "0:00.00, finishes by 0:00.025", 1)
        self.assertEqual([role for _, _, role in parse_turns(legacy)], ["B", "A", "B"])

    def test_ambiguous_named_scripts_keep_original_model(self):
        text = ("0–2 秒：\n台词（甲）：<d>你好。</d>\n"
                "2–4 秒：\n台词（乙）：<d>再见。</d>")
        aliases = "甲=<Audio 1>\n乙=<Audio 2>\n"
        cases = (
            text,
            aliases + text.replace("2–4 秒：\n", ""),
            aliases + text.replace("2–4", "0–2"),
            aliases + text.replace("2–4", "1–4"),
            aliases + text.replace("台词（乙）", "旁白"),
            aliases + text + "\n[Shot 3]\n甲：没有时间。",
            aliases + text + "\n[Shot 3] 甲：没有时间。",
            aliases + text + "\n<d>额外台词。</d>",
            aliases + "甲=<Audio 2>\n" + text,
            aliases.replace("Audio 2", "Audio 1") + text,
        )
        for prompt in cases:
            with self.subTest(prompt=prompt):
                original = Model()
                self.assertIsNone(parse_turns(prompt))
                self.assertIs(PPCNativeSpeakerWindows().apply(original, prompt)[0], original)
                self.assertFalse(original.patches)

    def test_cfg_bypass_preserves_original_attention_and_reports_the_reason(self):
        reference_layouts = {
            count: SimpleNamespace(segments=tuple((i, i + 1, "ref_audio") for i in range(count)))
            for count in (0, 1, 2)
        }
        cases = (
            ([1], 0, "negative_condition"),
            ([1], 2, "negative_condition"),
            ([0, 1], 2, "mixed_conditions"),
            ([1, 0], 0, "mixed_conditions"),
            (None, 2, "unknown_condition"),
            ([], 2, "unknown_condition"),
            ([False], 2, "unknown_condition"),
            ([0], 0, "positive_without_two_audio_references"),
            ([0], 1, "positive_without_two_audio_references"),
        )
        for model_class in (Model, SageModel):
            model, = PPCNativeSpeakerWindows().apply(model_class(), PROMPT, diagnose_sampling=True)
            patch = model.patches["double_block", 0]
            observe = model.model_options["model_function_wrapper"]
            for flags, count, reason in cases:
                with self.subTest(model=model_class.__name__, flags=flags, count=count):
                    options = {"cond_or_uncond": flags, "optimized_attention_override": object()}
                    attention = object()
                    args = {"layout": reference_layouts[count], "transformer_options": options,
                            "attention": attention}
                    result = object()

                    def original(actual):
                        self.assertIs(actual, args)
                        self.assertIs(actual["transformer_options"], options)
                        self.assertIs(actual["attention"], attention)
                        return result

                    with self.assertLogs(level="WARNING") as records:
                        output = observe(lambda *unused: patch(args, {"original_block": original}), {
                            "input": None, "timestep": None, "c": {}, "cond_or_uncond": flags,
                        })
                    self.assertIs(output, result)
                    evidence = json.loads(records.output[0].split(".sampling.v1 ", 1)[1])
                    self.assertFalse(evidence["route_called"])
                    self.assertEqual(evidence["bypass_reasons"], {reason: 1})

    def test_negative_uses_the_models_sage_forward_without_injecting_a_replacement(self):
        original = SageModel()
        model, = PPCNativeSpeakerWindows().apply(original, PROMPT)
        layout = SimpleNamespace(segments=((0, 1, "text"), (1, 5, "audio")))
        patch = model.patches["double_block", 0]
        tensor = torch.zeros((1, 5, 1, 2))
        args = {"layout": layout, "transformer_options": {"cond_or_uncond": [1]}}

        def native_block(call):
            self.assertNotIn("attention", call)
            return model.forward([tensor.clone() for _ in range(3)])

        output = patch(args, {"original_block": native_block})
        torch.testing.assert_close(output, tensor)
        self.assertEqual(model.attention.forward_calls, 1)
        self.assertEqual(original.attention.forward_calls, 0)


class IsolationTests(unittest.TestCase):
    def test_requires_explicit_dual_timing(self):
        node = PPCNativeSpeakerCapture()
        self.assertFalse(node.INPUT_TYPES()["optional"]["seal_references"][1]["default"])
        with self.assertRaises(ValueError):
            node.capture(SageModel(), "", seal_references=True)
        with self.assertRaises(ValueError):
            node.capture(SageModel(), PROMPT, seal_references=True, single_reference_role="A")

    def test_multilayer_reference_relay(self):
        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=15, segments=(
            (0, 1, "text"), (1, 3, "ref_audio"), (3, 4, "ref_audio"),
            (4, 14, "audio"), (14, 15, "video")))
        args = {"layout": layout, "transformer_options": {"cond_or_uncond": [0]}}
        source = torch.randn(1, 15, 9, 3, generator=torch.Generator().manual_seed(17)) * .1
        for enabled in (False, True):
            clone, report = PPCNativeSpeakerCapture().capture(
                SageModel(), PROMPT, seal_references=enabled)
            patch = clone.patches["double_block", 0]
            self.assertEqual(json.loads(report.to_json()).get("reference_isolation"),
                             "sealed_v1" if enabled else None)

            def step(x):
                def block(params):
                    return params["attention"]([x.clone() for _ in range(3)],
                                               transformer_options=params["transformer_options"])
                return patch(args, {"original_block": block}).reshape_as(x)

            for ref, own in (([1, 2], [5, 10]), ([3], [7, 12])):
                other = [i for i in range(4, 14) if i not in own]
                a, b = source.clone(), source.clone()
                b[:, ref] += .75
                for layer in range(4):
                    a, b = step(a), step(b)
                    delta = (a - b).abs()
                    self.assertGreater(delta[:, own].min().item(), 0)
                    self.assertEqual(delta[:, other].max().item() == 0, enabled or layer == 0)
                    if enabled:
                        neutral_or_other = [i for i in range(15) if i not in ref + own]
                        self.assertEqual(delta[:, neutral_or_other].max().item(), 0)


class SpeakerWeightTests(unittest.TestCase):
    def test_defaults_and_rejections(self):
        node = PPCNativeSpeakerCapture()
        for slot in (1, 2):
            self.assertEqual(node.INPUT_TYPES()["optional"][f"voice_weight_{slot}"][1]["default"], 1)
        for bad in (True, 0, -1, 5, 2.5, "2"):
            with self.assertRaises(ValueError):
                node.capture(SageModel(), PROMPT, voice_weight_2=bad)
        for extra in ({"seal_references": True}, {"single_reference_role": "A"}):
            with self.assertRaises(ValueError):
                node.capture(SageModel(), PROMPT, voice_weight_1=2, **extra)
        with self.assertRaises(ValueError):
            node.capture(SageModel(), "", voice_weight_2=2)

    def test_weighted_sage_matches_explicit_log_bias(self):
        import math
        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=15, segments=(
            (0, 1, "text"), (1, 3, "ref_audio"), (3, 4, "ref_audio"),
            (4, 14, "audio"), (14, 15, "video")))
        gen = torch.Generator().manual_seed(91)
        qkv = [torch.randn(1, 15, 9, 3, generator=gen) for _ in range(3)]
        args = {"layout": layout, "transformer_options": {"cond_or_uncond": [0]}}
        ctx = {"input": None, "timestep": None, "c": {}, "cond_or_uncond": [0]}
        swapped = PROMPT.replace("Audio 1", "Audio X").replace("Audio 2", "Audio 1").replace("Audio X", "Audio 2")
        for text, slots in ((PROMPT, [1, 2]), (swapped, [2, 1])):
            for weights in ((1, 1), (1, 3), (2, 4), (4, 2)):
                clone, report = PPCNativeSpeakerCapture().capture(
                    SageModel(), text, head_tile=8, voice_weight_1=weights[0], voice_weight_2=weights[1])
                patch = clone.patches["double_block", 0]

                def block(params):
                    return params["attention"]([v.clone() for v in qkv],
                                               transformer_options=params["transformer_options"])

                def predict(*_):
                    return patch(args, {"original_block": block})

                actual = clone.model_options["model_function_wrapper"](predict, ctx)
                bias = torch.zeros(15, 15)
                bias[4:14, 1:4] = -torch.inf
                for row, slot in zip([5, 7, 10, 12], slots * 2):
                    col = slice(1, 3) if slot == 1 else slice(3, 4)
                    bias[row, col] = math.log(weights[slot - 1])
                expected = torch.nn.functional.scaled_dot_product_attention(
                    *(v.transpose(1, 2) for v in qkv), attn_mask=bias).transpose(1, 2)
                torch.testing.assert_close(actual, expected)
                info = json.loads(report.to_json())["packed_routes"][0]
                if weights == (1, 1):
                    self.assertNotIn("weight_mode", info)
                else:
                    self.assertEqual(info["weight_mode"], "speaker_kv_v1")
                    self.assertEqual([x["voice_weight"] for x in info["windows"]],
                                     [None, weights[slots[0]-1], None, weights[slots[1]-1], None])
                    self.assertTrue(all(x["applications"] == 1 for x in info["windows"]))


class OwnerReadTests(unittest.TestCase):
    def test_switch_and_rejections(self):
        node = PPCNativeSpeakerCapture()
        self.assertFalse(node.INPUT_TYPES()["optional"]["owner_reads_only"][1]["default"])
        for text, flag in ((PROMPT, 1), ("", True)):
            with self.assertRaises(ValueError):
                node.capture(SageModel(), text, owner_reads_only=flag)
        with self.assertRaises(ValueError):
            node.capture(SageModel(), PROMPT, seal_references=True, owner_reads_only=True)

    def test_single_owner_both_channels(self):
        from yunlu_nodes.native_speaker_windows.speaker_attention import build_speaker_attention
        for owner in ("A", "B"):
            layout = SimpleNamespace(signature=(1, 1, 2, 2, 3), seq_len=12,
                                     segments=((0, 2, "text"), (2, 4, "ref_audio"),
                                               (4, 10, "audio"), (10, 12, "video")))
            windows = [VoiceWindow(i, i+1, role) for i, role in enumerate(("A", None, "B"))]
            route = build_speaker_attention(layout, windows, (owner,), owner_reads_only=True)
            seen = []
            for scope, rows in route.queries.items():
                keys = {x for lo, hi in route.allowed[scope] for x in range(lo, hi)}
                for row in rows:
                    for i in range(row.start, row.stop):
                        seen.append(i)
                        if i in (2, 3):
                            self.assertEqual(keys, {2, 3})
                        else:
                            self.assertTrue(set(range(4, 12)) <= keys)
                            allowed = i in ((4, 7) if owner == "A" else (6, 9))
                            self.assertEqual(keys & {2, 3}, {2, 3} if allowed else set())
            self.assertEqual(sorted(seen), list(range(12)))

    def test_owner_only_sage_matches_explicit_bias(self):
        import math
        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=15, segments=(
            (0, 1, "text"), (1, 3, "ref_audio"), (3, 4, "ref_audio"),
            (4, 14, "audio"), (14, 15, "video")))
        gen = torch.Generator().manual_seed(91)
        qkv = [torch.randn(1, 15, 9, 3, generator=gen) for _ in range(3)]
        args = {"layout": layout, "transformer_options": {"cond_or_uncond": [0]}}
        ctx = {"input": None, "timestep": None, "c": {}, "cond_or_uncond": [0]}
        swapped = PROMPT.replace("Audio 1", "Audio X").replace("Audio 2", "Audio 1").replace("Audio X", "Audio 2")
        for text, slots in ((PROMPT, [1, 2]), (swapped, [2, 1])):
            for weights in ((1, 1), (1, 3), (2, 4), (4, 2)):
                clone, report = PPCNativeSpeakerCapture().capture(
                    SageModel(), text, head_tile=8, owner_reads_only=True, voice_weight_1=weights[0], voice_weight_2=weights[1])
                patch = clone.patches["double_block", 0]

                def block(params):
                    return params["attention"]([v.clone() for v in qkv],
                                               transformer_options=params["transformer_options"])

                def predict(*_):
                    return patch(args, {"original_block": block})

                actual = clone.model_options["model_function_wrapper"](predict, ctx)
                bias = torch.zeros(15, 15)
                bias[:, 1:4] = -torch.inf
                bias[1:4, :] = -torch.inf
                bias[1:3, 1:3] = 0
                bias[3, 3] = 0
                self.assertEqual(json.loads(report.to_json())["reference_isolation"], "owner_reads_v1")
                for row, slot in zip([5, 7, 10, 12], slots * 2):
                    col = slice(1, 3) if slot == 1 else slice(3, 4)
                    bias[row, col] = math.log(weights[slot - 1])
                expected = torch.nn.functional.scaled_dot_product_attention(
                    *(v.transpose(1, 2) for v in qkv), attn_mask=bias).transpose(1, 2)
                torch.testing.assert_close(actual, expected)
                info = json.loads(report.to_json())["packed_routes"][0]
                if weights == (1, 1):
                    self.assertNotIn("weight_mode", info)
                else:
                    self.assertEqual(info["weight_mode"], "speaker_kv_v1")
                    self.assertEqual([x["voice_weight"] for x in info["windows"]],
                                     [None, weights[slots[0]-1], None, weights[slots[1]-1], None])
                    self.assertTrue(all(x["applications"] == 1 for x in info["windows"]))

    def test_single_reference_weight_matches_explicit_bias(self):
        import math

        layout = SimpleNamespace(signature=(1, 1, 2, 2, 5), seq_len=14, segments=(
            (0, 1, "text"), (1, 3, "ref_audio"), (3, 13, "audio"), (13, 14, "video")))
        gen = torch.Generator().manual_seed(91)
        qkv = [torch.randn(1, 14, 9, 3, generator=gen) for _ in range(3)]
        args = {"layout": layout, "transformer_options": {"cond_or_uncond": [0]}}
        ctx = {"input": None, "timestep": None, "c": {}, "cond_or_uncond": [0]}
        for owner in ("A", "B"):
            lines = [line.replace("with <Audio 2>", "with <Audio 1>") if line.startswith(owner)
                     else line.replace("with <Audio 1>", "without a voice reference").replace(
                         "with <Audio 2>", "without a voice reference") for line in (A, B)]
            prompt = "\n".join(lines)
            node = PPCNativeSpeakerCapture()
            with self.assertRaises(ValueError):
                node.capture(SageModel(), prompt, single_reference_role=owner, voice_weight_1=2)
            with self.assertRaises(ValueError):
                node.capture(SageModel(), prompt, single_reference_role=owner,
                             owner_reads_only=True, voice_weight_2=2)
            for weight in range(1, 5):
                clone, report = node.capture(SageModel(), prompt, single_reference_role=owner,
                                             owner_reads_only=True, voice_weight_1=weight, head_tile=8)
                patch = clone.patches["double_block", 0]

                def block(params):
                    return params["attention"]([v.clone() for v in qkv],
                                               transformer_options=params["transformer_options"])

                def predict(*_):
                    return patch(args, {"original_block": block})

                actual = clone.model_options["model_function_wrapper"](predict, ctx)
                bias = torch.zeros(14, 14)
                bias[:, 1:3] = -torch.inf
                bias[1:3, :] = -torch.inf
                bias[1:3, 1:3] = 0
                for row in ((4, 9) if owner == "A" else (6, 11)):
                    bias[row, 1:3] = math.log(weight)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    *(v.transpose(1, 2) for v in qkv), attn_mask=bias).transpose(1, 2)
                torch.testing.assert_close(actual, expected)
                pack = json.loads(report.to_json())["packed_routes"][0]
                self.assertEqual(pack["references"][owner]["audio_slot"], 1)
                for w in pack["windows"]:
                    self.assertEqual(w.get("voice_weight"),
                                     weight if weight > 1 and w["role"] == owner else None)
