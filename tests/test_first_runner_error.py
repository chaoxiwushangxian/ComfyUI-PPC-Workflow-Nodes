import json
import unittest

from ppc_workflow_nodes.adapter import build_adapter_result
from ppc_workflow_nodes.auto_duration_timing import run_duration_estimate, run_timing_hints
from ppc_workflow_nodes.parser import build_parser_result, run_parser

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from ppc_workflow_nodes.first_error import PPCRequireRunnerSuccess, STAGES
from ppc_workflow_nodes.guard import public_reason
from ppc_workflow_nodes.fixed_text_nodes import PPCFixed500050


class FirstRunnerErrorTest(unittest.TestCase):
    def test_clock_plan_errors_stop_before_next_reader(self):
        self.assertEqual(STAGES[-2:], ("500030", "500031"))
        node = PPCRequireRunnerSuccess()
        for source in STAGES[-2:]:
            self.assertEqual(node.run("{}", False, source), ("{}",))
            with self.assertRaises(ValueError) as error:
                node.run("AssertionError: total_over120: secret", True, source)
            self.assertIn("node=" + source, str(error.exception))
            self.assertIn("total_over120", str(error.exception))
            self.assertIn("120秒", str(error.exception))
            self.assertNotIn("secret", str(error.exception))
            with self.assertRaises(ValueError) as unknown:
                node.run("ValueError: secret", True, source)
            self.assertNotIn("secret", str(unknown.exception))
        with self.assertRaisesRegex(ValueError, "invalid_source_node"):
            node.run("{}", False, "500032")

    def test_four_second_floor_preserves_first_visual_cut(self):
        from ppc_workflow_nodes.auto_duration_plan import build_frame_grid, build_without_voice_plan

        shots = [{"shot": i, "visual_only": True, "source_blocks": [], "text": ""} for i in range(2)]
        native = json.dumps({"schema": "rh-native-source-v1", "mode": "without_voice",
                             "rows": [], "shots": shots})
        for seconds, expected in [((2, 1.9), [48, 48]), ((1, 1), [24, 72])]:
            windows = [{"shot": i, "source_blocks": [], "estimated_seconds": duration,
                        "silence_seconds": duration, "speech_seconds": 0, "tail_seconds": 0,
                        "rows": [], "frames": 56 if duration > 1 else 39}
                       for i, duration in enumerate(seconds)]
            opts = {"duration_mode": "自动时长", "selected_seconds": 4, "require_authored_silent_hold": True,
                    "duration_estimate": {"_native_windows_pending": windows, "fallback_reasons": [],
                                          "decision": "estimate_applied"}}
            grid = build_frame_grid(native, json.dumps(opts))
            result = build_without_voice_plan(native, json.dumps(grid))
            self.assertEqual(result["output_frames"], 96)
            self.assertEqual([s["keep_count"] for s in result["segments"]], expected)
            self.assertEqual(result["segments"][1]["output_start"], expected[0])
            for segment in result["segments"]:
                self.assertGreaterEqual(segment["model_frames"], segment["keep_count"])
                self.assertEqual((segment["model_frames"] - 5) % 17, 0)

    def test_unanchored_visual_hold_does_not_inherit_the_next_absolute_clock(self):
        source = ("subject_definitions:\n<Subject 1> is the host from <Picture 1>.\n"
                  "detailed_description:\n[Shot 1]\n<Subject 1> says: <d>[Chinese]你好。</d>\n"
                  "[Shot 2]\nThe camera shows the empty table.\n"
                  "[Shot 3]\n<Subject 1> says: <d>[Chinese]再见。</d>\n"
                  "overall_soundscape:\nQuiet room tone.")
        plan = build_parser_result(json.dumps({"prompt": source, "images": [1]}))
        plan["shots"][2]["authored_start"] = 24
        options = json.dumps({"duration_mode": "自动时长", "require_authored_silent_hold": True})
        msg, _, failed = run_timing_hints(json.dumps(plan), options)
        self.assertTrue(failed)
        self.assertIn("silent_hold_without_duration: shot=2", msg)
        plan["shots"][1]["body"] += " 本镜无对白，停留 2 秒。"
        result, _, failed = run_timing_hints(json.dumps(plan), options)
        self.assertFalse(failed, result)
        self.assertEqual(json.loads(result)["prompt_timing_hints"]["shots"][1]["visual_seconds"], 2)
        plan["shots"][0]["authored_end"] = 22
        plan["shots"][1]["body"] = "The camera shows the empty table."
        result, _, failed = run_timing_hints(json.dumps(plan), options)
        self.assertFalse(failed, result)
        self.assertEqual(json.loads(result)["prompt_timing_hints"]["shots"][1]["visual_seconds"], 2)

    def test_registered_and_passes_success_through(self):
        name = "PPCRequireRunnerSuccess"
        node = NODE_CLASS_MAPPINGS[name]
        self.assertIs(node, PPCRequireRunnerSuccess)
        self.assertIn(name, NODE_DISPLAY_NAME_MAPPINGS)
        required = node.INPUT_TYPES()["required"]
        self.assertEqual(tuple(required), ("result_text", "has_error", "source_node"))
        self.assertEqual(required["source_node"], (list(STAGES),))
        self.assertEqual(len(STAGES), 25)
        self.assertIn("720003", STAGES)
        self.assertIn("414013", STAGES)
        self.assertIn("7801602", STAGES)
        self.assertEqual(node().run(' {"value": 1} ', False, "500024"), (' {"value": 1} ',))

    def test_mixed_native_auto_reports_only_an_unresolved_silent_shot(self):
        flags = "false,true,true,true,true,true,true,true,true|true,true,true|true,true,true|30"
        script = (
            "subject_definitions:\n<Subject 1> is the host from <Picture 1>.\n"
            "detailed_description:\n[Shot 1]\n<Subject 1> speaks: <d>[Chinese]大家好。</d>\n"
            "[Shot 2]\nThe camera shows the sign from <Picture 1>. No person is visible.\n"
            "overall_soundscape:\nOnly quiet room tone."
        )

        def prepare(source, mode="自动时长", strict=True):
            env = build_adapter_result(source, flags)
            plan = build_parser_result(env["parser_input"], scene_scope_contract=True)
            self.assertEqual(plan["mode"], "without_voice")
            options = {"duration_mode": mode, "selected_seconds": 30, "require_authored_silent_hold": strict}
            return run_timing_hints(json.dumps(plan), json.dumps(options))

        result, _, has_error = prepare(script)
        self.assertTrue(has_error)
        with self.assertRaisesRegex(ValueError, "第 2 镜缺少可用的时长"):
            PPCRequireRunnerSuccess().run(result, has_error, "720003")
        multiple = script.replace(
            "overall_soundscape:",
            "[Shot 3]\nThe unoccupied corridor from <Picture 1> is visible.\noverall_soundscape:",
        )
        result, _, has_error = prepare(multiple)
        self.assertTrue(has_error)
        with self.assertRaisesRegex(ValueError, "第 2、3 镜缺少可用的时长"):
            PPCRequireRunnerSuccess().run(result, has_error, "720003")
        for hold in ("Hold for 2 seconds.", "本镜无对白，停留 2 秒。", "停留 2 秒。"):
            repaired = script.replace("No person is visible.", "No person is visible. " + hold)
            result, _, has_error = prepare(repaired)
            self.assertFalse(has_error, result)
            self.assertEqual(json.loads(result)["prompt_timing_hints"]["shots"][1]["visual_seconds"], 2)
        quantified = script.replace("No person is visible.", "No person is visible. 本镜无对白，停留 4 秒。")
        speaking_end = quantified.replace(
            "overall_soundscape:", "[Shot 3]\n<Subject 1> speaks: <d>[Chinese]下次再见。</d>\n"
            "His lips then close naturally as the brief final frame holds.\noverall_soundscape:")
        hints, _, failed = prepare(speaking_end)
        self.assertFalse(failed, hints)
        envelope = build_adapter_result(speaking_end, flags)
        native = build_parser_result(envelope["parser_input"], scene_scope_contract=True)
        estimate, _, failed = run_duration_estimate(json.dumps(native), hints)
        self.assertFalse(failed, estimate)
        parsed = json.loads(estimate)
        self.assertEqual(parsed["duration_estimate"]["shots"][-1]["tail_seconds"], 0.5)
        self.assertEqual(parsed["duration_estimate"]["shots"][1]["silence_seconds"], 4)
        self.assertEqual(parsed["duration_estimate"]["decision"], "estimate_applied")
        longer_hold = speaking_end.replace("the brief final frame holds", "the final frame holds for a while")
        hints, _, failed = prepare(longer_hold)
        self.assertFalse(failed, hints)
        envelope = build_adapter_result(longer_hold, flags)
        native = build_parser_result(envelope["parser_input"], scene_scope_contract=True)
        estimate, _, failed = run_duration_estimate(json.dumps(native), hints)
        self.assertFalse(failed, estimate)
        self.assertEqual(json.loads(estimate)["selected_seconds"], 30)
        for args in (("自定义时长", True), ("自动时长", False)):
            result, _, has_error = prepare(script, *args)
            self.assertFalse(has_error, result)
            self.assertIn("visual_only_duration_unknown", json.loads(result)["prompt_timing_hints"]["errors"])

    def test_failure_keeps_first_node_and_known_code(self):
        node = PPCRequireRunnerSuccess()
        with self.assertRaises(ValueError) as raised:
            node.run("AssertionError: silent_hold_without_duration: private detail", True, "500024")
        diagnostic, hint = str(raised.exception).splitlines()
        self.assertEqual(diagnostic, "PPC_FIRST_ERROR node=500024 type=AssertionError silent_hold_without_duration")
        self.assertIn("有一个无对白镜头缺少可用的时长", hint)
        self.assertNotIn("private detail", hint)

    def test_hint_identifies_the_failed_shot_and_masks_extra_context(self):
        node = PPCRequireRunnerSuccess()
        for detail, expected in (
            ("shot=7", "第 7 镜"),
            ("shot=2,8,9", "第 2、8、9 镜"),
            ("shot=7: private detail", "有一个无对白镜头"),
            ("shot=2,8: private detail", "有一个无对白镜头"),
        ):
            with self.subTest(detail=detail), self.assertRaises(ValueError) as raised:
                node.run(f"AssertionError: silent_hold_without_duration: {detail}", True, "500024")
            message = str(raised.exception)
            self.assertIn(expected, message)
            self.assertIn("本镜无对白，停留 2 秒", message)
            self.assertNotIn("private detail", message)

    def test_shot_number_errors_name_the_missing_or_standalone_shot(self):
        for numbers, expected in (
            ([4], "当前稿件只识别到第 4 镜。若只生成这一镜，请将它改为第 1 镜。"),
            ([2], "当前稿件只识别到第 2 镜。"),
            ([1, 3, 5], "当前稿件缺少第 2、4 镜。"),
            ([1, 1, 2], "当前稿件存在重复镜头编号。"),
            ([2, 1], "请从镜头 1 开始按顺序连续编号。"),
        ):
            with self.subTest(numbers=numbers):
                source = "detailed_description:\n" + "".join(
                    f"[Shot {number}]\nThe host shows the product.\n" for number in numbers
                )
                result, _, failed = run_parser(json.dumps({"prompt": source}))
                self.assertTrue(failed, result)
                with self.assertRaises(ValueError) as raised:
                    PPCRequireRunnerSuccess().run(result, failed, "500009")
                self.assertIn(expected, str(raised.exception))
                self.assertIn(expected, public_reason(result, "parser"))

        result, _, failed = run_parser(json.dumps({
            "prompt": "detailed_description:\n[Shot 1]\nThe host shows the product."
        }))
        self.assertFalse(failed, result)
        self.assertEqual(len(json.loads(result)["shots"]), 1)

        invalid_detail = "AssertionError: shot_order_invalid: shots=4,private detail"
        public = public_reason(invalid_detail, "parser")
        self.assertIn("请从镜头 1 开始按顺序连续编号", public)
        self.assertNotIn("private detail", public)

    def test_reuses_actionable_hints_for_known_input_errors(self):
        node = PPCRequireRunnerSuccess()
        for source, error, hint in (
            ("500000", "ValueError: missing_reference", "对应编号槽位"),
            ("500009", "AssertionError: dialogue_tag_boundaries", "<d> 和 </d>"),
            ("500024", "AssertionError: invalid_silent_hold", "结束时间晚于开始时间"),
        ):
            with self.subTest(error=error), self.assertRaises(ValueError) as raised:
                node.run(error, True, source)
            self.assertIn(hint, str(raised.exception))

    def test_invalid_shot_clock_has_actionable_hint(self):
        node = PPCRequireRunnerSuccess()
        for body in ("4 to 2 seconds, show the counter.", "At 0:69, show the counter."):
            source = json.dumps({"schema": "rh-native-source-v1", "shots": [{"body": body}]})
            error, _, failed = PPCFixed500050().run(source)
            self.assertTrue(failed, error)
            with self.subTest(body=body), self.assertRaises(ValueError) as raised:
                node.run(error, failed, "500050")
            diagnostic, hint = str(raised.exception).splitlines()
            self.assertEqual(diagnostic, "PPC_FIRST_ERROR node=500050 type=AssertionError invalid_authored_clock")
            self.assertIn("结束时间晚于开始时间", hint)
            self.assertNotIn(body, hint)

    def test_post_generation_repeat_stops_delivery_with_a_retry_hint(self):
        node = PPCRequireRunnerSuccess()
        original = '{"delivered_frames":200}'
        self.assertEqual(node.run(original, False, "982064522"), (original,))
        with self.assertRaises(ValueError) as raised:
            node.run("ValueError: unwritten_final_line_repeat: private dialogue", True, "982064522")
        diagnostic, hint = str(raised.exception).splitlines()
        self.assertEqual(diagnostic, "PPC_FIRST_ERROR node=982064522 type=ValueError unwritten_final_line_repeat")
        self.assertIn("请重试", hint)
        self.assertNotIn("private dialogue", hint)

    def test_unknown_type_or_detail_cannot_be_echoed(self):
        node = PPCRequireRunnerSuccess()
        for message, flag, kind in (
            ("RuntimeError: https://example.invalid/private", True, "RuntimeError"),
            ("PrivateOrderError: customer script", True, "RunnerError"),
            (None, None, "RunnerError"),
        ):
            with self.subTest(kind=kind), self.assertRaises(ValueError) as raised:
                node.run(message, flag, "500009")
            self.assertEqual(str(raised.exception), f"PPC_FIRST_ERROR node=500009 type={kind}")
        with self.assertRaisesRegex(ValueError, "^PPC_FIRST_ERROR: invalid_source_node$"):
            node.run("{}", False, "400232")
