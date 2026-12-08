import json
import unittest

from ppc_workflow_nodes.adapter import build_adapter_result
from ppc_workflow_nodes.auto_duration_text import build_clip_timing, build_duration_projection
from ppc_workflow_nodes.first_error import PPCRequireRunnerSuccess
from ppc_workflow_nodes.fixed_text_nodes import PPCFixed762001, _fixed_414013
from yunlu_nodes.submitted_take_plan import PPCSubmittedTakePlan
from yunlu_nodes.text_only_authored_takes import plan_text_only_authored_takes


def compile_case(lengths, *, enable=True, mode="自定义时长", extra="", with_image=False):
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    rows = ["【设定】两人隔着柜台站立，同一只碟子全程保留。"]
    for index, (left, right) in enumerate(zip(starts, starts[1:]), 1):
        role = "摊主，画外同期对白" if index == 2 else "女客，画内对白"
        rows.append(
            f"镜头{index}｜时长：{left}–{right}秒\n"
            f"台词旁白（{role}）：\"台词{index}。\"\n"
            "与原视频一致性：碟子留在柜台。\n"
            + (extra if index == 1 else "")
        )
    source = "\n\n".join(rows)
    total = starts[-1]
    image_flags = ("False," if with_image else "True,") + ",".join(["True"] * 8)
    envelope = build_adapter_result(source, f"{image_flags}|true,true,true|true,true,true|{total}")
    native = {"schema": "rh-native-plan-v1", "mode": "without_voice", "max_seconds": 60,
              "count": 1, "segments": [{"prompt": "formal fallback", "native_audio": True}],
              "requested_seconds": total}
    result, active = PPCSubmittedTakePlan().apply(
        json.dumps(native), json.dumps(envelope), enabled=True,
        duration_mode=mode, plan_text_only_authored_30=enable)
    return json.loads(result), active, native, envelope


class AuthoredTextOnlyTakesTest(unittest.TestCase):
    def test_short_and_exact_boundary(self):
        for lengths, expected in (((5, 8, 7), (480, 481)), ((10, 10, 9.958), (719, 719))):
            with self.subTest(lengths=lengths):
                result, active, _, _ = compile_case(lengths)
                self.assertTrue(active)
                self.assertEqual(result["count"], 1)
                [take] = result["segments"]
                self.assertEqual((take["keep_count"], take["model_frames"]), expected)
                self.assertEqual([x["dialogue"][0]["placement"] for x in take["authored_shots"]],
                                 ["on-screen", "off-screen", "on-screen"])
                self.assertEqual(take["prompt"].count("<d>[Chinese]台词2。</d>"), 1)
                encoded = json.dumps(take)
                planned = json.dumps({"mode": "without_voice",
                                      "duration_estimate": {"budget_sufficient": True}})
                self.assertEqual(build_duration_projection(encoded, planned), take)
                self.assertEqual(build_clip_timing(encoded, planned, preserve_on_camera_order=True), take)
                text, _, error = PPCFixed762001().run(encoded, "{}")
                self.assertFalse(error)
                delivery = json.loads(text)
                self.assertEqual(delivery["render_frames"], expected[1])
                self.assertEqual(delivery["delivered_frames"], expected[0])
                self.assertEqual(delivery["crop_enabled"], expected[0] != expected[1])
                self.assertEqual(take["protect_group_audio_crop"], expected[0] != expected[1])

    def test_spoken_text_only_crop_requires_safe_raw_audio_boundary(self):
        result, _, _, _ = compile_case((5, 8, 7))
        [take] = result["segments"]
        self.assertTrue(take["exact_group_delivery_clock"])
        args = (json.dumps([480, 20, 32000]), json.dumps(take))
        _, _, failed = _fixed_414013(*args, raw_group_vad="1-2,8-9,16-19.75")
        self.assertFalse(failed)
        for vad, reason in (("", "grouped_speech_boundary_unverified"),
                            ("1-2,8-9,16-20.04", "grouped_speech_near_cut")):
            with self.subTest(vad=vad):
                text, _, failed = _fixed_414013(*args, raw_group_vad=vad)
                self.assertTrue(failed)
                with self.assertRaisesRegex(ValueError, f"node=414013 type=ValueError {reason}"):
                    PPCRequireRunnerSuccess().run(text, failed, "414013")

    def test_camera_edit_times_are_local_to_each_generated_segment(self):
        short, _, _, _ = compile_case((5, 8, 7))
        [take] = short["segments"]
        self.assertIn("exact elapsed times in seconds: 5.000, 13.000.", take["prompt"])
        self.assertIn("keep the speaker's face and mouth outside the frame", take["prompt"])
        one_shot, _, _, _ = compile_case((20,))
        self.assertNotIn("Edit between", one_shot["segments"][0]["prompt"])

        long, _, _, _ = compile_case((10, 10, 9, 11))
        first, second = long["segments"]
        self.assertIn("exact elapsed times in seconds: 10.000.", first["prompt"])
        self.assertIn("exact elapsed times in seconds: 9.000.", second["prompt"])

    def test_explicit_speech_cue_preserves_action_order_inside_the_camera_window(self):
        _, _, native, envelope = compile_case((5, 8, 7))
        marker = '台词旁白（摊主，画外同期对白）："台词2。"'
        for cue in ("她开口说明，", "她暂不许开口说明，"):
            with self.subTest(cue=cue):
                source = envelope["raw"].replace(marker, f"人物动作：拉开活结。{cue}再把桂花倒进碟里。\n{marker}")
                result = plan_text_only_authored_takes(native, {**envelope, "raw": source}, "自定义时长")
                [take] = result["segments"]
                prompt = take["prompt"]
                spoken = "<d>[Chinese]台词2。</d>"
                self.assertEqual(prompt.count(spoken), 1)
                self.assertLess(prompt.index("拉开活结"), prompt.index(spoken))
                if cue == "她开口说明，":
                    self.assertLess(prompt.index(spoken), prompt.index("再把桂花倒进碟里"))
                else:
                    self.assertLess(prompt.index("再把桂花倒进碟里"), prompt.index(spoken))

    def test_post_line_silence_is_scoped_to_shots_without_authored_carryover(self):
        result, _, _, _ = compile_case((5, 8, 7), extra="\u53f0\u8bcd\u5ef6\u7eed\u5230\u4e0b\u4e00\u955c\u3002")
        prompt = result["segments"][0]["prompt"]
        first, later = prompt.partition("[Shot 2]")[::2]
        self.assertNotIn("leave the remaining action", first)
        self.assertEqual(later.count("leave the remaining action"), 2)
        self.assertEqual(prompt.count("<d>"), 3)

    def test_long_uses_authored_cuts_and_keeps_only_assigned_turns(self):
        for lengths in ((10, 10, 10), (12, 10, 8.042), (10, 10, 10, 10)):
            with self.subTest(lengths=lengths):
                result, active, _, _ = compile_case(lengths)
                self.assertTrue(active)
                self.assertEqual(result["count"], 2)
                self.assertEqual(sum(take["keep_count"] for take in result["segments"]), result["output_frames"])
                self.assertTrue(all(take["model_frames"] <= 719 for take in result["segments"]))
                self.assertIn("carry forward this authored state", result["segments"][1]["prompt"])
                self.assertIn("Do not replay earlier actions or lines.", result["segments"][1]["prompt"])
                self.assertNotIn("Do not replay earlier actions", result["segments"][0]["prompt"])
                for index in range(1, len(lengths) + 1):
                    marker = f"<d>[Chinese]台词{index}。</d>"
                    self.assertEqual(sum(take["prompt"].count(marker) for take in result["segments"]), 1)

    def test_carryover_retains_completed_state_without_repeating_previous_shot_actions(self):
        _, _, native, env = compile_case((10, 10, 9, 11))
        env["raw"] = env["raw"].replace(
            "与原视频一致性：碟子留在柜台。", "与原视频一致性：桂花留在碟中；第二只布袋的移动发生在本镜。")
        result = plan_text_only_authored_takes(native, env, "自定义时长")
        first, second = result["segments"]
        opening = second["prompt"].split("[Shot 1]", 1)[0]
        self.assertIn("桂花留在碟中", opening)
        self.assertNotIn("第二只布袋的移动发生在本镜", opening)
        self.assertIn("第二只布袋的移动发生在本镜", first["prompt"])

    def test_safe_shorter_groups_preserve_exact_thirty_second_boundary(self):
        for lengths, expected in (((15, 15), [360, 360]),
                                  ((15, 15.042), [360, 361]),
                                  ((18, 18), [432, 432])):
            with self.subTest(lengths=lengths):
                plan, active, _, _ = compile_case(lengths)
                self.assertTrue(active)
                self.assertEqual([segment["keep_count"] for segment in plan["segments"]], expected)
                self.assertEqual(plan["output_frames"], sum(expected))
                self.assertTrue(all(segment["model_frames"] <= 719 for segment in plan["segments"]))

    def test_allow_single_thirty_seconds_only_at_verified_canvas_budget(self):
        for lengths, megapixels, expected in (
                ((15, 15), 0.79, [(736, 720)]),
                ((15, 15), 1.2, [(362, 360), (362, 360)]),
                ((15, 15.042), 0.79, [(362, 360), (362, 361)])):
            with self.subTest(lengths=lengths, megapixels=megapixels):
                _, _, native, envelope = compile_case(lengths)
                result, active = PPCSubmittedTakePlan().apply(
                    json.dumps(native), json.dumps(envelope), enabled=True,
                    duration_mode="自定义时长", plan_text_only_authored_30=True,
                    sampling_megapixels=megapixels)
                self.assertTrue(active)
                takes = json.loads(result)["segments"]
                self.assertEqual([(take["model_frames"], take["keep_count"]) for take in takes], expected)
                for take in takes:
                    result, _, error = PPCFixed762001().run(json.dumps(take), "{}")
                    self.assertFalse(error)
                    delivery = json.loads(result)
                    self.assertEqual(delivery["delivered_frames"], take["keep_count"])

    def test_unsplittable_frame_budget_keeps_the_native_plan_with_a_diagnostic(self):
        for lengths, frames in (((30,), 720), ((30.042,), 721), ((31, 9), 960)):
            with self.subTest(lengths=lengths):
                result, active, native, _ = compile_case(lengths)
                self.assertFalse(active)
                diagnostic = result.pop("submitted_cut_diagnostic")
                self.assertEqual(result, native)
                self.assertEqual(diagnostic["reason"], "no_safe_duration_cut")
                self.assertEqual(diagnostic["authored_frames"], frames)
                self.assertEqual(diagnostic["max_sample_frames"], 719)

    def test_silent_segment_does_not_request_spoken_lines(self):
        _, _, native, envelope = compile_case((10, 10, 10, 10))
        source = envelope["raw"].splitlines()
        dialogue_rows = [index for index, line in enumerate(source) if line.startswith("\u53f0\u8bcd\u65c1\u767d")]
        for index in dialogue_rows[2:]:
            source[index] = "\u5bf9\u767d\uff1a\u65e0"
        envelope["raw"] = ("【角色形象设定】\n保留原衣着。\n【音色】\n声音平稳。\n"
                           "【语气情绪】\n先说完再动手。\n" + "\n".join(source)
                           + "\n【版权处理】\n使用本次原创剧情与商品示例设定。\n"
                             "【排除项】\n不新增字幕。")
        result = plan_text_only_authored_takes(native, envelope, "\u81ea\u5b9a\u4e49\u65f6\u957f")
        spoken, silent = result["segments"]
        self.assertEqual(spoken["prompt"].count("<d>"), 2)
        self.assertIn("Say the marked lines once", spoken["prompt"])
        self.assertIn("No spoken dialogue or narration occurs in this segment", silent["prompt"])
        self.assertNotIn("Say the marked lines", silent["prompt"])
        self.assertNotIn("<d>", silent["prompt"])
        self.assertIn("声音平稳", spoken["prompt"])
        self.assertNotIn("声音平稳", silent["prompt"])
        self.assertNotIn("先说完再动手", silent["prompt"])
        for take in (spoken, silent):
            self.assertIn("保留原衣着", take["prompt"])
            self.assertIn("不新增字幕", take["prompt"])
            self.assertNotIn("使用本次原创剧情", take["prompt"])

    def test_explicitly_silent_storyboard_uses_the_same_frame_budget(self):
        for lengths, expected in (((5, 8, 7), [480]), ((9, 11, 9, 15), [480, 576])):
            with self.subTest(lengths=lengths):
                _, _, native, envelope = compile_case(lengths)
                lines = envelope["raw"].splitlines()
                envelope["raw"] = "\n".join(
                    "对白：无\n音效BGM：保留柜台背景和开袋声，无配乐。"
                    if line.startswith("台词旁白") else line for line in lines
                )
                result = plan_text_only_authored_takes(native, envelope, "自定义时长")
                self.assertEqual(result["output_frames"], sum(expected))
                self.assertEqual([take["keep_count"] for take in result["segments"]], expected)
                for take in result["segments"]:
                    self.assertFalse(take["protect_group_audio_crop"])
                    self.assertTrue(all(not shot["dialogue"] for shot in take["authored_shots"]))
                    self.assertIn("保留柜台背景和开袋声", take["prompt"])
                    self.assertIn("No non-diegetic music.", take["prompt"])
                    self.assertNotIn("<d>", take["prompt"])
                unmarked = {**envelope, "raw": envelope["raw"].replace("对白：无\n", "", 1)}
                self.assertIsNone(plan_text_only_authored_takes(native, unmarked, "自定义时长"))

    def test_normalized_official_envelope_retains_named_dialogue(self):
        _, _, native, env = compile_case((5, 8, 7))
        source = env["raw"]
        for number, (start, finish) in enumerate(((0, 5), (5, 13), (13, 20)), 1):
            source = source.replace(f"镜头{number}｜时长：{start}–{finish}秒",
                                    f"[Shot {number}] From {start}.0 to {finish}.0 seconds,")
        env["raw"] = ("subject_definitions:\n" + source.partition("[Shot 1]")[0]
                      + "summary:\nGenerated summary\ndetailed_description:\n[Shot 1]"
                      + source.partition("[Shot 1]")[2] + "\noverall_soundscape:\nGenerated footer.")
        plan = plan_text_only_authored_takes(native, env, "自定义时长")
        [take] = plan["segments"]
        self.assertEqual(take["keep_count"], 480)
        self.assertEqual(take["prompt"].count("overall_soundscape:"), 1)
        self.assertIn("speaks off screen", take["prompt"])
        self.assertNotIn("Generated footer", take["prompt"])

    def test_original_paths_and_unresolved_boundaries(self):
        for options in ({"enable": False}, {"mode": "自动时长"}, {"with_image": True}):
            result, active, native, _ = compile_case((10, 10, 10, 10), **options)
            self.assertFalse(active)
            self.assertEqual(result, native)
        for lengths, extra in (((20, 20), "台词延续到下一镜"), ((31, 9), "")):
            _, _, native, env = compile_case(lengths, extra=extra)
            self.assertIsNone(plan_text_only_authored_takes(native, env, "自定义时长"))


if __name__ == "__main__":
    unittest.main()
