import json
import unittest

from ppc_workflow_nodes.auto_duration_timing import build_timing_hints
from ppc_workflow_nodes.pause_policy import PPCPausePolicy


def run_policy(body, header="", end=None, mode="with_voice"):
    plan = {
        "mode": mode,
        "header": header,
        "shots": [
            {"authored_start": 0, "authored_end": 24.5, "visual_only": True, "body": ""},
            {"authored_start": 24.5, "authored_end": end, "visual_only": True, "body": body},
        ],
    }
    return PPCPausePolicy().run(json.dumps(plan))


class FinalVisualWindowTest(unittest.TestCase):
    def test_lists_untimed_shots_in_order_and_preserves_first_error(self):
        shots = [{"visual_only": True, "body": body}
                 for body in ("Wide view", "Hold for 2 seconds", "Close-up")]
        def error(rows):
            result, _, failed = PPCPausePolicy().run(json.dumps({"mode": "with_voice", "shots": rows}))
            self.assertTrue(failed)
            return result
        invalid = {"visual_only": True, "body": "Hold from 4 to 2 seconds"}
        self.assertEqual(error(shots), "AssertionError: silent_hold_without_duration: shot=1,3")
        self.assertEqual(error(shots + [invalid]), error(shots))
        self.assertEqual(error([invalid] + shots), "AssertionError: invalid_silent_hold")

    def test_negative_explicit_hold_is_not_a_positive_duration(self):
        for body in ("本镜无对白，停留 -2 秒。", "停留 −2 秒。", "Hold for -2 seconds."):
            result, _, failed = run_policy(body)
            self.assertTrue(failed, body)
            self.assertEqual(result, "AssertionError: invalid_silent_hold")
        result, _, failed = run_policy("Hold from 2-4 seconds.")
        self.assertFalse(failed, result)
        self.assertEqual(json.loads(result)["shots"][-1]["hold_seconds"], 2)

    def test_confirmed_end_from_beats_or_summary(self):
        for body, header, end in (
            ("Beat 1 — 0:24.5–0:26: Wide view\nBeat 2 — 0:26–0:27.5: Fade", "", 27.5),
            ("Wide view", "summary:\nA 30-second vertical 9:16 story.\ndetailed_description:\nWide view", 30),
        ):
            with self.subTest(body=body):
                result, _, failed = run_policy(body, header)
                self.assertFalse(failed)
                shot = json.loads(result)["shots"][-1]
                self.assertEqual((shot["authored_end"], shot["hold_seconds"]), (end, end - 24.5))

    def test_ambiguous_or_missing_end_still_fails(self):
        for body, header in (
            ("Wide view", "A 30-second video."),
            ("Beat 1 — 0:24.5–0:26: Wide view\nBeat 2 — 0:27–0:30: Fade", "summary:\nA 30-second film."),
            ("Beat 1 — no valid timing", "summary:\nA 30-second film."),
            ("Beat 1 — 0:24.5–0:28: Wide view", "summary:\nA 30-second film."),
            ("Wide view", "summary:\nA 30-second film and a 40-second take."),
        ):
            with self.subTest(body=body, header=header):
                result, _, failed = run_policy(body, header)
                self.assertTrue(failed)
                self.assertEqual(result, "AssertionError: silent_hold_without_duration: shot=2")

    def test_chinese_visual_hold_accepts_a_direct_instruction_only(self):
        for text in ("停留 2 秒。", "展示灯箱，画面停留 2 秒。"):
            result, _, failed = run_policy(text, "")
            self.assertFalse(failed, result)
            self.assertEqual(json.loads(result)["shots"][-1]["hold_seconds"], 2)
        for text in ("不要停留 2 秒。", "<d>停留 2 秒。</d>"):
            result, _, failed = run_policy(text, "")
            self.assertTrue(failed, result)

    def test_explicit_english_whole_shot_hold(self):
        for body, seconds in (
            ("This shot has no dialogue, holding for 5 seconds. A timer shows 20 seconds.", 5),
            ("Top-down view. The shot is dialogue-free and holds for 2.5 seconds.", 2.5),
            ("This shot has no dialogue, holding for 5 seconds.\nSilent hold for 5 seconds.", 5),
        ):
            with self.subTest(body=body):
                result, _, failed = run_policy(body)
                self.assertFalse(failed, result)
                self.assertEqual(json.loads(result)["shots"][-1]["hold_seconds"], seconds)

    def test_english_whole_shot_hold_requires_unambiguous_silent_timing(self):
        for body, expected in (
            ("She is holding a package for 5 seconds.", "silent_hold_without_duration: shot=2"),
            ("This shot has no dialogue. She is holding a package for 5 seconds.",
             "silent_hold_without_duration: shot=2"),
            ("This shot has no dialogue, do not hold for 5 seconds.", "silent_hold_without_duration: shot=2"),
            ("<d>This shot has no dialogue, holding for 5 seconds.</d>", "silent_hold_without_duration: shot=2"),
            ("This shot has no dialogue, holding for -5 seconds.", "invalid_silent_hold"),
            ("This shot has no dialogue, holding for 5 seconds.\nSilent hold for 4 seconds.", "invalid_silent_hold"),
        ):
            with self.subTest(body=body):
                result, _, failed = run_policy(body)
                self.assertTrue(failed, result)
                self.assertEqual(result, f"AssertionError: {expected}")

    def test_prohibited_hold_does_not_supply_the_visual_duration(self):
        def automatic_visual_seconds(body):
            plan = {
                "mode": "without_voice", "source": body, "header": "", "tail": "",
                "shots": [
                    {"authored_start": 0, "authored_end": 1, "visual_only": False,
                     "body": "", "tail": "", "parts": []},
                    {"visual_only": True, "body": body, "tail": "", "parts": []},
                ],
            }
            options = {"duration_mode": "自动时长", "require_authored_silent_hold": True}
            hints = build_timing_hints(json.dumps(plan), json.dumps(options))
            return hints["prompt_timing_hints"]["shots"][-1]["visual_seconds"]

        for body in ("本镜无对白，不要停留 2 秒。", "Do not hold for 2 seconds.",
                     "Never pause from 2 to 4 seconds."):
            with self.subTest(body=body):
                result, _, failed = run_policy(body)
                self.assertTrue(failed, result)
                self.assertEqual(result, "AssertionError: silent_hold_without_duration: shot=2")
                with self.assertRaisesRegex(AssertionError, "silent_hold_without_duration: shot=2"):
                    automatic_visual_seconds(body)

        valid = "画面停留 3 秒；不要停顿 2 秒。"
        result, _, failed = run_policy(valid)
        self.assertFalse(failed, result)
        self.assertEqual(json.loads(result)["shots"][-1]["hold_seconds"], 3)
        self.assertEqual(automatic_visual_seconds(valid), 3)

    def test_explicit_end_and_hold_take_precedence_and_non_voice_is_unchanged(self):
        header = "summary:\nA 30-second video."
        result, _, failed = run_policy("本镜无对白，停留 2 秒", header)
        self.assertFalse(failed)
        shot = json.loads(result)["shots"][-1]
        self.assertEqual((shot["authored_end"], shot["hold_seconds"]), (None, 2))
        result, _, failed = run_policy("Hold for 2 seconds", header, end=25.5)
        self.assertFalse(failed)
        self.assertEqual(json.loads(result)["shots"][-1]["hold_seconds"], 1)
        result, _, failed = run_policy("Wide view", header, mode="without_voice")
        self.assertFalse(failed)
        self.assertNotIn("hold_seconds", json.loads(result)["shots"][-1])
