import json
import math
import unittest
from unittest.mock import patch

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS
from ppc_workflow_nodes import checked_native_plan as api


def js(o):
    return json.dumps(o, ensure_ascii=False, allow_nan=False)


def make(durations):
    rows = []
    shots = []
    windows = []
    off = 0
    for i, duration in enumerate(durations):
        f = 5 + 17 * math.ceil((duration * 24 - 5) / 17)
        text = "Test line " + str(i) + "."
        rows.append(
            {
                "shot": i,
                "subject": str(1 + i % 2),
                "source_block": i,
                "voice": None,
                "text": text,
                "language": "English",
            }
        )
        shots.append(
            {
                "shot": i,
                "text": text,
                "visual_only": False,
                "authored_start": None,
                "authored_end": None,
                "source_blocks": [i],
                "parts": [rows[-1]],
                "body": "<d>[English]" + text + "</d>",
            }
        )
        w = {
            "shot": i,
            "source_blocks": [i],
            "speech_seconds": duration,
            "silence_seconds": 0,
            "tail_seconds": 0,
            "estimated_seconds": duration,
            "frames": f,
            "source_start": 0,
            "source_end": None,
            "source_global_origin": 0.0,
            "source_local_clock": False,
            "source_tail": [],
            "output_start": off,
            "planned_seconds": f / 24,
            "tail_start": f / 24,
            "tail_end": f / 24,
            "rows": [
                {
                    "source_block": i,
                    "source_clock": [],
                    "speech_seconds": duration,
                    "pause_before": 0,
                    "action_start": 0,
                    "start": 0,
                    "end": f / 24,
                }
            ],
        }
        windows.append(w)
        off += f
    p = {
        "schema": "rh-native-source-v1",
        "mode": "without_voice",
        "inventory": {"images": [1], "audios": [], "videos": []},
        "rows": rows,
        "shots": shots,
        "source": "\n".join("<d>[English]" + r["text"] + "</d>" for r in rows),
    }
    h = {
        "clock_source": "prompt_estimate_causal_v3",
        "nominal_requested_seconds": 30.0,
        "native_final_audio_measured": False,
        "decision": "unresolved_original_budget_preserved",
        "fallback_canvas_requested_seconds": None,
        "selected_upper_seconds": 60.0,
        "parallel_audio_minimum_seconds": 0.0,
        "estimated_required_seconds": sum(durations),
        "budget_sufficient": False,
        "fallback_reasons": ["estimated_budget_not_satisfied"],
        "duration_mode": "自动时长",
        "shots": [
            {k: v for k, v in w.items() if k != "source_blocks"} for w in windows
        ],
    }
    return js(p), js(
        {"selected_seconds": 30, "duration_mode": "自动时长", "duration_estimate": h}
    )


class CheckedNativeTests(unittest.TestCase):
    def setUp(self):
        self.node = NODE_CLASS_MAPPINGS["PPCCheckedNativePlan"]()
        self.source, self.options = make([8.0] * 9)

    def compile(self, source, options):
        return self.node.run(source, options, False, False, False)

    def test_short_success_byte_for_byte(self):
        for durations in ([8.0], [8.0] * 5, [4.1, 5.7, 5.7]):
            s, q = make(durations)
            result = self.compile(s, q)
            for op in [
                api.run_custom_duration,
                api.original.run_long_estimate_split,
                api.original.run_native_windows,
                api.original.run_frame_grid,
                api.original.run_without_voice_plan,
            ]:
                ref = op(s, q)
                self.assertFalse(ref[2])
                q = ref[0]
            self.assertEqual(result, ref)

    def test_errors_terminate_at_first_stage(self):
        for i, stage in enumerate(("720010", "720003", "720007")):
            for bad in [1, 0, None, True, "false"]:
                flags = [False] * i + [bad] + [True] * (2 - i)
                with self.assertRaisesRegex(ValueError, "node=" + stage):
                    self.node.run("{}", "{}", *flags)
        keys = (
            "run_custom_duration",
            "run_long_estimate_split",
            "run_native_windows",
            "run_frame_grid",
            "run_without_voice_plan",
        )
        modules = [api] + [api.original] * 4
        for i, stage in enumerate(("760012", "720011", "770008", "720008", "500020")):
            for broken in [
                ("ValueError: private payload", "", True),
                ("invalid", "", 0),
                (),
                None,
            ]:
                with (
                    patch.object(modules[i], keys[i], return_value=broken),
                    self.assertRaises(ValueError) as cm,
                ):
                    self.compile(*make([8.0] * 3))
                self.assertIn("node=" + stage, str(cm.exception))
                self.assertNotIn("private payload", str(cm.exception))

    def test_failed_grid_never_reaches_json_consumer(self):
        self.assertNotIn("optional", self.node.INPUT_TYPES())
        with patch.object(api.original, "run_without_voice_plan") as downstream:
            for seconds in ([8.0] * 9, [8.0] * 15, [8.0] * 16):
                with self.assertRaisesRegex(
                    ValueError, "node=720008 content_requires_over60_seconds"
                ):
                    self.compile(*make(seconds))
            downstream.assert_not_called()

    def test_no_raw_text_on_error(self):
        for result in [
            ("", "", False),
            ("value", "", False),
            ("private", "private", True),
            ("AssertionError: content_requires_over60_seconds: private", "", True),
        ]:
            with patch.object(api.original, "run_frame_grid", return_value=result):
                with self.assertRaisesRegex(ValueError, "node=720008") as e:
                    self.compile(*make([8.0]))
                self.assertNotIn("private", str(e.exception))

    def test_unexpected_exception_does_not_disclose_inputs(self):
        with patch.object(
            api.original, "run_native_windows", side_effect=RuntimeError("private")
        ):
            with self.assertRaisesRegex(ValueError, "node=770008") as e:
                self.compile(*make([8.0]))
            self.assertNotIn("private", str(e.exception))
            self.assertIsNone(e.exception.__context__)

    def test_no_duration_mode_override(self):
        q = json.loads(self.options)
        q.update(duration_mode="自定义时长", selected_seconds=72)
        with self.assertRaisesRegex(
            ValueError, "node=760012 custom_seconds_outside4_60"
        ):
            self.compile(self.source, js(q))
