import json
import unittest

from ppc_workflow_nodes.duration_adjust import PPCSpeechEdgeTrim
from ppc_workflow_nodes.first_error import PPCRequireRunnerSuccess
from ppc_workflow_nodes.fixed_text_nodes import PPCFixed400289
from ppc_workflow_nodes.measured_clock import PPCExactLine


class ClockFirstErrorSourcesTest(unittest.TestCase):
    def test_measured_clock_rejects_unusable_duration_before_json_parse(self):
        state = {"queue": [{"text": "原台词"}]}
        result, _, has_error = PPCFixed400289().run(
            "0\n" + json.dumps(state), json.dumps({"text": "原台词"}))
        self.assertTrue(has_error)
        with self.assertRaisesRegex(ValueError, r"node=400289 type=AssertionError invalid_measured_clock"):
            PPCRequireRunnerSuccess().run(result, has_error, "400289")

    def test_400275_reports_invalid_or_exhausted_measurement_queue(self):
        cases = {"": "invalid_measurement_queue", "invalid json": "invalid_measurement_queue",
                 "1": "invalid_measurement_queue",
                 '{"queue": [], "timeline": []}': "empty_measurement_queue"}
        for queue, reason in cases.items():
            with self.subTest(reason=reason):
                result, _, has_error = PPCExactLine().run(queue, "{}")
                self.assertTrue(has_error)
                with self.assertRaisesRegex(ValueError, rf"node=400275 type=ValueError {reason}$"):
                    PPCRequireRunnerSuccess().run(result, has_error, "400275")

    def test_400275_separates_reference_window_failure_from_queue_failure(self):
        queue = json.dumps({"queue": [{"voice": 1}], "timeline": []})
        for windows in ("", "invalid json", "1"):
            with self.subTest(windows=windows):
                result, _, has_error = PPCExactLine().run(queue, windows)
                self.assertTrue(has_error)
                with self.assertRaisesRegex(
                    ValueError, r"node=400275 type=ValueError invalid_measurement_reference_windows$"
                ):
                    PPCRequireRunnerSuccess().run(result, has_error, "400275")

    def test_successful_json_is_returned_byte_for_byte(self):
        source = '{ "text": "原台词", "speaker": 2 }'
        for stage in ("400275", "400457", "400501", "400478", "400289"):
            self.assertEqual(PPCRequireRunnerSuccess().run(source, False, stage), (source,))

    def test_400478_exposes_conflicting_measurement_without_discarding_valid_speech(self):
        measurement = {"duration_seconds": 1.8, "sample_rate": 32000,
                       "leading_silence_seconds": 0.25, "trailing_silence_seconds": 0.35,
                       "active_seconds": 1.2}
        row = {"auto": True, "voice": 2, "text": "keep the authored dialogue"}
        runner = PPCSpeechEdgeTrim()

        def run(fields):
            return runner.run(json.dumps({"original": fields}), json.dumps(row))

        payload, _, error = run(measurement)
        self.assertFalse(error)
        [passed] = PPCRequireRunnerSuccess().run(payload, error, "400478")
        trim = json.loads(passed)
        self.assertEqual({k: trim[k] for k in row}, row)
        self.assertGreater(trim["trim_duration"], 0)

        payload, _, error = run({**measurement, "active_seconds": 0})
        self.assertTrue(error)
        with self.assertRaisesRegex(ValueError, r"node=400478 type=ValueError unreliable_speech_measurement_edges$"):
            PPCRequireRunnerSuccess().run(payload, error, "400478")

    def test_safe_error_does_not_echo_turn_content(self):
        with self.assertRaisesRegex(ValueError, r"node=400478 type=ValueError$"):
            PPCRequireRunnerSuccess().run("ValueError: private voice data", True, "400478")
