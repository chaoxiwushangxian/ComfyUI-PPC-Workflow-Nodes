import json
import unittest

from ppc_workflow_nodes.fixed_text_nodes import PPCFixed500050
from ppc_workflow_nodes.measured_clock import build_clock_windows, build_duration_plan


class LocalSingleShotBeats(unittest.TestCase):
    body = ("[Shot 1]\nHold on the table.\nBeat 1 — 13.5–14.5 seconds: Move.\n"
            "<d>[Chinese]第一句</d>\nBeat 2 — 14.5–16.0 seconds: Stop.")

    def project(self, body, enabled=True, count=1):
        part = dict(text="第一句", raw_dialogue="<d>[Chinese]第一句</d>", language="Chinese",
                    action=body.split("<d>")[0])
        shot = dict(body=body, parts=[part], tail=body.split("</d>")[-1])
        source = dict(schema="rh-native-source-v1", mode="with_voice", header="", rows=[part],
                      shots=[shot] * count)
        data, _, failed = PPCFixed500050().run(json.dumps(source), enabled)
        self.assertFalse(failed)
        return json.loads(data)["shots"][0]

    def test_preserves_actions_and_dialogue(self):
        shot = self.project(self.body)
        self.assertEqual((shot["authored_start"], shot["authored_end"]), (0, 2.5))
        self.assertEqual(shot["body"], self.body.replace("13.5–14.5", "0.0–1.0")
                         .replace("14.5–16.0", "1.0–2.5"))
        self.assertIn("0.0–1.0", shot["parts"][0]["action"])
        self.assertIn("1.0–2.5", shot["tail"])

    def test_zero_based_beats_keep_the_source_format_and_derive_the_local_clock(self):
        body = self.body.replace("13.5–14.5", "0–1").replace("14.5–16.0", "1–2.5")
        shot = self.project(body)
        self.assertEqual((shot["authored_start"], shot["authored_end"]), (0, 2.5))
        self.assertEqual(shot["local_beat_span_seconds"], 2.5)
        self.assertEqual(shot["parts"][0]["local_beat_onset_seconds"], 0)
        self.assertEqual(shot["body"], body)

    def test_leading_unitless_beat_uses_the_full_sequence(self):
        body = self.body.replace("Hold on the table.\n", "").replace(" seconds:", ":")
        shot = self.project(body)
        self.assertEqual((shot["authored_start"], shot["authored_end"]), (0, 2.5))
        self.assertEqual(shot["local_beat_span_seconds"], 2.5)
        self.assertEqual(shot["parts"][0]["local_beat_onset_seconds"], 0)
        self.assertIn("<d>[Chinese]第一句</d>", shot["body"])
        self.assertIn("Beat 2 — 1.0–2.5: Stop.", shot["tail"])
        self.assertNotIn("local_beat_span_seconds", self.project(body, enabled=False))
        self.assertNotIn("local_beat_span_seconds", self.project(body, count=2))
        offset = body.replace("13.5", "133.5").replace("14.5", "134.5").replace("16.0", "136.0")
        self.assertEqual(self.project(offset)["body"], shot["body"])

    def test_explicit_shot_window_takes_priority_over_internal_beats(self):
        body = self.body.replace("Hold on the table.", "13.5 to 18.5 seconds: Hold on the table.")
        shot = self.project(body)
        self.assertEqual((shot["authored_start"], shot["authored_end"]), (13.5, 18.5))
        self.assertEqual(shot["body"], body)
        self.assertNotIn("local_beat_span_seconds", shot)

    def test_skips_ambiguous_and_nonlocal_cases(self):
        for body in (self.body.replace("14.5–16", "14.7–16"),
                     self.body.replace("Beat 2", "Beat 3"),
                     self.body + "\nBeat 3: no clock",
                     self.body.replace("<d>[Chinese]第一句</d>", "<d>[Chinese]第一句\nBeat 9</d>")):
            with self.subTest(body=body):
                self.assertEqual(self.project(body)["body"], body)
        self.assertEqual(self.project(self.body, enabled=False)["body"], self.body)
        self.assertEqual(self.project(self.body, count=2)["body"], self.body)

    def test_late_second_line_extends_only_the_needed_delivery(self):
        shot = {"shot": 0, "source_blocks": [0, 1], "visual_only": False,
                "authored_start": 0, "authored_end": 7, "local_beat_span_seconds": 7}
        rows = [dict(shot=0, source_block=i, text=text, subject="2", voice=1,
                     local_beat_onset_seconds=start)
                for i, (text, start) in enumerate([("first", 1), ("second", 5.7)])]
        plan = json.dumps(dict(schema="rh-native-source-v1", mode="with_voice", shots=[shot], rows=rows))
        for seconds, expected, model_frames in [
            ((2.68, 2.62), 201, 209),
            ((4.05, 1.25), 168, 175),
        ]:
            timeline = [dict(row, seconds=duration) for row, duration in zip(rows, seconds)]
            windows = build_clock_windows(json.dumps(timeline), plan)
            delivery = build_duration_plan(plan, json.dumps(windows))
            segment, = delivery["segments"]
            self.assertEqual(delivery["output_frames"], expected)
            self.assertEqual(segment["model_frames"], model_frames)
            self.assertAlmostEqual(segment["measured_seconds"], 5.30)
            self.assertEqual(segment["text"], "firstsecond")

    def test_delivery_budget_respects_visual_span_and_voice_measurement(self):
        shot = {"authored_start": 0, "authored_end": 7, "local_beat_span_seconds": 7,
                "visual_only": False}
        plan = {"schema": "rh-native-source-v1", "mode": "with_voice", "shots": [shot],
                "rows": [{"shot": 0, "text": "one"}, {"shot": 0, "text": "two"}]}
        window = {"shot": 0, "source_blocks": [0, 1], "seconds": 5.31}
        def compile_window():
            return build_duration_plan(json.dumps(plan), json.dumps({"measured_windows": [window]}))
        result = compile_window()
        self.assertEqual(result["output_frames"], 168)
        self.assertEqual(result["segments"][0]["model_frames"], 175)
        self.assertEqual(result["segments"][0]["measured_seconds"], 5.31)
        window["seconds"] = 8.2
        self.assertGreaterEqual(compile_window()["output_frames"], 8.2 * 24)
        window["seconds"] = 5.31
        del shot["local_beat_span_seconds"]
        self.assertEqual(compile_window()["output_frames"], 141)
