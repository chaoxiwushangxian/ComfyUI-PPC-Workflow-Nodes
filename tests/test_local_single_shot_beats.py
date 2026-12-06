import json
import re
import unittest

from ppc_workflow_nodes.adapter import build_adapter_result
from ppc_workflow_nodes.fixed_text_nodes import (
    PPCFixed500042, PPCFixed500043, PPCFixed500044, PPCFixed500050, PPCFixed762009,
)
from ppc_workflow_nodes.parser import build_parser_result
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

    def test_offscreen_cues_use_the_authored_beats_and_shift_with_preroll(self):
        source = (
            "subject_definitions:\n"
            "The off-screen female narrator (S2), voice identity referenced by <Audio 1>, never appears on screen.\n"
            "detailed_description:\n[Shot 1]\n"
            "Beat 1 — 13.5–14.5 seconds: The cards rest on the table.\n"
            "Beat 2 — 14.5–15.5 seconds: The hands pick up one card.\n"
            "The off-screen female narrator (S2) says: <d>[Chinese]第一句</d>\n"
            "Beat 3 — 15.5–19.2 seconds: The cards remain on the table.\n"
            "Beat 4 — 19.2–20.5 seconds: The hands lift the stack.\n"
            "The off-screen female narrator (S2) says: <d>[Chinese]第二句</d>\n"
            "overall_soundscape:\nQuiet room tone."
        )
        env = build_adapter_result(
            source, "true,true,true,true,true,true,true,true,true|false,true,true|true,true,true|7")
        parsed = json.dumps(build_parser_result(env["parser_input"], bind_offscreen_narrator=True))
        projected, _, error = PPCFixed500050().run(parsed, True)
        self.assertFalse(error, projected)
        temporal, _, error = PPCFixed500043().run(projected)
        self.assertFalse(error, temporal)
        rows = json.loads(temporal)["rows"]
        self.assertEqual([row["local_beat_onset_seconds"] for row in rows], [1, 5.7])
        timeline = [dict(row, seconds=2.6) for row in rows]
        options = build_clock_windows(json.dumps(timeline), temporal)
        plan = build_duration_plan(temporal, json.dumps(options))
        bound, _, error = PPCFixed500042().run(json.dumps(plan), temporal)
        self.assertFalse(error, bound)
        compiled, _, error = PPCFixed500044().run(bound, temporal)
        self.assertFalse(error, compiled)
        segment, = json.loads(compiled)["segments"]
        tags = ["<d>[Chinese]第一句</d>", "<d>[Chinese]第二句</d>"]
        cue = r"Begin the following off-screen line at (\d\d:\d\d\.\d{3})\."
        self.assertEqual(re.findall(cue, segment["prompt"]), ["00:01.000", "00:05.700"])
        self.assertEqual(re.findall(r"<d>.*?</d>", segment["prompt"]), tags)

        expected_frames = segment["keep_count"]
        preroll = {
            "enabled": False,
            "head_trim": {
                "enabled": True, "prefix_frames": 24, "prefix_seconds": 1.0,
                "delivered_frames": expected_frames, "delivered_seconds": expected_frames / 24,
                "render_frames": 243, "frame_rate": 24,
            },
        }
        result, _, error = PPCFixed762009().run(json.dumps(segment), json.dumps(preroll))
        self.assertFalse(error, result)
        shifted = json.loads(result)
        self.assertEqual(re.findall(cue, shifted["prompt"]), ["00:02.000", "00:06.700"])
        self.assertEqual(re.findall(r"<d>.*?</d>", shifted["prompt"]), tags)
        self.assertEqual(shifted["keep_count"], expected_frames)
        self.assertEqual(shifted["speaker_units"], segment["speaker_units"])

        unmarked_source = json.loads(temporal)
        for row in unmarked_source["rows"]:
            row.pop("offscreen_voiceover", None)
        without_cue, _, error = PPCFixed500044().run(bound, json.dumps(unmarked_source))
        self.assertFalse(error, without_cue)
        self.assertNotRegex(json.loads(without_cue)["segments"][0]["prompt"], cue)
