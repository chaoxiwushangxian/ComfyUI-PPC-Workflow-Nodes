import json
import unittest

from ppc_workflow_nodes.clock_bridge import build_clock_bridge
from ppc_workflow_nodes.parser import build_parser_result
from ppc_workflow_nodes.fixed_text_nodes import _fixed_500042, _fixed_500043, _fixed_500044
from ppc_workflow_nodes.measured_clock import build_duration_plan


class JointDialogueTest(unittest.TestCase):
    def test_joint_call_counts_once_in_either_order(self):
        for first, second in ((1, 2), (2, 1)):
            with self.subTest(first=first):
                prompt = (
                    "<Subject 1> uses <Audio 1>.\n"
                    "<Subject 2> has natural voices not referenced to <Audio 1>.\n"
                    "detailed_description:\n"
                    "<Subject 1> (S1) says: <d>[Chinese]来，</d>\n"
                    f"<Subject {first}>, <Subject {second}> (S{first},S{second}) "
                    "shout together: <d>[Chinese]干杯！</d>"
                )
                source = build_parser_result(json.dumps({"prompt": prompt, "audios": [1]}))
                queue = build_clock_bridge(json.dumps(source))["rows"]
                self.assertEqual([row["text"] for row in queue], ["来，", "干杯！"])
                self.assertNotIn("participants", queue[0])
                self.assertEqual(queue[1]["person"], 1)
                owners = {p["subject"]: p["voice"] for p in queue[1]["participants"]}
                self.assertEqual(owners, {"1": 1, "2": None})

    def test_joint_toast_and_solo_lead_receive_distinct_sound_instructions(self):
        prompt = ("<Subject 1> uses <Audio 1>.\n"
                  "<Subject 2> has natural voices not referenced to <Audio 1>.\n"
                  "detailed_description:\n[Shot 1]\n<Subject 1> (S1) says: <d>[Chinese]来，</d>\n"
                  "[Shot 2]\n<Subject 1>, <Subject 2> (S1,S2) shout together: <d>[Chinese]干杯！</d>\n"
                  "overall_soundscape:\nRoom tone.")
        parsed = build_parser_result(json.dumps({"prompt": prompt, "audios": [1]}))
        temporal, _, error = _fixed_500043(json.dumps(parsed))
        self.assertFalse(error, temporal)
        measured = {"measured_windows": [{"shot": i, "source_blocks": [i], "seconds": 1} for i in range(2)]}
        plan = json.dumps(build_duration_plan(temporal, json.dumps(measured)))
        for runner in (_fixed_500042, _fixed_500044):
            plan, _, error = runner(plan, temporal)
            self.assertFalse(error, plan)
        solo, joint = json.loads(plan)["segments"]
        self.assertIn("same speaker identity", solo["prompt"])
        self.assertNotIn("same speaker identity", joint["prompt"])
        self.assertIn("speak it together once", joint["prompt"])
        self.assertEqual(joint["prompt"].count("<d>[Chinese]干杯！</d>"), 1)

    def test_only_authored_joint_cut_overrides_generic_pacing(self):
        shared = "<Subject 1>, <Subject 2> (S1,S2) shout together: "
        solo = "<Subject 1> (S1) speaks: "
        ending = "The shot ends exactly on the final syllable of that joint toast."
        for line, action, trailing, enforced in (
            (shared, ending, "", True),
            (shared, "Hold the final pose.", "", False),
            (shared, "The shot ends exactly on the final syllable of the earlier solo line.", "", False),
            (solo, ending, "", False),
            (shared, ending, "\n" + solo + "<d>[Chinese]再见。</d>", False),
        ):
            with self.subTest(line=line, action=action, trailing=trailing):
                body = (solo + "<d>[Chinese]来。</d>\n" + action + "\n" + line + "<d>[Chinese]干杯！</d>" + trailing)
                prompt = ("<Subject 1> uses <Audio 1>.\n<Subject 2> has natural voices.\n"
                          "detailed_description:\n[Shot 1]\n" + body + "\noverall_soundscape:\nRoom tone.")
                source = build_parser_result(json.dumps({"prompt": prompt, "audios": [1]}))
                temporal, _, error = _fixed_500043(json.dumps(source))
                self.assertFalse(error, temporal)
                blocks = list(range(len(source["rows"])))
                windows = {"measured_windows": [{"shot": 0, "source_blocks": blocks, "seconds": 5}]}
                plan = json.dumps(build_duration_plan(temporal, json.dumps(windows)))
                for runner in (_fixed_500042, _fixed_500044):
                    plan, _, error = runner(plan, temporal)
                    self.assertFalse(error, plan)
                output = json.loads(plan)["segments"][0]["prompt"]
                self.assertEqual("End the shot on its final syllable." in output, enforced)
                self.assertEqual("numeric speaking deadlines are advisory" in output, not enforced)
