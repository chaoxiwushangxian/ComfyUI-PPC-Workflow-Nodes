import json
import unittest

from ppc_workflow_nodes.clock_bridge import build_clock_bridge
from ppc_workflow_nodes.parser import build_parser_result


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
