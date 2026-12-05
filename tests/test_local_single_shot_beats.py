import json
import unittest

from ppc_workflow_nodes.fixed_text_nodes import PPCFixed500050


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

    def test_skips_ambiguous_and_nonlocal_cases(self):
        for body in (self.body.replace("14.5–16", "14.7–16"),
                     self.body.replace("Beat 2", "Beat 3"),
                     self.body + "\nBeat 3: no clock",
                     self.body.replace("13.5–14.5", "0–14.5"),
                     self.body.replace("<d>[Chinese]第一句</d>", "<d>[Chinese]第一句\nBeat 9</d>")):
            with self.subTest(body=body):
                self.assertEqual(self.project(body)["body"], body)
        self.assertEqual(self.project(self.body, enabled=False)["body"], self.body)
        self.assertEqual(self.project(self.body, count=2)["body"], self.body)
