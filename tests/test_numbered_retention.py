import json
import unittest

from ppc_workflow_nodes.fixed_text_nodes import PPCFixed500049


class RetentionScope(unittest.TestCase):
    def sample(self, notes, headings=(1, 2, 3), order=(0, 1, 1, 2)):
        shots = [dict(shot=i, body=f"[Shot {n}]\nDescription.") for i, n in enumerate(headings)]
        prompt = ("subject_definitions:\nsummary:\nNeutral setting.\nretention_analysis:\n"
                  + notes + "\ndetailed_description:\n<d>Shot 2 keeps red.</d>")
        segments = [dict(shot=i, prompt=prompt, bindings=[], frames=80) for i in order]
        return json.dumps(dict(mode="with_voice", count=len(order), segments=segments)), json.dumps(dict(shots=shots))

    def render(self, notes, **options):
        result, _, failed = PPCFixed500049().run(*self.sample(notes, **options), scope_numbered_retention=True)
        self.assertFalse(failed, result)
        rows = json.loads(result)["segments"]
        self.assertTrue(all(row["frames"] == 80 and row["prompt"].endswith("<d>Shot 2 keeps red.</d>") for row in rows))
        return [row["prompt"].partition("detailed_description:")[0] for row in rows]

    def test_opt_in_only(self):
        cls = PPCFixed500049
        schema = cls.INPUT_TYPES()
        self.assertEqual(list(schema["required"]), ["input_text", "input_json"])
        self.assertIs(schema["optional"]["scope_numbered_retention"][1]["default"], False)
        args = self.sample("Shot 3 shows silver.")
        prior = cls().run(*args)
        self.assertEqual(prior[0].count("this shot shows silver"), 4)
        for switch in (False, None, "false", 1):
            self.assertEqual(prior, cls().run(*args, switch))

    def test_repeated_segments_use_source_shot(self):
        rows = self.render("Shared. Shot 2 retains an overhead view. Shot 3 uses a 4:3 crop.")
        self.assertEqual(["overhead" in v for v in rows], [False, True, True, False])
        self.assertEqual(["4:3" in v for v in rows], [False, False, False, True])
        self.assertTrue(all("Shared." in v for v in rows))

    def test_number_lists(self):
        for token in ("1, 3", "1 and 3", "1 & Shot 3", "1, Shot 3"):
            rows = self.render("Shot " + token + " retains a square shape.")
            self.assertEqual(["square" in v for v in rows], [True, False, False, True])

    def test_ambiguous_heading_preserves_legacy(self):
        for headings in ((1, 1, 2), (1, 3, 4), (2, 1, 3), (1, 2, "3]\n[Shot 4")):
            rows = self.render("Shot 1 requires blue.", headings=headings)
            self.assertTrue(all("blue" in v for v in rows))

    def test_shared_constraints_and_dialogue(self):
        for text in ("Shot 2 keeps white throughout.", "Shot 2 requires the previous pose.",
                     "Shot 2 retains the same hue as Shot 1.", "Shot 2 keeps <Picture 1>.",
                     "Shot 2 retains the transition.", "Shot 4 keeps a label.",
                     "Shot 1-3 keeps this pattern.", "Shot 1 shows a ring. It must remain.",
                     "Shot 2 shows a path across every scene.", "Shot 2 shows <d>Listen.</d>",
                     "Shot 2 shows a blue tile; keep its shape.", "Shot 2 shows a 1.5 cm pin."):
            with self.subTest(text=text):
                args = self.sample(text)
                self.assertEqual(PPCFixed500049().run(*args), PPCFixed500049().run(*args, True))

    def test_missing_fields_still_fail(self):
        for enabled in (True, False):
            self.assertTrue(PPCFixed500049().run("bad", "{}", enabled)[2])
