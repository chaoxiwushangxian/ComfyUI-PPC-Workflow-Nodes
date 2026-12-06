import json
import unittest

from yunlu_nodes.texture_shot_labels import scope_texture_labels


class TextureLabelTests(unittest.TestCase):
    def setUp(self):
        self.body = "<Picture 3> shows the cut cross-section of the biscuit."
        self.prompt = (
            'Biscuits, wrapped in a green wrapper printed with “Tea” in its original position on the packaging.\n'
            'Retains the oat flakes, green wrapper with “Tea”, and wooden table.\n'
            'Retain the user-specified readable texts: the physical package label “Tea” printed on the green wrapper in its original position.\n'
            'Keep the thin layers visible.'
        )

    def run_case(self, body=None, header="", slots=(3,), meta=None, prompt=None):
        source = header + "\n[Shot 1]\n" + (body or self.body)
        data = {"prompt": prompt or self.prompt, **{f"route_slot_{i}": n for i, n in enumerate(slots, 1)}}
        result = scope_texture_labels(json.dumps(data), source, json.dumps({"shot": 0, **(meta or {})}))
        return json.loads(result)

    def test_inherited_label_only(self):
        result = self.run_case()
        self.assertNotIn("Tea", result["prompt"])
        self.assertIn("Keep the thin layers visible.", result["prompt"])
        self.assertEqual(result["route_slot_1"], 3)

    def test_preserve_explicit_local_and_global_instructions(self):
        for args in [
            {"body": self.body + " Keep the packaging label readable."},
            {"body": self.body + " Show the printed sign."},
            {"header": "Keep the label readable in every shot."},
            {"header": "每个镜头都要保留品名字样。"},
            {"header": "The text stays readable throughout."},
            {"header": "Keep the label readable in every product close-up."},
            {"header": "每个特写都要保留品名。"},
            {"body": self.body + " Keep the word Tea visible."},
            {"body": self.body + " 切面上保留品牌名。"},
            {"body": self.body + " <d>Tea</d>"},
            {"slots": (3, 2)}, {"slots": (2,)}, {"meta": {"authored_shot_indices": [1, 2]}},
        ]:
            self.assertEqual(self.run_case(**args)["prompt"], self.prompt)

    def test_group_scopes_packaging_without_changing_remapped_references_or_title(self):
        source = ("[Shot 1]\nAn intro.\n[Shot 2]\nShow the green wrapper on <Picture 8>.\n"
                  "[Shot 3]\n" + self.body + "\n[Shot 4]\nUse <Picture 6> for the ending.")
        heading = self.prompt.replace("position.\n", 'position, and the closing on-screen line “Good tea”.\n')
        ending = ("[Shot 1] At 00:00.000,\nShow the green wrapper on <Picture 1>.\n"
                  "[Shot 2] At 00:02.000,\n<Picture 2> shows the cut cross-section.\n"
                  "[Shot 3] At 00:04.000,\nUse <Picture 3> for the ending.\n"
                  "overall_soundscape:\nSoft wrapper rustle.")
        meta = {"shot": 1, "authored_shot_indices": [1, 2, 3],
                "submitted_authored_cut_group": True, "raw_passthrough": True}
        plan = {"prompt": heading + "\n" + ending, "route_slot_1": 8, "route_slot_2": 3, "route_slot_3": 6}
        original = json.dumps(plan)

        outcome = json.loads(scope_texture_labels(original, source, json.dumps(meta)))
        self.assertEqual({**outcome, "prompt": plan["prompt"]}, plan)
        prompt = outcome["prompt"]
        self.assertIn("only in shots that explicitly call for readable packaging text", prompt)
        self.assertIn('and the closing on-screen line “Good tea”.', prompt)
        local = prompt.split("[Shot 2]")[1].split("[Shot 3]")[0]
        self.assertIn("Do not add overprinted packaging lettering", local)
        self.assertTrue(local.startswith(" At 00:02.000,\n<Picture 2> shows the cut cross-section.\n"))
        inline = plan["prompt"].replace("At 00:02.000,\n", "At 00:02.000, ")
        inline_plan = dict(plan, prompt=inline)
        inline_outcome = json.loads(scope_texture_labels(json.dumps(inline_plan), source, json.dumps(meta)))
        self.assertIn("[Shot 2] At 00:02.000, <Picture 2> shows the cut cross-section.\n",
                      inline_outcome["prompt"])
        self.assertIn("cut surface.\n[Shot 3]", inline_outcome["prompt"])
        self.assertTrue(prompt.endswith(ending.split("[Shot 3]")[1]))

        last_source = source.replace(self.body, "Keep the product centered.").replace(
            "Use <Picture 6> for the ending.", "<Picture 6> shows the final cross-section.")
        last_prompt = plan["prompt"].replace("Use <Picture 3> for the ending.",
                                             "<Picture 3> shows the final cross-section.")
        last_plan = dict(plan, prompt=last_prompt)
        last_outcome = json.loads(scope_texture_labels(json.dumps(last_plan), last_source, json.dumps(meta)))
        self.assertIn("<Picture 3> shows the final cross-section.\nRender the referenced",
                      last_outcome["prompt"])
        self.assertTrue(last_outcome["prompt"].endswith("cut surface.\noverall_soundscape:\nSoft wrapper rustle."))

        for invalid_plan, invalid_source, invalid_meta in [
            (dict(plan, route_slot_2=4), source, meta),
            (plan, source.replace(self.body, self.body + " Keep the package label."), meta),
            (plan, "Keep the logo legible throughout.\n" + source, meta),
            (plan, source, dict(meta, speaker_units=[{"voice": 1}])),
            (plan, source, dict(meta, authored_shot_indices=[1, 3, 4])),
        ]:
            serialized = json.dumps(invalid_plan)
            self.assertEqual(scope_texture_labels(serialized, invalid_source, json.dumps(invalid_meta)), serialized)
