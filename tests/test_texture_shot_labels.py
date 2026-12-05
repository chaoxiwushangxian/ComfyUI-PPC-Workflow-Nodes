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
