from copy import deepcopy
import json
import unittest

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS


class OpeningClauseProjectionTests(unittest.TestCase):
    def setUp(self):
        self.node = NODE_CLASS_MAPPINGS["PPCOpeningClauseProjection"]()
        self.prompt = (
            "[Shot 1]\nBeat 1. She lifts the lid. <d>[Chinese]箱子打开以后，</d>\n"
            "Beat 2. As the next line begins, she points inside.\n<d>[Chinese]我们就能看见里面了。</d>\n"
            "Beat 3. She brings it forward. <d>[Chinese]大家请看。</d>"
        )
        self.rows = [
            dict(source_block=index, shot=0, subject="1", voice=1, language="Chinese", text=text)
            for index, text in enumerate(("箱子打开以后，", "我们就能看见里面了。", "大家请看。"))
        ]
        self.segment = dict(segment_index=0, shot=0, native_audio=True, source_blocks=[0, 1, 2],
                            speaker_units=[{key: row[key] for key in ("source_block", "subject", "voice")}
                                           for row in self.rows])

    def apply(self, prompt=None, segment=None, rows=None, enabled=True):
        return self.node.apply(
            self.prompt if prompt is None else prompt,
            json.dumps(self.segment if segment is None else segment),
            json.dumps({"rows": self.rows if rows is None else rows}), enabled,
        )[0]

    def test_opening_words_and_later_dialogue_are_preserved(self):
        output = self.apply()
        self.assertIn("<d>[Chinese]箱子打开以后，我们就能看见里面了。</d>", output)
        self.assertIn("As the second clause begins, she points inside.", output)
        self.assertTrue(output.endswith("Beat 3. She brings it forward. <d>[Chinese]大家请看。</d>"))
        self.assertEqual(output.count("<d>"), 2)

    def test_disabled_or_invalid_input_preserves_the_original(self):
        self.assertEqual(self.apply(enabled=False), self.prompt)
        self.assertEqual(self.node.apply(self.prompt, "{", "{}", True), (self.prompt,))

    def test_separate_speakers_and_explicit_timing_do_not_merge(self):
        for field, value in (("subject", "2"), ("voice", 2), ("pause_before", 0.3),
                             ("offscreen_voiceover", True), ("participants", [{"subject": "2"}])):
            with self.subTest(field=field):
                rows = deepcopy(self.rows)
                rows[1][field] = value
                self.assertEqual(self.apply(rows=rows), self.prompt)
        for field, value in (("guide_enabled", True), ("authored_shot_windows", [{}]), ("shot", 1)):
            with self.subTest(field=field):
                self.assertEqual(self.apply(segment={**self.segment, field: value}), self.prompt)
        timed = self.prompt.replace("she points", "after 2 seconds she points")
        self.assertEqual(self.apply(prompt=timed), timed)
