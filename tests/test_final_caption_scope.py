import json
import unittest

from ppc_workflow_nodes.auto_duration_text import build_duration_projection


class FinalCaptionScopeTests(unittest.TestCase):
    def test_shared_label_and_caption_in_separate_shots(self):
        clause = ', and the closing on-screen line “Good night” appearing only in the final shot from 00:08.000 to 00:10.000'
        label = 'Retain the physical package label “Milk”'
        dialogue = '<d>[English]Milk' + clause + '.</d>'
        prompt = 'detailed_description:\n' + label + clause + '.\n' + dialogue + '\noverall_soundscape:\nQuiet.'
        segments = [dict(shot=i, segment_index=i, prompt=prompt) for i in range(2)]
        shots = [dict(source_start=i * 8, source_end=i * 8 + 2, planned_seconds=2,
                      source_local_clock=False, output_start=i * 48, rows=[], source_tail=None)
                 for i in range(2)]
        plan = json.dumps(dict(mode="without_voice", segments=segments,
                               duration_estimate=dict(budget_sufficient=True, shots=shots)))
        for index, segment in enumerate(segments):
            projected = build_duration_projection(json.dumps(segment), plan)["duration_projection"]["projected_detail"]
            self.assertIn(label, projected)
            self.assertIn(dialogue, projected)
            self.assertEqual(projected.count('closing on-screen line'), 1 + index)
            if index:
                self.assertIn('final shot from 00:00.000 to 00:02.000', projected)
