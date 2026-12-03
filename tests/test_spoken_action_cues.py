import json
import unittest
from yunlu_nodes.spoken_action_cues import normalize_action_cues
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class SpokenActionTimingTests(unittest.TestCase):
    line = '<d>[Chinese]先看看，再尝尝。</d>'
    action = 'She raises the cup on “再尝尝”. '

    def test_single_speaker_action(self):
        expected = 'She raises the cup during the second spoken phrase. ' + self.line
        self.assertEqual(normalize_action_cues(self.action+self.line), expected)
        self.assertEqual(normalize_action_cues(expected), expected)

    def test_preserve_authored_text(self):
        for subject in ('She raises a label on', 'A caption reads: She raises a cup on',
                        'She points at the printed sign on'):
            text = subject + ' “先看看”. ' + self.line
            self.assertEqual(normalize_action_cues(text), text)
        for suffix in ('on the storefront', 'printed on the packaging'):
            text = 'She points on “先看看” ' + suffix + '. ' + self.line
            self.assertEqual(normalize_action_cues(text), text)

    def test_preserve_ambiguous_or_absent_dialogue(self):
        for line in ('', '<d>再尝尝，再尝尝。</d>', self.line+'<d>好的。</d>',
                     '<d>She raises the cup on “再尝尝”.</d>'):
            text = self.action+line
            self.assertEqual(normalize_action_cues(text), text)

    def test_private_switch_and_verbatim(self):
        node = PPCShotReferenceSceneRoute()
        plan = json.dumps(dict(prompt=self.action+self.line, route_slot_1=8))
        self.assertEqual(node.apply(plan,'','{}','')[0],plan)
        self.assertEqual(node.apply(plan,'','{"raw_passthrough": true}','',spoken_action_timing=True)[0],plan)
        result=json.loads(node.apply(plan,'','{}','',spoken_action_timing=True)[0])
        self.assertEqual(result,dict(prompt=normalize_action_cues(self.action+self.line),route_slot_1=8))
