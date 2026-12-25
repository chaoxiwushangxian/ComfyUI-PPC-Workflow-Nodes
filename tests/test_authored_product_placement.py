import unittest
from ppc_workflow_nodes.shot_visibility import _shot_contract

class TestPlacement(unittest.TestCase):
    def check(self, direction, expected, words="Check.", **flags):
        old = '{{product_ref}} is the product held and shown by <Subject 1>. Its shape, color, buttons, materials and printed details come only from {{product_ref}} and stay unchanged; it is the only handheld object, held naturally in one hand.'
        seg = dict(shot=0, visual_only=False, guide_enabled=False, text=words,
                   speaker_units=[{"subject":"1"}], identity_subjects=["1"],
                   declared_subjects=["1"], subject_roles={"1":"person"})
        seg.update(flags)
        prefix = ("subject_definitions:\n{{person_ref}} is <Subject 1>, the only person.\n"+old+
                  "\nMouth logic: show mouth\nsummary:\nStore.\nretention_analysis:\n"
                  "MULTI-WINDOW SYSTEM CONSTRAINTS (test)\n"
                  "The lips are closed on the first frame; speak until the window ends.\n")
        script = "[Shot 1]\n"+direction+"\n<d>"+words+"</d>"
        out = _shot_contract(prefix+script,script,seg,1)
        self.assertEqual(old not in out, expected, direction)
        self.assertTrue(out.endswith(script))
        self.assertEqual(out.count('{{product_ref}}'),2)
        self.assertEqual(out.count('{{person_ref}}'),1)

    def test_actions(self):
        for action in ['rests one hand beside it','sets down the item','picks up the item',
                       'uses both hands','双手托着商品','放在桌面上','平放','保持不动']:
            self.check('Chest-up. '+action,True)
        self.check('Hands only. The device stays flat and stationary.',True)
        self.check('只露手。手指按按钮，商品静置。',True)

    def test_protected(self):
        self.check('Chest-up. Holds it naturally in one hand.',False,'放下。both hands.')
        self.check('Chest-up. Flashback. Product stays flat.',False)
        self.check('Face visible. Hands only. Product stays flat.',False)
        for flag in ['first_frame_enabled','last_frame_enabled','continuation','guide_enabled',
                     'authored_shot_windows','raw_passthrough','internal_split_origin','visual_only']:
            self.check('Hands only. Product stays flat.',False,**{flag:True})
