import unittest
from yunlu_nodes.visible_wardrobe import GENERIC, restore
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class Ensemble(unittest.TestCase):
    def setUp(self):
        self.head = (
            "subject_definitions:\n"
            "<Subject 4> is Person D, a dancer wearing a green gown; "
            "their identity and appearance follow <Picture 5>.\n"
            "<Subject 9> is Person Y, a musician wearing a silver suit; "
            "his identity and appearance follow <Picture 8>.\n"
        )
        self.shot = ("Person Y follows <Picture 8> and Person D follows <Picture 5>; "
                     "both are visible in the same frame.")
        self.section = "summary:\nStage.\ndetailed_description:\n[Shot 1]\n"
        self.source = self.head + self.section + self.shot
        self.view = self.shot.replace("8", "1").replace("5", "3")
        self.prompt = GENERIC+'\n'+self.view+'\ndetailed_description:\n[Shot 1]\n'+self.view
        self.meta = dict(shot=0, visual_only=True)
        self.route = dict(route_slot_1=8, route_slot_2=6, route_slot_3=5)

    def test_opt_in(self):
        setting = PPCShotReferenceSceneRoute.INPUT_TYPES()['optional']['restore_visible_wardrobe']
        self.assertIs(setting[1]['default'], False)

    def test_reordered_pair(self):
        result = restore(self.prompt, self.source, self.meta, self.route)
        self.assertEqual(result, self.prompt.replace('summary:',
                         'Person Y wears a silver suit.\nPerson D wears a green gown.\nsummary:', 1))
        self.assertEqual(restore(result, self.source, self.meta, self.route), result)

    def test_three_distinct(self):
        third = ("<Subject 3> is Person J, an acrobat wearing a yellow hoodie; "
                 "her identity and appearance follow <Picture 4>.\n")
        shot = self.shot.replace('both', 'Person J follows <Picture 4>; all')
        source = self.head+third+self.section+shot
        prompt = self.prompt.replace('both', 'Person J follows <Picture 4>; all')
        result = restore(prompt, source, self.meta, dict(self.route, route_slot_4=4))
        self.assertIn('Person J wears a yellow hoodie.', result)
        self.assertEqual(result.count(' wears '), 3)

    def test_never_guess(self):
        for bad in ('not wearing a green gown', 'wearing a jacket, red shorts',
                    'wearing a jacket instead of a gown', 'wearing a gown if needed',
                    'wearing a different dress', 'wearing the other suit'):
            self.assertEqual(restore(self.prompt, self.source.replace('wearing a green gown', bad),
                                     self.meta, self.route), self.prompt)
        for extra in ('Person Y changes clothes.', 'Person D is off camera.', '仅手出镜',
                      'Person D is absent.', '换装后入场', 'A voice-over.', '<d>Hi!</d>',
                      'Person Y follows <Picture 3>.', '[Shot 1]\nUnknown.',
                      'Person Y wears a blue shirt.', 'Person J appears.', 'Person D has short sleeves.',
                      'Do not keep both visible.'):
            self.assertEqual(restore(self.prompt, self.source+'\n'+extra,
                                     self.meta, self.route), self.prompt, extra)
        for m in ({'visual_only': False}, {'text': 'talk'}, {'guide_enabled': True},
                  {'first_frame_enabled': True}, {'continuation': True}, {'shot': 1}):
            self.assertEqual(restore(self.prompt, self.source, dict(self.meta, **m), self.route),
                             self.prompt)
        for r in ({'route_slot_3': 8}, {'route_slot_9': 5}, {'authored_insert_enabled': True}):
            self.assertEqual(restore(self.prompt, self.source, self.meta, dict(self.route, **r)),
                             self.prompt)
        mismatch = self.prompt.replace('Person Y', 'Person D', 1)
        self.assertEqual(restore(mismatch, self.source, self.meta, self.route), mismatch)
