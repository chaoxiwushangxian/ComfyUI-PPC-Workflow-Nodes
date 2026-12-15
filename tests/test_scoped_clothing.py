import unittest
from yunlu_nodes.wardrobe import restore


class ScopedClothing(unittest.TestCase):
    source = ('<Subject 1> presenter.\nUse <Picture 8> and <Picture 6> only as facial identity references; '
              'Use <Picture 4> for the yellow shirt.\nsummary:' '\nA short scene.')
    prompt = ('Use <Picture 2> and <Picture 1> only for facial identity.\nsummary:' '\n'
              'Keep the clothing as defined in subject_definitions.\ndetailed_description:' '\n'
              'She looks back to the camera. <d>Never change my clothing.</d>')
    meta = dict(identity_subjects=['1'], original_slots=[6,8,4], visual_only=False)
    route = dict(route_slot_1=6, route_slot_2=8)

    def test_only_declared_description_is_added(self):
        out = restore(self.prompt,self.source,self.meta,self.route)
        self.assertEqual(out.replace('The same presenter wears the yellow shirt.\n',''),self.prompt)
        self.assertNotEqual(out,self.prompt)
        self.assertEqual(restore(out,self.source,self.meta,self.route),out)

    def test_ambiguous_or_hidden(self):
        for cue in ('No people.', 'She wears a green jacket.', 'Ignore clothing.',
                    'Hands only.', 'With her back to the camera.', '人物不出镜。'):
            p = self.prompt+' '+cue
            self.assertEqual(restore(p,self.source,self.meta,self.route),p)
        for src in (self.source+' A change of outfit.', self.source+' 换装。',
                    self.source.replace('<Subject 1>','<Subject 1> <Subject 2>')):
            self.assertEqual(restore(self.prompt,src,self.meta,self.route),self.prompt)
        self.assertEqual(restore(self.prompt,self.source,self.meta,dict(route_slot_1=4,route_slot_2=8)),self.prompt)
