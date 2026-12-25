import unittest
from ppc_workflow_nodes.shot_visibility import _shot_contract, _shot_setting


class TestShotSetting(unittest.TestCase):
    def render(self,body,header="An ordinary day.",scene=None,**flags):
        env = 'No environment reference is supplied: keep the environment consistent with the character reference; do not invent a different room or add furniture, walls or windows that are not shown.'
        seg = dict(shot=0, visual_only=False, guide_enabled=False, text="Check.",
                   speaker_units=[{"subject":"1"}], identity_subjects=["1"],
                   declared_subjects=["1"], subject_roles={"1":"person"})
        seg.update(flags)
        cue = body+"\n<Subject 1> speaks: <d>Check.</d>"
        script = "summary:\n"+header+"\ndetailed_description:\n[Shot 1]\n"+cue
        prefix = ("subject_definitions:\nsummary:\nLocal shot.\nretention_analysis:\n"
                  "MULTI-WINDOW SYSTEM CONSTRAINTS (test) "+env+"\nMouth logic: one\n"
                  "The lips are closed on the first frame; speak until the window ends.\n")
        raw = prefix+"detailed_description:\n[Shot 1]\n"+cue
        out = _shot_contract(raw,script,seg,scene)
        self.assertTrue(out.endswith(cue))
        return out

    def test_location(self):
        for body,loc in [('Chest-up. <Subject 1> stands in the workshop.', 'in the workshop'),
                         ('面部特写。人物站在工厂车间。','站在工厂车间'),
                         ('Hands only at the bedside.','at the bedside')]:
            text=self.render(body,'A warm kitchen setting.')
            self.assertIn('Setting: '+loc,text)
            self.assertNotIn('kitchen',text)
            self.assertNotIn('consistent with the character reference',text)
        self.assertIn('hands and sleeves only',self.render('Hands only in the kitchen.'))
        self.assertIn('Setting: A warm kitchen setting', self.render('Face visible.', 'A warm kitchen setting.'))

    def test_guard(self):
        for extra in ['A label reads "in the kitchen".','Not in the workshop.',
                      'A screen shows a host in the living room.', 'In the kitchen. At the office.',
                      '在车间转场。','原图背景。在厨房。','<d>in the office</d>']:
            self.assertFalse(_shot_setting(extra,'',{}))
        for flag in ['transition','last_frame_enabled','reference_video','source_video',
                     'boundary_image_inherit','authored_insert_windows','first_frame_enabled','guide_enabled']:
            self.assertNotIn('Setting:',self.render('Chest-up in the workshop.','A warm kitchen setting.',**{flag:True}))
        for phrase in ['Flashback.','Keep the background.','Dissolve.','一镜到底。','闪回。']:
            self.assertNotIn('Setting:',self.render('Chest-up in the workshop. '+phrase,'A warm kitchen setting.'))
        self.assertNotIn('Setting:',self.render('Chest-up in the workshop.',scene=1))
