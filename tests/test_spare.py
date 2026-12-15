import unittest
import torch
from yunlu_nodes.spare import eligible, stretch

class FreeMotionTests(unittest.TestCase):
    def setUp(self):
        self.r=dict(shot=0,visual_only=True,text='',speaker_units=[],source_blocks=[])
        self.s='[Shot 1] Hands only. Completely silent footage.\n[Shot 2] Product only. No audio.'
    def test_free(self):
        self.assertTrue(eligible(self.r,self.s,False,False))
        self.assertTrue(eligible(self.r,self.s+'\noverall_soundscape:\nNo audio.',False,False))
    def test_clock(self):
        for key in ['first_frame_enabled','last_frame_enabled','guide_enabled','raw_passthrough','carry_image','internal_split_origin','locked_speech_windows','continuation','authored_insert_enabled','authored_shot_windows','check_cut_only']:
            self.assertFalse(eligible(dict(self.r,**{key:True}),self.s,False,False))
        for kw in [dict(authored_start=0),dict(text='word'),dict(speaker_units=[1]),dict(source_blocks=[1]),dict(visual_only=False)]:
            self.assertFalse(eligible(dict(self.r,**kw),self.s,False,False))
        self.assertFalse(eligible(self.r,self.s,True,False))
        self.assertFalse(eligible(self.r,self.s,False,True))
    def test_cues(self):
        for label in ['clink','sync','timed','拍手','轻响','1秒','certificate','插画','指定尾帧','<d>台词</d>','not completely silent','不要无声','voice','music','<Audio 1>','jump cut','dialogue']:
            self.assertFalse(eligible(self.r,self.s.replace('Hands only.', 'Hands only. '+label),False,False),label)
        self.assertFalse(eligible(self.r,self.s+'\noverall_soundscape:\nSoft rain.',False,False))
        self.assertFalse(eligible(self.r,self.s.replace('Completely silent footage.', 'No speech.'),False,False))
    def test_unsafe(self):
        v=torch.zeros(36,32,32,3)
        for n in (1,2,3,4,5):
            self.assertIsNone(stretch(v,n))
        v[10]=float('nan')
        self.assertIsNone(stretch(v,3))
