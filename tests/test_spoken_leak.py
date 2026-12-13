"""Regression checks for explicit cross-line identity and short reference leaks."""
import json
import unittest
import torch
from yunlu_nodes.spoken_reference_guard import PPCSpokenReferenceFrameGuard


class BriefLeak(unittest.TestCase):
    def setUp(self):
        r=torch.Generator().manual_seed(726)
        self.face=torch.rand((1,48,64,3),generator=r)
        self.product=torch.rand((1,48,32,3),generator=r)
        self.leak=torch.nn.functional.interpolate(self.face[:,:,8:-8].permute(0,3,1,2),size=(48,32),mode='area').permute(0,2,3,1)
        self.body=torch.full((14,48,32,3),0.1)
        self.body[10]=self.product[0]

    def check(self, frames, tag='', **opts):
        seg=dict(shot=0,text='hello',visual_only=False,original_reference_slots=True,route_slot_3=2,**opts)
        y,n=PPCSpokenReferenceFrameGuard().apply(frames,json.dumps(seg),'[Shot 1]\nPresenter speaks. '+tag,24,
             ref_3=self.face,ref_2=self.product,preserve_on_ambiguity=True)
        idx=torch.where((frames!=y).flatten(1).any(1))[0].tolist()
        self.assertEqual(n,len(idx))
        return idx

    def test_leader_other_product_later(self):
        x=torch.cat([self.leak,self.leak,self.body])
        self.assertEqual(self.check(x),[0,1])
        self.assertEqual(self.check(x,first_frame_enabled=True,first_frame_slot=3),[])
        for cue in ['快闪','证书','插画','montage','snap zoom']:
            self.assertEqual(self.check(x,cue),[])

    def test_other_product_cannot_mask_a_cropped_flash(self):
        tail=self.body.repeat(7,1,1,1)
        x=torch.cat([self.body[:5],self.leak,self.leak,tail])
        self.assertEqual(self.check(x),[5,6])
        self.assertEqual(self.check(x,'授权插画'),[])

    def test_short_left_context(self):
        for n in (1,2):
            x=torch.cat([self.body[:n],self.leak,self.leak,self.body[:6]])
            self.assertEqual(self.check(x),[n,n+1])
            self.assertEqual(self.check(x[1:] if n==1 else x,'授权插画'),[])
            self.assertEqual(self.check(torch.cat([self.body[:n],self.leak,self.body[:6]])),[])

    def test_two_clear_edges_only(self):
        x=torch.cat([self.body[:5],self.leak,self.leak,self.body[:6]])
        self.assertEqual(self.check(x),[5,6])
        self.assertEqual(self.check(x,continuation=True),[])
        self.assertEqual(self.check(x,authored_shot_windows=[{}]),[])
        self.assertEqual(self.check(torch.cat([self.body[:5],self.leak.expand(8,-1,-1,-1),self.body[:6]])),[])
