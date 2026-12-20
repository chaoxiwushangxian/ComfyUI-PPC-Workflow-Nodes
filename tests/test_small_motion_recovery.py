import unittest
from unittest.mock import patch
import yunlu_nodes.silent_boundary_portrait as sb
import torch, json, cv2
import yunlu_nodes.prefix_motion as pm
class TestSmallMotionRecovery(unittest.TestCase):
 def setUp(self):
  self.z=torch.zeros(24,240,320,3)
  self.fallback=object()
 def test_early_transition(self):
  for value in (0.,1.,.55):
   x=torch.rand_like(self.z)*.15+.3
   x[9]=value
   with patch.object(cv2,'calcOpticalFlowFarneback',side_effect=AssertionError):
    self.assertIs(pm.retry_small_motion(x,5,self.fallback),self.fallback)
 def test_synthetic_translation(self):
  g=torch.Generator().manual_seed(42)
  tile=torch.rand(240,320,3,generator=g)*.1+.4
  self.assertIs(pm.retry_small_motion(torch.stack([torch.roll(tile,i,1) for i in range(24)]),4,self.fallback),self.fallback)
  tile=torch.from_numpy(cv2.GaussianBlur(torch.rand(240,320,3,generator=g).numpy(),(5,5),1))
  clean=torch.stack([torch.roll(tile,i,1) for i in range(20)])
  fallback=object()
  result=pm.retry_small_motion(torch.cat((self.z[:4],clean)),4,fallback)
  self.assertIsNot(result,fallback)
  self.assertEqual(result.shape,self.z.shape)
  j=0
  for frame in result:
   if j<len(clean) and torch.equal(frame,clean[j]):j+=1
  self.assertEqual(j,len(clean))
  self.assertTrue(torch.equal(result[-3:],clean[-3:]))
 def test_defaults(self):
  self.assertIs(sb.PPCSilentBoundaryPortrait.INPUT_TYPES()["optional"]["retry_small_motion"][1]["default"], False)
 def test_edges(self):
  for n in (0,1,2,3,9,True,4.0):
   self.assertIs(pm.retry_small_motion(self.z,n,self.fallback),self.fallback)
  for x in (self.z[:9],self.z.byte(),self.z[:,:,:100],self.z[...,0],self.z[:,0:1],self.z.expand_as(self.z)[:,:,:,:2]):
   self.assertIs(pm.retry_small_motion(x,5,self.fallback),self.fallback)
 def test_cut_static_and_invalid(self):
  for z in [self.z.clone(),self.z.clone().normal_().sigmoid(),self.z.clone().fill_(float('nan'))]:
   self.assertIs(pm.retry_small_motion(z,5,self.fallback),self.fallback)
  self.z[6:]=1
  self.assertIs(pm.retry_small_motion(self.z,4,self.fallback),self.fallback)
 def test_switch(self):
  for flag in (False,None,1,'true',True):
   with patch.object(sb,'find_prefix',return_value=5),patch.object(pm,'smooth_prefix',side_effect=lambda x,n,f:f),patch.object(pm,'retry_small_motion',return_value=self.z) as call:
    sb.PPCSilentBoundaryPortrait().apply(self.z,None,'{}',24,True,True,False,flag)
    self.assertEqual(call.call_count,int(flag is True))
 def test_speech(self):
  with patch.object(pm,'retry_small_motion') as call:
   for seg in ({'text':'Hello'},{'visual_only':False},{'visual_only':True,'text':'Hello'}):
    self.assertEqual(sb.PPCSilentBoundaryPortrait().apply(self.z,None,json.dumps(seg),24,True,True,True,True)[2],0)
   call.assert_not_called()
