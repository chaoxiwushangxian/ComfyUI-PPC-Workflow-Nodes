import unittest
import numpy as np
from yunlu_nodes import quiet_tail as q

class TestPeakContext(unittest.TestCase):
 def setUp(self):
  self.s=q.rate
  self.x=np.zeros((self.s*3,2),dtype=np.float32)
  self.x[self.s//2:2*self.s]=.36*np.sin(np.arange(3*self.s//2)*.05)[:,None]
  self.x[self.s:self.s+3]=1.
  self.v=[[(.4,1.7)],[(.5,1.8)]]
 def ok(self,x=None,v=None,edges=None,actions=None):
  if x is None:x=self.x
  return q._supported_peaks(x,0,x,v or self.v,edges or [0,3],actions or [],4)
 def test_default(self):
  self.assertIs(q.PPCQuietTail.INPUT_TYPES()['optional']['protect_peak_context'][1]['default'],False)
 def test_sustained(self):
  self.assertTrue(self.ok())
 def test_two_masks(self):
  for v in [[[]],[self.v[0],[]],[[(.91,1.6)],self.v[1]],[self.v[0],[(.1,1.1)]]]:self.assertFalse(self.ok(v=v))
 def test_edges(self):
  for z in [.95,1,1.08]:self.assertFalse(self.ok(edges=[0,z,3]))
 def test_action(self):self.assertFalse(self.ok(actions=[4]))
 def test_hit(self):
  x=self.x*0;x[self.s]=1
  self.assertFalse(self.ok(x))
 def test_click_after_silence(self):
  self.x[:self.s]=0
  self.assertFalse(self.ok())
 def test_saturation(self):
  self.x[self.s:self.s+100]=1
  self.assertFalse(self.ok())
 def test_invalid(self):
  for z in [np.nan,np.inf,1.2]:
   x=self.x.copy();x[self.s]=z
   self.assertFalse(self.ok(x))
 def test_gap(self):
  y=np.random.default_rng(123).normal(0,.03,self.x.shape)
  votes=[(0,.7),(1.25,2)]
  self.assertFalse(q._short_ambience_gap(y,.7,1.25,votes,[0,3]))
  self.assertTrue(q._short_ambience_gap(y,.7,1.25,votes,[0,3],True))
  self.assertFalse(q._short_ambience_gap(y,.7,1.25,votes,[0,1,3],True))
  self.assertFalse(q._short_ambience_gap(y,.7,1.25,[],[0,3],True))
  self.assertFalse(q._short_ambience_gap(y,.7,1.25,votes,[0,3],1))
  y[self.s]=1
  self.assertFalse(q._short_ambience_gap(y,.7,1.25,votes,[0,3],True))
