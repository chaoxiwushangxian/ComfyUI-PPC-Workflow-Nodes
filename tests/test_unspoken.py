"""Exercise non-speaking events without any media or real dialogue."""
import torch
import unittest
from types import SimpleNamespace as NS
import test_closed_context
from test_refine_turn_isolation import fixture
from yunlu_nodes.native_speaker_windows.turn_isolation import compact, compile_events


class TestUnspoken(unittest.TestCase):
    def test_no_speech_text_does_not_feed_sound(self):
        # Word vectors for a non-speaking event survive on their own path,
        # and are invisible to target audio even after several blocks.
        for mode in ('relay_closed','refine_closed'):
            f,trace,_ = test_closed_context.TestClosedContext().pipeline(mode)
            x = torch.zeros(107,4)
            x[4:6] = 1
            for _ in range(5):
                x = f(x)
                self.assertGreater(float(x[4:6].sum()),0)
                self.assertEqual(float(x[10:98].abs().max()),0)
            self.assertEqual(trace['calls'][0],5)

    def test_no_empty_audio_rows(self):
        for n in (801,802,803):
            for order in ((0,1,2,1,2,0),(0,2,1,2,1,0),(2,0,1,0,1,2)):
                cuts = [0,80,160,240,321,401,481]
                rows = tuple((cuts[i],cuts[i+1],2+2*i,4+2*i,s) for i,s in enumerate(order))
                end = 43+2*n
                layout = NS(segments=[(0,14,'text'),(14,32,'ref_img'),(32,36,'ref_audio'),
                                      (36,43,'ref_audio'),(43,end,'audio'),(end,end+9,'video')],
                            signature=(n,))
                spec = rows,(4,7),14
                _,(m,_,_),_,_ = compact(layout,spec,'cpu',close_context=True)
                _,legacy,_,_ = compact(layout,spec,'cpu')
                self.assertTrue(m.any(1).all())
                self.assertTrue(torch.equal(m[:n],m[n:]))
                self.assertTrue(torch.equal(legacy[:,14:],m[:,14:]))
                self.assertTrue(legacy[:,:2].all())
                for i,s in enumerate(order):
                    a=(cuts[i]*10+2)//6
                    b=n if i+1==len(order) else (cuts[i+1]*10+2)//6
                    self.assertTrue(m[a:b,25+a:25+b].all())
                    self.assertTrue(m[a:b,25+n+a:25+n+b].all())
                    expected=torch.zeros(25,dtype=torch.bool)
                    if s:
                        expected[2+2*i:4+2*i]=True
                        if s==1:expected[14:18]=True
                        else:expected[18:25]=True
                    self.assertTrue(torch.equal(m[a:b,:25],expected.expand(b-a,-1)))

    def test_default_includes_legacy_action_text(self):
        p,b,l=fixture()
        _,m,_,_=compact(l,compile_events(p,b),'cpu')
        self.assertTrue(m[19,4:6].all())
        self.assertTrue(m[59,4:6].all())
