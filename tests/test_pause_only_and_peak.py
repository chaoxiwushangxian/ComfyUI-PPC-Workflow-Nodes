import unittest
import shutil
import torch
import numpy as np
from yunlu_nodes.audio_peak_limiter import PPCAudioPeakLimiter
from yunlu_nodes.single_speaker_pause import PPCSingleSpeakerPauseContact


class TestPauseOnly(unittest.TestCase):
    def test_speech_guard(self):
        frames = torch.full((32,112,112,3), .4)
        frames[14,50:64,42:70] = 0
        a = torch.full((1,1,32000),.15)
        a[:,:,9000:22000] = 0
        def face(g):
            p = np.full((478,2),56,dtype=float)
            p[[33,263,61,291,1]] = [[28,30],[84,30],[41,56],[71,56],[56,40]]
            p[14,1] += 30*g
            return [dict(landmarks_xy=p)]
        def run(f):
            return PPCSingleSpeakerPauseContact().apply(
                frames,dict(waveform=a,sample_rate=24000),
                dict(frames=f,image_size=(112,112)),24.,pause_only=True)
        f = [face(.25 if i in (4,14,27) else .01) for i in range(32)]
        result,count = run(f)
        self.assertEqual(count,1)
        self.assertEqual(torch.where((result!=frames).flatten(1).any(1))[0].tolist(),[14])
        for gaps in [[0]*32,[.17]*32,np.linspace(0,.4,32)]:
            self.assertEqual(run([face(g) for g in gaps])[1],0)
        for bad in [[],face(.2)*2]:
            other = f.copy()
            other[13] = bad
            self.assertEqual(run(other)[1],0)
        a.fill_(.15)
        self.assertEqual(run(f)[1],0)
        a.zero_()
        self.assertEqual(run(f)[1],0)


class TestLimiter(unittest.TestCase):
    def test_bypass(self):
        x = dict(waveform=torch.zeros(1,1,8),sample_rate=24000)
        self.assertIs(PPCAudioPeakLimiter().limit(x)[0],x)
        x["waveform"].fill_(float("nan"))
        with self.assertRaises(ValueError):
            PPCAudioPeakLimiter().limit(x)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_timing(self):
        for sr,c,n in [(24000,1,4800),(48000,2,4800),(16000,1,8)]:
            x = torch.zeros(2,c,n)
            x[0,0,n//2] = 1.25
            x[1] = .1
            y = PPCAudioPeakLimiter().limit(dict(waveform=x,sample_rate=sr))[0]["waveform"]
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(torch.equal(x[1],y[1]))
            self.assertLessEqual(y.abs().max().item(),.84001)
            self.assertGreater(y.max().item(),.8)
            self.assertEqual(y[0,0].argmax().item(),n//2)
            self.assertEqual(x.max().item(),1.25)
