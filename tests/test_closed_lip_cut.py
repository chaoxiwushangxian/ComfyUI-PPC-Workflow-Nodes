import json
import unittest
import numpy as np
import torch
from yunlu_nodes.closed_lip_cut import PPCClosedLipCut


class ClosedLip(unittest.TestCase):
    def setUp(self):
        self.script = ("[Shot 1] The woman smiles. <d>[Chinese]你好。</d>\n"
                       "[Shot 2] Hard cut to a close-up. No dialogue.")
        self.images = torch.zeros((60, 64, 96, 3))
        self.images[36:] = 1
        self.wave = torch.full((1, 2, 80000), .001)
        self.wave[:, :, :32000] = .1
        self.faces = []
        for i in range(60):
            points = np.zeros((478, 2))
            points[[61, 291, 13, 14]] = [[20, 30], [60, 30], [40, 30], [40, 38 if i < 24 else 30]]
            self.faces.append([dict(landmarks_xy=points)] if i < 36 else [])
        self.inputs = dict(eligible=True, script=self.script, images=self.images,
                           audio=dict(waveform=self.wave, sample_rate=32000), fps=24.,
                           landmarks=dict(frames=self.faces, image_size=(64, 96)),
                           asr_json=json.dumps(dict(text="你 好", timestamp=[[0, 500], [500, 1000]])),
                           speech_ranges="0.02-1.0")

    def keep(self, **changes):
        inputs = dict(self.inputs, **changes)
        flag, img, audio, _ = PPCClosedLipCut().align(**inputs)
        self.assertFalse(flag)
        self.assertIs(img, inputs['images'])
        self.assertIs(audio, inputs['audio'])

    def test_paired(self):
        self.assertFalse(PPCClosedLipCut.INPUT_TYPES()['required']['eligible'][1]['default'])
        flag, img, audio, info = PPCClosedLipCut().align(**self.inputs)
        self.assertTrue(flag, info)
        self.assertEqual(json.loads(info), dict(cut=26, original=36))
        self.assertTrue(torch.equal(img, torch.cat([self.images[:26], self.images[36:]])))
        self.assertTrue(torch.equal(audio['waveform'], torch.cat(
            [self.wave[..., :round(26*32000/24)], self.wave[..., 48000:]], -1)))

    def test_dynamic_and_sentence_gap(self):
        self.inputs['speech_ranges'] = "0.02-0.25,0.53-1.00"
        self.faces[25][0]['landmarks_xy'][14, 1] = 40
        self.assertEqual(json.loads(PPCClosedLipCut().align(**self.inputs)[3])['cut'], 28)

    def test_explicit_intent(self):
        for x in [False, 1, 'true', None]:
            self.keep(eligible=x)
        for x in ["Pause", "Hold", "after speaking", "停顿", "吸气", "[Shot 3]", "<d>extra</d>"]:
            self.keep(script=self.script + x)
        self.keep(script=self.script.replace("No dialogue", "Dialogue"))
        self.keep(script=self.script.replace("Hard cut", "Dissolve"))

    def test_timing(self):
        for x in ["", "0.1-1.8", "0.1-0.4", "0.1-1.0,1.2-1.55", "0.1-1.0,0.8-1.0"]:
            self.keep(speech_ranges=x)
        for x in ["{}", "", self.inputs['asr_json'].replace("1000", "1000.1"),
                  json.dumps(dict(text="你 们", timestamp=[[0, 500], [500, 1000]]))]:
            self.keep(asr_json=x)
        self.keep(fps=25)
        self.keep(audio=dict(sample_rate=32000, waveform=self.wave[..., :-3000]))

    def test_ambiguous_face(self):
        self.faces[40] = self.faces[1]
        self.keep()
        self.faces[40] = []
        self.faces[13].append(self.faces[13][0])
        self.keep()
        self.faces[13] = []
        self.keep()

    def test_no_closure(self):
        for i in range(24, 36):
            self.faces[i] = self.faces[0]
        self.keep()

    def test_action_and_cut(self):
        self.images[30] = .1
        self.keep()
        self.images[30:] = 0
        self.keep()

    def test_late_sound_or_click(self):
        self.wave[0, 1, 42000:45000] = .2
        self.keep()
        self.wave[0, 1, 42000:45000] = .001
        self.wave[0, 1, 48000] = .5
        self.keep()
