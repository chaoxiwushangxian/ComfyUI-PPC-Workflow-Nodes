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

    def test_last_word_requires_a_complete_frame(self):
        for end in (1042, 1083):
            self.keep(asr_json=self.inputs['asr_json'].replace("1000", str(end)))
        self.keep(speech_ranges="0.02-1.05")
        ok, _, _, info = PPCClosedLipCut().align(**dict(
            self.inputs, asr_json=self.inputs["asr_json"].replace("1000", "1041")))
        self.assertTrue(ok)
        self.assertEqual(json.loads(info)["cut"], 26)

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

    def nod_case(self):
        self.inputs["script"] = self.script.replace("smiles", "nods gently")
        for i in range(36):
            xy = self.faces[i][0]["landmarks_xy"]
            xy[[33, 263, 1]] = [[16, 14], [64, 14], [40, 23]]

    def test_nod_during_release_is_kept(self):
        self.nod_case()
        for i, drop in enumerate([0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0], 25):
            self.faces[i][0]["landmarks_xy"][:, 1] += drop
            self.images[i, 15+drop:25+drop, 25:45] = .1
        self.keep()

    def test_nod_pitch_without_translation_is_kept(self):
        self.nod_case()
        self.faces[30][0]["landmarks_xy"][1, 1] += 4
        self.keep(script=self.script.replace("smiles", "轻点头"))

    def test_nod_settled_before_closure(self):
        self.nod_case()
        self.faces[15][0]["landmarks_xy"][:, 1] += 5
        self.faces[30][0]["landmarks_xy"][:, 1] += .3
        self.assertTrue(PPCClosedLipCut().align(**self.inputs)[0])

    def test_nod_unreliable_landmarks_are_kept(self):
        self.nod_case()
        xy = self.faces[30][0]["landmarks_xy"]
        xy[1, 0] = float("nan")
        self.keep()
        xy[1, 0] = 40
        xy[33] = xy[263]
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

    def lazy(self, provided=(), **changes):
        actual = dict(self.inputs, **changes)
        node = PPCClosedLipCut()
        names = ("speech_ranges", "asr_json", "landmarks")
        inputs = dict(actual)
        for key in names:
            if key not in provided:
                inputs[key] = None
        requests = []
        for _ in range(4):
            needed = node.check_lazy_status(**inputs)
            if not needed:
                break
            self.assertEqual(len(needed), 1)
            key = needed[0]
            self.assertIsNone(inputs[key])
            requests.append(key)
            inputs[key] = actual[key]
        self.assertFalse(node.check_lazy_status(**inputs))
        lazy = node.align(**inputs)
        direct = node.align(**actual)
        self.assertEqual(lazy[0], direct[0])
        self.assertTrue(torch.equal(lazy[1], direct[1]))
        self.assertTrue(torch.equal(lazy[2]["waveform"], direct[2]["waveform"]))
        return requests

    def test_lazy_order_and_cached_inputs(self):
        names = ("speech_ranges", "asr_json", "landmarks")
        schema = PPCClosedLipCut.INPUT_TYPES()["required"]
        self.assertTrue(all(schema[k][1]["lazy"] for k in names))
        for mask in range(8):
            got = [k for j, k in enumerate(names) if mask & (1 << j)]
            self.assertEqual(self.lazy(got), [k for k in names if k not in got])

    def test_lazy_failures(self):
        self.assertEqual(self.lazy(eligible=False), [])
        self.assertEqual(self.lazy(script=self.script+" pause"), [])
        self.assertEqual(self.lazy(fps=25), [])
        self.assertEqual(self.lazy(speech_ranges="0.0-1.51"), ["speech_ranges"])
        self.assertEqual(self.lazy(speech_ranges=""), ["speech_ranges"])
        self.assertEqual(self.lazy(asr_json="{}"), ["speech_ranges", "asr_json"])
        self.images[36:] = 0
        self.assertEqual(self.lazy(), ["speech_ranges"])

    def test_lazy_grid_boundaries(self):
        for b in (12, 25, 26, 27, 36, 52, 53):
            images = torch.zeros_like(self.images)
            images[b:] = 1
            faces = self.faces[:24] + [self.faces[25]] * max(0, b-24)
            faces = faces[:b] + [[]] * (60-b)
            self.lazy(images=images, landmarks=dict(frames=faces, image_size=(64, 96)))

    def test_lazy_one_frame_margin_does_not_request_face_analysis(self):
        self.images[25:] = 1
        self.faces[25:] = [[]] * 35
        self.assertEqual(self.lazy(), ["speech_ranges"])
        self.assertEqual(self.lazy(speech_ranges="0.02-0.95"), ["speech_ranges", "asr_json"])
        self.assertEqual(self.lazy(["asr_json"]), ["speech_ranges"])

    def test_lazy_first_feasible_cut_retains_last_syllable(self):
        self.images[26:] = 1
        self.faces[26:] = [[]] * 34
        self.faces[23] = self.faces[24]
        flag, _, _, info = PPCClosedLipCut().align(**self.inputs)
        self.assertTrue(flag, info)
        self.assertEqual(json.loads(info), dict(cut=25, original=26))
        self.assertEqual(self.lazy(), ["speech_ranges", "asr_json", "landmarks"])

    def test_lazy_second_block(self):
        images = torch.zeros((100, 64, 96, 3))
        images[81:] = 1
        faces = [self.faces[0]] * 48 + [self.faces[25]] * 33 + [[]] * 19
        snd = torch.full((1, 2, 133333), .001)
        snd[..., :64000] = .1
        args = dict(images=images, landmarks=dict(frames=faces, image_size=(64, 96)),
                    audio=dict(waveform=snd, sample_rate=32000), speech_ranges="0.1-2.0",
                    asr_json=json.dumps(dict(text="你 好", timestamp=[[0, 1200], [1200, 2000]])))
        self.assertEqual(self.lazy(**args), ["speech_ranges", "asr_json", "landmarks"])


    def scoped_inputs(self):
        script = self.script.replace("[Shot 1]", "[Shot 1] From 00:00.000 to 00:01.500,")
        script = script.replace("[Shot 2]", "[Shot 2] From 00:01.500 to 00:02.200,")
        return dict(self.inputs, script=script, scope_cut_duration=True,
                    speech_ranges="0.02-1.0,1.5-2.0")

    def test_scoped_lips_opt_in(self):
        node = PPCClosedLipCut()
        self.assertIs(node.INPUT_TYPES()["optional"]["scope_cut_duration"][1]["default"], False)
        args = self.scoped_inputs()
        for flag in (False, None, 1, "true"):
            self.assertFalse(node.align(**dict(args, scope_cut_duration=flag))[0])
        data = {k: v for k, v in args.items() if k not in ("landmarks", "asr_json", "speech_ranges")}
        for field in ("speech_ranges", "asr_json", "landmarks"):
            self.assertEqual(node.check_lazy_status(**data), [field])
            data[field] = args[field]
        flag, video, audio, detail = node.align(**data)
        self.assertTrue(flag, detail)
        self.assertEqual(len(video), 53)
        self.assertEqual(json.loads(detail), dict(cut=29, original=36))
        self.assertTrue(torch.equal(video[29:], self.images[36:]))
        self.assertTrue(torch.equal(audio["waveform"][..., round(29*32000/24):],
                                    self.wave[..., 48000:]))

    def test_scoped_lips_respect_timeline(self):
        args = self.scoped_inputs()
        for old, new in [("02.200", "02.500"), ("02.200", "02.400"),
                         ("01.500 to", "01.501 to"), ("smiles", "smiles and waits"),
                         ("smiles", "smiles at exactly one second")]:
            self.keep(**dict(args, script=args["script"].replace(old, new)))
        for spans in ("0.02-1,1.49-1.9", "0.02-1,1.6-2.7", "0.02-1.6", "0.02-1,1.9-1.5"):
            self.keep(**dict(args, speech_ranges=spans))
        self.images[55:] = 0
        self.keep(**args)

    def test_scoped_lips_no_late_recut(self):
        args = self.scoped_inputs()
        for i in range(25, 29):
            wave = self.wave.clone()
            wave[..., round(i*32000/24):round((i+1)*32000/24)] = .08
            self.keep(**dict(args, audio=dict(waveform=wave, sample_rate=32000)))
            self.faces[i][0]["landmarks_xy"][14, 1] = 38
            self.keep(**args)
            self.faces[i][0]["landmarks_xy"][14, 1] = 30
