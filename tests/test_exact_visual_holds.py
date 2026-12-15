import json
import unittest
from ppc_workflow_nodes.measured_clock import PPCDurationPlan

class ExactVisualHolds(unittest.TestCase):
    def sample(self, spoken=2.1, rests=(3,2), tail=''):
        shots=[dict(body='A plain wall.',visual_only=False)]
        windows=[dict(shot=0,source_blocks=[0],seconds=spoken)]
        for i,t in enumerate(rests,1):
            shots.append(dict(visual_only=True,body=f'[Shot {i+1}]\nHold for {t} seconds. No dialogue.',hold_seconds=t))
            windows.append(dict(shot=i,source_blocks=[],seconds=t))
        return dict(schema='rh-native-source-v1',mode='with_voice',tail=tail,rows=[dict(text='今天晴。',shot=0)],shots=shots),dict(measured_windows=windows)

    def compile(self,pair,**opt):
        a,b=pair
        data=PPCDurationPlan().run(json.dumps(a),json.dumps(b),**opt)
        self.assertFalse(data[2],data[0][:120])
        return json.loads(data[0])

    def test_explicit_activation_only(self):
        p=self.sample()
        base=self.compile(p)
        for flag in (False,None,1,'true','false'):
            self.assertEqual(base,self.compile(p,exact_visual_holds=flag))
        newer=self.compile(p,exact_visual_holds=True)
        self.assertEqual(base['segments'][0],newer['segments'][0])
        self.assertEqual([s['keep_count'] for s in base['segments']],[56,73,56])
        self.assertEqual([s['keep_count'] for s in newer['segments']],[56,72,48])
        self.assertEqual([s['model_frames'] for s in newer['segments']],[56,73,56])
        self.assertEqual([s['output_start'] for s in newer['segments']],[0,56,128])

    def test_protected_cues_and_minimum(self):
        for text in ('Match the final frame.', 'Keep the original audio.', '证书展示。','一镜到底。'):
            p=self.sample(tail=text)
            self.assertEqual(self.compile(p),self.compile(p,exact_visual_holds=True))
        p=self.sample(spoken=1.5,rests=(2.34,))
        self.assertGreaterEqual(self.compile(p)['output_frames'],96)
        self.assertEqual(self.compile(p),self.compile(p,exact_visual_holds=True))

    def test_fractional_holds_never_shortened(self):
        import math
        for units in range(25, 2996):
            seconds = units / 100
            pair = self.sample(rests=(seconds, 3))
            original = self.compile(pair)
            result = self.compile(pair, exact_visual_holds=True)
            clip = result["segments"][1]
            self.assertEqual(clip["model_frames"], original["segments"][1]["model_frames"])
            self.assertGreaterEqual(clip["keep_count"], math.ceil(seconds * 24))
            self.assertLessEqual(clip["keep_count"], clip["model_frames"])
            self.assertEqual(sum(x["keep_count"] for x in result["segments"]), result["output_frames"])
            self.assertEqual(result["segments"][2]["output_start"], result["segments"][0]["keep_count"] + clip["keep_count"])

    def test_implicit_and_authored_holds_are_independent(self):
        p = self.sample()
        p[0]["shots"][1]["body"] = "Static landscape."
        r = self.compile(p, exact_visual_holds=True)
        self.assertEqual([x["keep_count"] for x in r["segments"]], [56,73,48])

    def test_active_shots_keep_generation_margin(self):
        for action in ("Moving the cup.", "Closing the jar.", "Panning left.",
                       "Placing the lid.", "Releasing the handle.", "换手后落盘。"):
            p = self.sample(rests=(2,))
            p[0]["shots"][1]["body"] += action
            self.assertEqual(self.compile(p), self.compile(p, exact_visual_holds=True))

    def test_aspect_ratio_is_not_an_authored_timestamp(self):
        for phrase in ("9:16 vertical video", "16:9 landscape", "画幅比例：3：4", "竖屏9:16", "aspect ratio 1:1", "Aspect ratio 9:16."):
            with self.subTest(phrase=phrase):
                sample = self.sample()
                sample[0]["shots"][1]["body"] += " " + phrase
                old = self.compile(sample)
                new = self.compile(sample, exact_visual_holds=True)
                self.assertEqual([q["keep_count"] for q in old["segments"]], [56, 73, 56])
                self.assertEqual([q["keep_count"] for q in new["segments"]], [56, 72, 48])
                self.assertEqual([q["model_frames"] for q in new["segments"]], [56, 73, 56])
                self.assertEqual(old["segments"][1]["prompt"], new["segments"][1]["prompt"])
                self.assertNotIn("ASPECT", json.dumps(new))

    def test_ratio_does_not_remove_other_locks(self):
        for lock in ("9:16", "at 9:16 vertical", "从9:16竖屏", "09:16 vertical", "00:09:16 vertical", "9:16:02", "9:16.5", "at 2 seconds",
                     "last frame", "证书", "mechanical click", "original audio", "fade out", "1-3"):
            with self.subTest(lock=lock):
                sample = self.sample(tail="9:16 vertical video. " + lock)
                self.assertEqual(self.compile(sample), self.compile(sample, exact_visual_holds=True))
