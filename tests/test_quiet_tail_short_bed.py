"""Synthetic ambience guard tests. No production assets or text."""
import json
import unittest

import numpy as np
import torch

from yunlu_nodes import quiet_tail as qt


def fixture():
    rows = [dict(segment_index=0, shot=0, text="Good day.", visual_only=False,
                 output_start=0, keep_count=72)]
    src = "detailed_description:\n[Shot 1]\n<d>Good day.</d>\n"
    tail = "Continuous room tone, no background voices.\nnon_diegetic_music: None."
    body = "No dialogue. A quiet studio <Picture 1>. No vocalization."
    for i in (1, 2):
        src += f"[Shot {i+1}]\n{body}\n"
        rows.append(dict(segment_index=i, shot=i, text="", visual_only=True,
                         output_start=i*72, keep_count=72, native_audio=True,
                         speaker_units=[], original_slots=[1], guide_enabled=False,
                         source_blocks=[], continuation=False,
                         source_metadata=dict(header="", tail=tail),
                         prompt="[Shot 1]\n"+body+"\noverall_soundscape:"+tail))
    plan = dict(schema="rh-native-plan-v1", mode="with_voice", count=3,
                output_frames=216, segments=rows)
    data = np.random.default_rng(3).normal(0, .008, (1, 2, 9*32000)).astype("float32")
    for a,b in [(3.85,6.47),(8.08,8.94)]:
        part = data[:,:,round(a*32000):round(b*32000)]
        part += .05*np.sin(np.arange(part.shape[-1])*.044)
    voice = "0.3-2.3,3.85-6.47,8.08-8.94"
    return dict(source=src+"overall_soundscape:"+tail, plan=json.dumps(plan),
                audio=dict(sample_rate=32000, waveform=torch.from_numpy(data)),
                low=voice, high=voice, enabled=True, mixed=False,
                previously_selected=False, refine_bed_edges=True)


class ShortBedTests(unittest.TestCase):
    def setUp(self):
        self.node = qt.PPCQuietTail()
        self.args = fixture()

    def unchanged(self, **changes):
        args = {**self.args, "allow_short_bed": True, **changes}
        out, changed = self.node.apply(**args)
        self.assertFalse(changed)
        self.assertIs(out, args["audio"])

    def test_only_strict_opt_in(self):
        self.assertFalse(self.node.apply(**self.args)[1])
        for flag in (0, 1, "true", False, None):
            self.unchanged(allow_short_bed=flag)
        out, edited = self.node.apply(**self.args, allow_short_bed=True)
        self.assertTrue(edited)
        original = self.args["audio"]["waveform"]
        self.assertTrue(torch.equal(original[:,:,:112000],out["waveform"][:,:,:112000]))
        self.assertEqual(out["waveform"].shape, original.shape)
        self.assertTrue(torch.isfinite(out["waveform"]).all())

    def test_detector_conflict(self):
        self.unchanged(high="0.3-2.3")
        self.unchanged(high="0.3-2.3,3.85-6.56,8.08-8.94")

    def test_score_and_route(self):
        self.unchanged(mixed=True)
        self.unchanged(previously_selected=True)
        self.unchanged(source=self.args["source"].replace("None.", "Loud music."))

    def test_periodic_bed(self):
        v = self.args["audio"]["waveform"][:,:,round(6.6*32000):round(8*32000)]
        v[:] = .04*torch.sin(torch.arange(v.shape[-1])*.08)
        self.unchanged()

    def test_impact_in_bed_or_edit(self):
        for t in (7.2, 4.6):
            self.args = fixture()
            self.args["audio"]["waveform"][:,:,round(t*32000)] = .95
            self.unchanged()

    def test_narrow_gap_bounds(self):
        for i in range(1, 79):
            end = 1.87+i/1000
            starts = list(qt._bed_edges(0.,4.,[[(0.,.29)],[(end,4.)]],compact=True))
            self.assertEqual(len(starts),1)
            self.assertGreaterEqual(starts[0], .52)
            self.assertLessEqual(starts[0]+1.35, end)
        for end in (1.84, 1.98):
            self.assertFalse(list(qt._bed_edges(0.,4.,[[(0.,.29)],[(end,4.)]],compact=True)))

    def test_one_sample_each_side(self):
        for origin in (0., 56/24, 19.375):
            for left_end in (6.411, 7.622, 4.006):
                for delta, expected in ((-1, False), (0, True), (1, True),
                                        (2559, True), (2560, False), (2561, False)):
                    start = left_end + (50560 + delta) / qt.rate
                    votes = [[(-origin, left_end-origin)], [(start-origin, 12.-origin)]]
                    found = list(qt._bed_edges(-origin, 12.-origin, votes, compact=True))
                    # A fractional start with zero slack cannot fit a complete sample window.
                    valid = expected and (delta != 0 or origin*qt.rate == round(origin*qt.rate))
                    self.assertEqual(bool(found), valid, (origin, left_end, delta))
                    if found:
                        pos = round((found[0]+origin)*qt.rate)
                        self.assertGreaterEqual(pos, round(left_end*qt.rate)+7360)
                        self.assertLessEqual(pos+35840, round(start*qt.rate)-7360)

    def test_standard_gap_is_not_compact(self):
        votes = [[(0., 6.411), (8.071, 10.)]]
        self.assertEqual(list(qt._bed_edges(0.,10.,votes,compact=True)), [])

    def test_fractional_start_standard_length(self):
        for tick in (1, 9, 222, 31999, 204801, 600000, 3456789):
            for fraction in (0, .000001, .25, .499999, .5, .500001, .95):
                start = (tick + fraction) / qt.rate
                votes = [[(-1., start)], [(start+1.66, 122.)]]
                self.assertEqual(list(qt._bed_edges(-1.,122.,votes,compact=True)), [])
                votes[1][0] = (start+1.66-1/qt.rate, 122.)
                self.assertEqual(len(list(qt._bed_edges(-1.,122.,votes,compact=True))), 1)
        self.assertEqual(list(qt._bed_edges(0, 10, [[(0,6.400046875),(8.060046875,10)]],compact=True)), [])


class ActionTailTests(unittest.TestCase):
 def test_separated_transient(self):
  for nch in [1,2]:
   y=np.zeros((32000*5,nch),dtype=np.float32)
   y[32000*2+1280]=.8
   y[32000*2+7680:32000*3]=.12
   for left in [1.65,1.8,2.1,2.2]:
    t=qt._after_impulses(y,left,3.5,2.,4.)
    self.assertAlmostEqual(t,2.14)
   for left in [1.25,2.6]:
    self.assertIsNone(qt._after_impulses(y,left,3.5,2.,4.))
   y[64000:72000]=.2
   self.assertIsNone(qt._after_impulses(y,2.,3.5,2.,4.))
 def test_only_explicit(self):
  kw=fixture()
  kw.update(allow_short_bed=True,low="0.3-2.3,3.85-6.55,7.98-8.94")
  kw['high']=kw['low']
  node=qt.PPCQuietTail()
  for flag in (False,None,1,'True',True):
   o,ok=node.apply(**kw,refine_action_tail=flag)
   self.assertEqual(ok,flag is True)
   self.assertTrue(np.array_equal(o['waveform'][:,:,:96000],kw['audio']['waveform'][:,:,:96000]))
  for x in [dict(mixed=True),dict(previously_selected=True),dict(high=''),dict(high='0-2'),dict(enabled=False),dict(allow_short_bed=False),dict(source=kw['source'].replace('None.', 'Vocal music.'))]:
   self.assertFalse(node.apply(**{**kw,**x},refine_action_tail=True)[1])
 def test_margin(self):
  for size in [29439,29440,30000,35839]:
   for start in [0.2,0.9,1.2345]:
    v=[[(0,start),(start+size/32000+.46,5)]]
    z=list(qt._bed_edges(0,5,v,compact=True,narrow=True))
    self.assertEqual(len(z),int(size>=29440))
    if z:
     self.assertGreaterEqual(z[0]+1e-8,start+.23)
     self.assertLessEqual(z[0]+.92,v[0][1][0]-.23+1e-8)
