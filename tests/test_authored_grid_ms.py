import json
import unittest

from ppc_workflow_nodes.auto_duration_timing import _authored_grid_seconds, build_duration_estimate


def estimate(flag=None, length=3.042, mode="自动时长", voice=False, tail=0, text="测试", minimum=0, hold=0, clock=None):
    shots = []
    hints = []
    for i, (start, end) in enumerate(((0, length), (length, length+3))):
        shots.append(dict(shot=i, authored_start=start, authored_end=end, visual_only=False,
                          parts=[dict(text=text, source_block=i)], tail=""))
        hints.append(dict(start=start, end=end, local=True, origin=0, visual_seconds=end-start,
                          tail=tail, tail_window=None, rows=[dict(pause=bool(hold), hold=hold, window=clock)]))
    opts = dict(selected_seconds=8, duration_mode=mode,
                prompt_timing_hints=dict(errors=[], parallel_minimum=minimum, shots=hints, authored_total=length+3))
    if flag is not None:
        opts["restore_grid_ms"] = flag
    plan = dict(mode="with_voice" if voice else "without_voice", shots=shots)
    return build_duration_estimate(json.dumps(plan), json.dumps(opts))


class GridMsTests(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(estimate()["estimated_frames"], [90, 73])
        r = estimate(True)
        self.assertEqual(r["estimated_frames"], [73, 73])
        a, b = r["duration_estimate"]["shots"]
        self.assertEqual(a["source_end"], 3.042)
        self.assertEqual(b["output_start"], 73)
        self.assertEqual(a["planned_seconds"], 73/24)
        self.assertGreaterEqual(a["tail_seconds"], 0)

    def test_clock_scope(self):
        self.assertEqual(estimate(True, clock=[0, 3.042])["estimated_frames"], [73, 73])
        for clock in ([0, 2.8], [.1, 3.042], [0, 3.043]):
            self.assertEqual(estimate(True, clock=clock)["estimated_frames"], [90, 73])

    def test_explicit_opt_in(self):
        for flag in (False, 0, 1, "true", "false", [], {}):
            self.assertEqual(estimate(flag)["estimated_frames"], [90, 73])

    def test_preserve_constraints(self):
        for args in [dict(mode="自定义时长"), dict(voice=True), dict(tail=.25),
                     dict(hold=.25), dict(minimum=6.042), dict(text="一二三四五六七八九十一二三四五六"),
                     dict(length=3.043), dict(length=2.5), dict(length=3.)]:
            current = estimate(True, **args)
            current.pop("restore_grid_ms")
            self.assertEqual(current, estimate(**args))

    def test_restore_boundaries(self):
        for i in range(0, 1300):
            for n in range(22, 720, 17):
                a, b = round(i/24, 3), round((i+n)/24, 3)
                d = b-a
                if d-n/24 < 1e-9:
                    continue
                self.assertEqual(_authored_grid_seconds(a,b,d,n/24), n/24)
                self.assertEqual(_authored_grid_seconds(a,b,d,n/24+1e-6), d)
                self.assertEqual(_authored_grid_seconds(a,b+.001,d+.001,0), d+.001)
