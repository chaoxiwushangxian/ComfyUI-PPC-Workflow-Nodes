import json,unittest
from copy import deepcopy
from ppc_workflow_nodes.auto_duration_text import build_clip_timing, build_duration_projection
from test_submitted_take_plan import request
from yunlu_nodes.submitted_take_plan import PPCSubmittedTakePlan
from yunlu_nodes.submitted_cut_plan import CLOCK, natural_blocks


class CutClock(unittest.TestCase):
    def test_spoken_auto_keeps_full_native_and_fixed_uses_existing_timing(self):
        plan,env=request(4,["She lifts the cup. <Subject 1> (S1) speaks: <d>[Chinese]茶已经泡好了。</d>",
                            "She nods. <Subject 1> (S1) speaks: <d>[Chinese]请慢慢喝。</d>"],12,"Park","A film.")
        src=json.dumps(plan)
        n=PPCSubmittedTakePlan()
        packed,on=n.apply(src,json.dumps(env),True,True,"自动时长",True,True)
        self.assertTrue(on)
        group=json.loads(packed)["segments"][0]
        self.assertTrue(group["preserve_native_spoken_output"])
        self.assertEqual(group["delivered_frames"],group["model_frames"])
        self.assertGreater(group["delivered_frames"],group["keep_count"])
        default_result, active = n.apply(src, json.dumps(env), True, True, "自动时长", True)
        self.assertTrue(active)
        default_group = json.loads(default_result)["segments"][0]
        self.assertNotIn("preserve_native_spoken_output", default_group)
        self.assertEqual(default_group["delivered_frames"], default_group["keep_count"])
        self.assertEqual(n.apply(src,json.dumps(env),True,True,"自定义时长",True,True),(src,False))

    def test_group_clock_and_voice_responsibility_follow_each_source_shot(self):
        actions = ["The on-camera presenter says <d>Start now.</d>",
                   "The off-screen narrator says <d>Keep going.</d>"]
        windows = []
        shots = []
        for index, (start, end) in enumerate(((0, 96), (96, 240))):
            source_block = 10 + index
            metadata = {"shot": 3 + index, "source_blocks": [source_block],
                        "action_provenance": [{"source_block": source_block,
                                               "original_action": actions[index]}]}
            windows.append({"start": start, "end": end, "metadata": metadata})
            shots.append({"shot": metadata["shot"], "source_blocks": [source_block], "planned_seconds": 2,
                          "rows": [{"source_block": source_block, "start": 0.5,
                                    "pause_before": 0.2, "action_start": 0.25}]})
        group = {"submitted_authored_cut_group": True, "authored_shot_windows": windows,
                 "keep_count": 240, "model_frames": 243, "local_cut_frames": [0, 96],
                 "prompt": "detailed_description:\n[Shot 1] At 00:00.000, " + actions[0]
                 + "\n[Shot 2] At 00:04.000, " + actions[1] + "\noverall_soundscape:\nQuiet."}
        document = json.dumps({"mode": "without_voice", "duration_estimate": {
            "budget_sufficient": True, "shots": shots}})
        self.assertEqual(build_duration_projection(json.dumps(group), document), group)
        resolved = build_clip_timing(json.dumps(group), document)
        event, = resolved["native_voice_entry"]["events"]
        second = windows[1]
        self.assertEqual(event["source_block"], shots[1]["source_blocks"][0])
        self.assertAlmostEqual(event["onset"], (second["start"] + (second["end"] - second["start"]) / 4) / 24)
        self.assertAlmostEqual(event["deadline"], second["end"] / 24)
        self.assertIn("<d>Start now.</d>", resolved["prompt"])
        self.assertIn("<d>Keep going.</d>", resolved["prompt"])
        self.assertEqual(resolved["model_frames"], group["model_frames"])
        unresolved = deepcopy(group)
        unresolved["authored_shot_windows"][1]["end"] -= 1
        self.assertEqual(build_clip_timing(json.dumps(unresolved), document), unresolved)

    def test_ratio_and_clock(self):
        self.assertEqual([m[0] for m in CLOCK.finditer("vertical 9:16; at 09:16–09:20; at 0:03.5")],
                         ["09:16","09:20","0:03.5"])
        self.assertEqual(CLOCK.findall("Render at 9:16. Also support 16:10. Fade by 0:03."),[("0","03")])

    def test_continuous_take_preserves_framing_and_rebases_action(self):
        p,e=request(4,["Keep vertical 9:16 framing. By 0:03 the kite rises.",
                       "Hold the kite in view."],10,"Park")
        result,active=PPCSubmittedTakePlan().apply(json.dumps(p),json.dumps(e),True)
        self.assertTrue(active)
        prompt=json.loads(result)["segments"][0]["prompt"]
        self.assertIn("vertical 9:16 framing",prompt)
        self.assertIn("By 00:03.000 the kite rises",prompt)

    def test_unmarked_cut_times_take_current_native_clock(self):
        p,e=request(4,["A kite lifts.","It passes the tree."],10,"Park","A film.")
        raw=json.dumps(p)
        node=PPCSubmittedTakePlan()
        out,active=node.apply(raw,json.dumps(e),True,True,"自定义时长")
        self.assertTrue(active)
        group=json.loads(out)["segments"][0]
        self.assertEqual(group["keep_count"],240)
        self.assertEqual(group["local_cut_frames"][1],round(240*p["segments"][0]["keep_count"]/p["output_frames"]))
        self.assertEqual(node.apply(raw,json.dumps(e),True),(raw,False))
        missing=dict(e,inventory=dict(e["inventory"],audios=[2]))
        self.assertEqual(node.apply(raw,json.dumps(missing),True,True,"自定义时长"),(raw,False))

    def test_delivery_windows_are_opt_in_and_preserve_native_metadata(self):
        plan, envelope = request(4, ["A kite lifts.", "It passes the tree."], 10, "Park", "A film.")
        args = json.dumps(plan), json.dumps(envelope), True, True, "自定义时长"
        node = PPCSubmittedTakePlan()
        legacy, active = node.apply(*args)
        self.assertTrue(active)
        self.assertNotIn("authored_shot_windows", json.loads(legacy)["segments"][0])
        extended, active = node.apply(*args, emit_authored_windows=True)
        self.assertTrue(active)
        group = json.loads(extended)["segments"][0]
        windows = group.pop("authored_shot_windows")
        self.assertEqual(group, json.loads(legacy)["segments"][0])
        self.assertEqual([window["metadata"] for window in windows], plan["segments"])
        edges = group["local_cut_frames"] + [group["keep_count"]]
        self.assertEqual([(w["start"], w["end"]) for w in windows], list(zip(edges, edges[1:])))

    def test_changed_compiled_body_cannot_match_current_submission(self):
        plan,env=request(4,["A kite lifts.","It passes the tree."],10,"Park","A film.")
        plan["segments"][1]["prompt"]=plan["segments"][1]["prompt"].replace("the tree","an unrelated gate")
        raw=json.dumps(plan)
        self.assertEqual(PPCSubmittedTakePlan().apply(raw,json.dumps(env),True,True,"自定义时长"),(raw,False))

    def test_explicit_one_take_unchanged(self):
        p,e=request(4,["A kite lifts.","It passes the tree."],10,"Park")
        args=json.dumps(p),json.dumps(e); node=PPCSubmittedTakePlan()
        self.assertEqual(node.apply(*args,True),node.apply(*args,True,True,"自定义时长"))

    def test_late_infeasible_cut_and_twenty_second_boundary(self):
        self.assertEqual(natural_blocks([0,100,480]),(2,))
        self.assertFalse(natural_blocks([0,45,481]))
        self.assertEqual(natural_blocks([0,240,481]),(1,2))
