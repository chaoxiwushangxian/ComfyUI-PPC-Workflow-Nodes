import json,unittest
from test_submitted_take_plan import request
from yunlu_nodes.submitted_take_plan import PPCSubmittedTakePlan
from yunlu_nodes.submitted_cut_plan import CLOCK, natural_blocks


class CutClock(unittest.TestCase):
    def test_ratio_and_clock(self):
        self.assertEqual([m[0] for m in CLOCK.finditer("vertical 9:16; at 09:16–09:20; at 0:03.5")],
                         ["09:16","09:20","0:03.5"])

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
