import json,torch,unittest
from yunlu_nodes.reference_fragment import PPCFragmentStage,PPCFragmentCommit
class Stage(PPCFragmentStage):
    def block(self):
        return None

def replay(x,y,script,enabled=True,overrides=None,insert=False):
    state='{"records":[],"paths":[]}'
    for i,frames in enumerate((x,y)):
        row=dict(segment_index=i,shot=i,output_start=24*i,keep_count=24,visual_only=bool(i),text='' if i else 'Hello')
        if i and overrides:row.update(overrides)
        rec=dict(segment_index=i,decoded_count=24,retained_count=24,keep_count=24)
        _,_,pending,report,out=Stage().run(state,frames,json.dumps(rec),json.dumps(row),script,insert,2,middle=enabled)
        if not i:
            committed=json.dumps(dict(records=[rec],paths=['one']))
            state,=PPCFragmentCommit().run(state,pending,committed)
    return out,json.loads(report),pending
SCRIPT='No people. Off-screen narrator.\n[Shot 1]\nA display stand.\n[Shot 2]\nClose-up from the same angle.'
class StaticEcho(unittest.TestCase):
    def setUp(self):
        self.x=torch.full((24,96,64,3),.4)
        self.x[:,24:66,20:40]=.8
        self.y=torch.full_like(self.x,.4)
        self.y[16]=self.x[16]
    def test_stable(self):
        for k in range(1,4):
            t=self.y.clone()
            t[16:16+k]=self.x[16:16+k]
            out,r,p=replay(self.x,t,SCRIPT)
            self.assertTrue((out==.4).all())
            self.assertTrue((p.tail==.4).all())
            self.assertEqual(r['fixed'],[[1,16,16+k,15,'previous_exact_static']])
            self.assertEqual(t[16].max().item(),self.x[16].max().item())
    def test_locks(self):
        for extra in ('screen','picture in picture','flashback','certificate','zoom','replay','first frame','illustration','切回','手持运镜','subtitles','字幕','overlay','A woman enters','人物入镜','loop','stop-motion'):
            self.assertTrue(torch.equal(replay(self.x,self.y,SCRIPT+' '+extra)[0],self.y),extra)
        for k in ('guide_enabled','first_frame_enabled','last_frame_enabled','raw_passthrough','carry_image','authored_shot_windows'):
            self.assertTrue(torch.equal(replay(self.x,self.y,SCRIPT,overrides={k:True})[0],self.y),k)
        for args in (dict(enabled=False),dict(insert=True),dict(overrides=dict(output_start=25)),dict(overrides=dict(shot=0))):
            self.assertTrue(torch.equal(replay(self.x,self.y,SCRIPT,**args)[0],self.y))

    def test_metadata_and_locks(self):
        from yunlu_nodes.middle import eligible
        row=dict(shot=1,visual_only=True)
        self.assertFalse(eligible(row,SCRIPT))
        self.assertTrue(eligible(row,SCRIPT,exact_static=True))
        for params in (dict(visual_only=False,text='hi'),dict(shot=None),dict(authored_start=0)):
            out,report,_=replay(self.x,self.y,SCRIPT,overrides=params)
            self.assertTrue(torch.equal(self.y,out))
            self.assertFalse(report['fixed'])

    def test_no_near_match_or_motion(self):
        for i in range(4):
            t=self.y.clone()
            if i==0:t[16,24,25,0]+=.001
            if i==1:t[17,10:15,10:15]=.5
            if i==2:t[11]=t[16]
            if i==3:t[17:20]=t[16].clone()
            out,_,_=replay(self.x,t,SCRIPT)
            self.assertTrue(torch.equal(out,t))

class StaticEchoLimits(unittest.TestCase):
    def test_copy_budget(self):
        from unittest.mock import patch
        from yunlu_nodes import static_echo as echo
        mib = 1024 ** 2
        with patch.object(echo, "available_bytes", return_value=8192 * mib):
            self.assertTrue(echo.can_copy(768 * mib, "cpu"))
            self.assertFalse(echo.can_copy(1025 * mib, "cpu"))
            self.assertFalse(echo.can_copy(768 * mib, "cuda"))
        with patch.object(echo, "available_bytes", return_value=5000 * mib):
            self.assertFalse(echo.can_copy(768 * mib, "cpu"))
        with patch.object(echo, "available_bytes", side_effect=OSError):
            self.assertFalse(echo.can_copy(768 * mib, "cpu"))
            self.assertTrue(echo.can_copy(256 * mib, "cpu"))

    def test_native_stability(self):
        from yunlu_nodes.static_echo import stable_edges
        d = torch.zeros(360, 640, 3)
        d[8, 8, 0] = .055
        self.assertTrue(stable_edges(d))
        self.assertFalse(stable_edges(d[:100]))
        d[7, 9, 1] = .055
        self.assertFalse(stable_edges(d))
        d[7, 9, 1] = 0
        d[150, 80, 2] = .055
        self.assertTrue(stable_edges(d))
        d[49, 92, 2] = .055
        self.assertFalse(stable_edges(d))
        d.zero_()
        d[24, 56, 1] = .08
        self.assertFalse(stable_edges(d))
        d[24, 56, 1] = float("nan")
        self.assertFalse(stable_edges(d))
