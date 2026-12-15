import json
import unittest
from unittest.mock import patch
import torch
from yunlu_nodes import reference_fragment as rf
from yunlu_nodes.visual_opening_continuity import retain_authored_layout
from yunlu_nodes.still_guard import PPCStillBoundaryGuard
from yunlu_nodes.fragment_check import pathof, inspect

class Stage(rf.PPCFragmentStage):
    def block(self):
        return None

class ContinuityTests(unittest.TestCase):
    def test_appended_default_off(self):
        ports=Stage.INPUT_TYPES()['optional']
        self.assertEqual(list(ports),[f'ref_{i}' for i in range(1,10)]+['hand_opening','motion','middle','rebound','overlay','unattended_edge','adaptive_motion'])
        for name in list(ports)[9:]:
            self.assertEqual(ports[name],('BOOLEAN',{'default':False}))

    def test_layout(self):
        for text in ('保留证书','画中画','保留首帧','show the player interface','title card'):
            self.assertTrue(retain_authored_layout({'prompt':text}))
        self.assertFalse(retain_authored_layout({'prompt':'去掉播放器界面'}))
        self.assertTrue(retain_authored_layout({'prompt':'去掉播放器界面，保留证书'}))

    def test_seam_disabled(self):
        frames=torch.zeros(104,12,12,3)
        node=PPCStillBoundaryGuard()
        for selected,enabled,expected in ((False,True,'inactive'),(True,False,'inactive'),(True,True,'protected')):
            out,log=node.run(frames,56,48,'[Shot 1] A deliberate jump cut.',selected,enabled)
            self.assertIs(out,frames)
            self.assertEqual(json.loads(log)['status'],expected)

    def test_staged_authored(self):
        frames=torch.rand(24,64,48,3)
        row=dict(segment_index=0,keep_count=24,output_start=0,visual_only=False,shot=0,text='hello',first_frame_enabled=True)
        rec=dict(row,decoded_count=24,retained_count=24)
        result=Stage().run('{"records":[],"paths":[]}',frames,json.dumps(rec),json.dumps(row),'[Shot 1] Hold.',False,1,hand_opening=True,motion=True,middle=True,rebound=True,overlay=True)
        self.assertIs(result[-1],frames)
        self.assertFalse(json.loads(result[3])['fixed'])

    def test_segment_contract(self):
        for name in ('output/other.mp4','output/../clip.mp4','outside/selflift_auto_segment_01.mp4'):
            with self.assertRaises(ValueError):
                pathof('.',name)
        with self.assertRaises(ValueError):
            inspect(dict(paths=['x'],records=[dict(segment_index=0,output_start=4,keep_count=24)]),'.',False)
    def test_translucent_patch(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV required for pixel checks")
        from yunlu_nodes.side import restore
        from yunlu_nodes.lines566 import match_box
        generator = torch.Generator().manual_seed(248)
        ref = torch.rand((1, 192, 192, 3), generator=generator)
        frames = torch.full((12, 224, 224, 3), .35)
        box = (16, 16, 208, 208)
        frames[4:6,16:208,16:208].lerp_(ref, .44)
        proof = match_box(frames, {"ref_1":ref}, [(4,6,box)])
        self.assertEqual(proof["action"], "review")
        restored = restore(frames,ref,proof)
        self.assertIsNotNone(restored)
        self.assertLess((restored[0]-.35).abs().max().item(), .002)
        self.assertIsNone(restore(frames,ref.flip(2),proof))
        frames[4,16:208,16:208] = .35
        self.assertIsNone(restore(frames,ref,proof))


import numpy as np
from yunlu_nodes.ending import ending, speech_risk
from yunlu_nodes.fragment_check import displaced
from yunlu_nodes.repair import rgb_buffer


class TemporalGuardTests(unittest.TestCase):
    def test_reference_tail_and_authorization(self):
        ref = torch.zeros(1, 96, 96, 3)
        ref[:, :48] = 1
        frames = torch.full((24, 96, 96, 3), .25)
        frames[12:] = .75
        rows = [dict(shot=i, visual_only=False, text="line") for i in range(2)]
        text = "[Shot 1] A desk.\n[Shot 2] A table."
        for n in (2, 3, 4):
            frames[12-n:12] = ref
            self.assertEqual(ending(frames, *rows, text, {"ref_1": ref}), list(range(12-n, 12)))
            for label in (" 保留尾帧", " certificate", " show the reference", " fast push"):
                self.assertFalse(ending(frames, *rows, text+label, {"ref_1": ref}))
            self.assertFalse(ending(frames, *rows, text, {"ref_1": ref, "ref_2": ref}))

    def test_visible_speaker_or_unavailable_detector(self):
        frames = torch.zeros(24, 96, 96, 3)
        for result, expected in (([], True), ([[]]*7, False), ([[(12, 13, 40)]]*7, True)):
            with patch("yunlu_nodes.hand_opening.boxes", return_value=result):
                self.assertEqual(speech_risk(frames, 2, False), expected)

    def test_encoded_identity(self):
        pattern = np.indices((120, 80))[1].astype('f') % 2 * 12 - 6
        observed = pattern.copy()
        blank = np.zeros_like(pattern)
        self.assertTrue(displaced(blank, observed, pattern, 6))
        self.assertFalse(displaced(blank, observed, blank, 6))

    def test_reusable_buffer(self):
        a = np.arange(256, dtype='f') / 255
        buf = np.empty(a.shape, np.uint8)
        for x in (a, a[::-1], a*2-.5, np.nextafter(a, np.float32(0))):
            self.assertEqual(bytes(rgb_buffer(x, buf)), np.clip(x*255,0,255).astype('u1').tobytes())
        for val in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                rgb_buffer(np.full_like(a, val), buf)

    def test_tail_extension_veto(self):
        images = torch.zeros(18, 96, 96, 3)
        with patch("yunlu_nodes.hand_opening.boxes", return_value=[[]]*7):
            with patch("yunlu_nodes.ending.peripheral_risk", return_value=True):
                self.assertTrue(speech_risk(images, 2, False))
            with patch("yunlu_nodes.ending.peripheral_risk", side_effect=RuntimeError()):
                self.assertTrue(speech_risk(images, 2, False))

    def test_speaker_veto_first(self):
        images = torch.zeros(18, 96, 96, 3)
        with patch("yunlu_nodes.hand_opening.boxes", return_value=[[(30, 30, 25)]]*7):
            with patch("yunlu_nodes.ending.peripheral_risk") as extra:
                self.assertTrue(speech_risk(images, 2, False))
                extra.assert_not_called()


    def test_veto_visible_role(self):
        from yunlu_nodes.ending import visible_role
        for role in ("On-camera speaker", "speaks directly to the camera", "Lip-sync", "对镜口播"):
            s = "[Shot 1] "+role+"\n[Shot 2] hands only <d>"+role+"</d>"
            self.assertTrue(visible_role(s, 0))
            self.assertFalse(visible_role(s, 1))
            self.assertTrue(visible_role(s, 2))
        self.assertFalse(visible_role("[Shot 1] off-camera speaker, hands only", 0))


    def test_tail_speech_framing(self):
        from yunlu_nodes.ending import visible_role
        for role in ("From the knees up", "Half visible face", "Her lips", "Head and shoulders", "Full body shot of the man", "人物半身", "半张脸"):
            s = "[Shot 1] " + role + " speaks.\n[Shot 2] Hands only. <d>Her lips speak.</d>"
            self.assertTrue(visible_role(s, 0))
            self.assertFalse(visible_role(s, 1))

    def test_product_and_hands_are_not_mouth_cues(self):
        from yunlu_nodes.ending import visible_role
        for role in ("Close-up on the back face of the bag. She speaks.",
                     "Both hands fill the frame, her face is not in the frame. S1 speaks.",
                     "She speaks. <d>侧脸人物半身说话</d>",
                     "Close-up on the cup. Off-camera voice says hello."):
            self.assertFalse(visible_role("[Shot 1] "+role, 0))

class LocalMotionTests(unittest.TestCase):
    def test_small_occlusion(self):
        from yunlu_nodes.motion import local_error, np
        a=np.zeros((224,224,3),dtype=np.uint8)
        b=a.copy()
        b[50:60,40:50]=180
        self.assertLess(b.mean(),1)
        self.assertGreater(local_error(a,b),96)
        self.assertEqual(local_error(a,a),0)

    def test_unreliable_motion_uses_real_frame(self):
        from yunlu_nodes import motion
        v=torch.arange(24).reshape(24,1,1,1).expand(24,64,64,3).float()/32
        with patch.object(motion,'pair',return_value=lambda t: motion.np.full((64,64,3),24,dtype='uint8')), patch.object(motion,'local_error',return_value=120):
            frames,report=motion.prefix(v,2)
        self.assertIsNone(frames)
        self.assertEqual(report,dict(local_error=120))
