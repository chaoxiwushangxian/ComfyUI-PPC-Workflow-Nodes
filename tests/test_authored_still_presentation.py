import json
import unittest
from yunlu_nodes.authored_still_presentation import layout,needs_labels,viewport,PPCAuthoredStillPresentation


class StillPresentation(unittest.TestCase):
    def test_whole_page_push_keeps_all_pixels_inside(self):
        instruction="Show the complete original page with a very light push-in."
        rect,why=viewport(instruction,579,821)
        self.assertEqual(rect,(0,0,579,821))
        frames=list(layout(instruction,rect,672,1216,124))
        self.assertEqual(len(frames),124)
        self.assertLess(frames[0][0],frames[-1][0])
        self.assertTrue(all(x>=0 and y>=0 and x+w<=672 and y+h<=1216 for w,h,x,y in frames))
        self.assertFalse(needs_labels(instruction))

    def test_semantic_crop_requires_all_requested_fields(self):
        visual='A local enlargement of “weight” and “batch”.'
        rows={"1":{"text":"weight","bbox":[20,30,52,40]},"2":{"text":"10 g","bbox":[70,30,100,40]},
              "3":{"text":"batch","bbox":[20,80,56,90]},"4":{"text":"KB2","bbox":[80,80,110,90]}}
        rect,why=viewport(visual,200,300,json.dumps(rows))
        self.assertEqual(why,"matched fields")
        self.assertTrue(all(rect[0]<=v["bbox"][0]<v["bbox"][2]<=rect[2] and
                            rect[1]<=v["bbox"][1]<v["bbox"][3]<=rect[3] for v in rows.values()))
        self.assertNotEqual(rect,(0,0,200,300))
        del rows["3"]
        self.assertEqual(viewport(visual,200,300,json.dumps(rows))[0],(0,0,200,300))

    def test_explicit_bounds_and_no_zoom(self):
        visual="Local enlargement. ROI: 10%, 20%, 80%, 70%. Do not push in."
        rect,why=viewport(visual,200,100)
        self.assertEqual(rect,(20,20,160,70))
        self.assertEqual(len(set(layout(visual,rect,320,512,9))),1)
        self.assertFalse(needs_labels(visual))
        self.assertEqual(viewport("Do not crop. ROI: 10%, 20%, 80%, 70%.",200,100)[0],(0,0,200,100))

    def test_chinese_named_region_and_negated_show_full(self):
        self.assertEqual(viewport("不要展示整页，原图右下角局部放大。",200,100),((100,50,200,100),"named region"))
        self.assertEqual(viewport("Display the entire page. The top-left has a close-up photo.",200,100)[0],(0,0,200,100))

    def test_actual_tensor_renderer_and_keyframe_gate(self):
        try:
            import torch
            import numpy
            import PIL
        except ImportError:
            self.skipTest("ComfyUI image runtime unavailable")
        src=torch.zeros((1,40,60,3))
        template=torch.ones((9,64,64,3))
        op=PPCAuthoredStillPresentation()
        text="[Shot 1]\n<Picture 1> is the sole image source. Display the original image with a light push-in."
        args=(src,template,text)
        plan=json.dumps(dict(authored_insert_enabled=True,authored_insert_slot=1))
        for field in ["first_frame_enabled","last_frame_enabled","continuation","guide_enabled"]:
            out=op.render(*args,json.dumps({"shot":0,field:True}),plan,"")[0]
            self.assertIs(out,template)
        out=op.render(*args,'{"shot":0}',plan,"")[0]
        self.assertEqual(out.shape,template.shape);self.assertLess(out[-1].mean(),out[0].mean())
        self.assertIs(op.render(*args,'{"shot":0}','{"authored_insert_enabled":false}',"")[0],template)
