import unittest
from yunlu_nodes.oral_lip_batch import targets,process_batches,PPCOralLipBatch

class LipTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np
        q=np.zeros((203,2),dtype=np.float32)
        q[[48,66,90,102]]=[[190,280],[310,280],[250,270],[250,290]]
        self.crop=dict(lmk_crop=q,M_o2c=np.eye(3))

    def test_landmarks(self):
        src=self.crop['lmk_crop']
        before=src.copy()
        x,m=targets(dict(crop_info_list=[None,self.crop]),.22)
        self.np.testing.assert_equal(src,before)
        self.assertFalse(m[0].any())
        self.assertFalse(m[1,:180].any())
        a=x['driving_landmarks'][1]
        self.assertAlmostEqual(float(a[102,1]-a[90,1]),15.6,places=4)
        self.np.testing.assert_array_equal(a[90]+a[102],src[90]+src[102])

    def test_closures(self):
        self.crop['lmk_crop'][90]=self.crop['lmk_crop'][102]
        self.assertFalse(targets(dict(crop_info_list=[self.crop]))[1].any())

    def test_limits(self):
        with self.assertRaises(ValueError):
            targets(dict(crop_info_list=[self.crop]),1)
        with self.assertRaises(ValueError):
            targets(dict(crop_info_list=[]))

    def test_mask_and_order(self):
        import torch
        fixture=self.crop
        class Crop:
            def process(self,source_image,**kw):
                return source_image,dict(crop_info_list=[fixture if float(x[0,0,0])>0 else None for x in source_image])
        class Process:
            def process(self,source_image,crop_info,**kw):
                assert len(source_image)>=2 and all(crop_info['crop_info_list'])
                return source_image,dict(out_list=[{} for _ in source_image])
        class Composite:
            def process(self,source_image,mask,**kw):
                region=torch.zeros_like(source_image[...,0])
                region[:,4:6,5:7]=1
                return source_image+.01,region
        nodes=dict(LivePortraitCropper=Crop,LivePortraitProcess=Process,LivePortraitComposite=Composite)
        for count in (1,2,7,8,9,17,247,258,720,960):
            x=torch.arange(count,dtype=torch.float32)[:,None,None,None].expand(count,16,16,3).clone()/1000.
            x[::7]=0
            expected=x.clone()
            expected[x[:,0,0,0]>0,4:6,5:7]+=.01
            result,changed=process_batches(x,None,None,nodes)
            self.assertTrue(torch.equal(result,expected))
            self.assertEqual(changed,count-len(x[::7]))
            self.assertIs(process_batches(x,None,None,nodes,0)[0],x)
