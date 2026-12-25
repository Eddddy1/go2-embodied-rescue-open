# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import numpy as np
from training_public.support_v02 import T,S,labels,features,make_model,sensor
from training_public.support_v02_inference import load_support,classify,EXPECTED

class SupportV02Tests(unittest.TestCase):
    def test_geometry_oracle(self):
        half=np.array([2.,2.]);hole=np.array([0.,1.,.25,.25])
        self.assertEqual(labels([0,0],0,half,hole,[])[1],1)
        self.assertEqual(labels([0,0],0,half,hole,[(.5,0,.1,.1,.12)])[1],0)
        self.assertEqual(labels([1.5,0],0,half,hole,[])[1],2)
        self.assertEqual(labels([0,0.35],np.pi/2,half,hole,[])[1],2)
    def test_measured_ray_features(self):
        half=np.array([2.,2.]);hole=np.array([0.,1.,.25,.25])
        m,d=make_model(half,hole,[(.55,0.,.12,.12,.12)])
        cfg={"range_noise_std_m":0.,"depth_dropout_probability":0.}
        depth,lidar,ref=sensor(m,d,np.zeros(2),0.,.34,np.random.default_rng(1),cfg,False)
        self.assertGreater(float(depth[1,:,:,0].max()),.07)
        empty,lid,r=sensor(m,d,np.array([-1.,-1.]),0.,.34,np.random.default_rng(1),cfg,False)
        self.assertLess(float(np.abs(empty[:,:,:,0]).max()),1e-5)
        self.assertEqual(features(depth[None],lidar[None],ref[None],"depth").shape,(1,3,EXPECTED["depth"]))
    def test_checkpoint(self):
        root=Path(__file__).resolve().parents[1]
        for method in ("lidar","depth"):
            model=load_support(root/f"models/support_v02_{method}_weights.npz",method)
            depth=np.zeros((2,3,len(T),len(S),2),np.float32)
            lidar=np.zeros((2,72,2),np.float32);ref=np.zeros((2,2),np.float32)
            pred,p=classify(model,depth,lidar,ref,1.01,method)
            self.assertEqual(tuple(p.shape),(2,3,3))
            self.assertFalse((pred==1).any())
if __name__=="__main__":unittest.main()
