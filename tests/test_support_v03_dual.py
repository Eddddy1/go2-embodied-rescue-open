# SPDX-License-Identifier: Apache-2.0
import unittest,json
from pathlib import Path
import numpy as np
from training_public import support_v03 as v3
from training_public.support_v03_dual import fuse,sensor_dual,CONFIG
from training_public.support_v03_dual_inference import load_weights,classify_dual
from training_public.support_v02 import T,S
class DualTests(unittest.TestCase):
    def test_disjoint(self):
        a=sum(v3.cfg()["groups"].values(),[]);b=sum(json.loads(CONFIG.read_text())["groups"].values(),[])
        self.assertEqual(len(b),len(set(b)));self.assertTrue(set(a).isdisjoint(b))
    def test_fusion(self):
        views=np.zeros((2,1,3,len(T),len(S),2),np.float32)
        views[0,...,1]=1.
        views[1,:,1,...,1]=1.;views[1,:,1,...,0]=.12
        z=fuse(views);self.assertTrue((z[...,1]==1).all());self.assertTrue((z[:,1,...,0]>.10).all())
    def test_actual_ray_occlusion(self):
        half=np.array([2.,2.]);hole=np.array([0.,1.,.25,.25])
        m,d,i=v3.make_model(half,hole,[],True,[.28,.065])
        sc={"range_noise_std_m":0.,"depth_dropout_probability":0.}
        dep,l,ref,single,oldref,sh0,n0,sh,n=sensor_dual(m,d,i,np.array([-1.,-1.]),0.,.34,.08,-.08,np.random.default_rng(20),sc)
        self.assertEqual(n0,559);self.assertEqual(n,975);self.assertGreater(sh0+sh,0)
        self.assertGreaterEqual(dep[...,1].mean(),single[...,1].mean())
    def test_model(self):
        root=Path(__file__).resolve().parents[1];loaded=load_weights(root/"models/support_v03_dual_weights.npz")
        views=np.zeros((2,2,3,len(T),len(S),2),np.float32);l=np.zeros((2,72,2),np.float32);ref=np.zeros((2,2),np.float32)
        pred,p,mask=classify_dual(loaded,views,l,ref,v3.GATES[0],1.01)
        self.assertEqual(p.shape,(2,3,3));self.assertFalse((pred==1).any())
if __name__=="__main__":unittest.main()
