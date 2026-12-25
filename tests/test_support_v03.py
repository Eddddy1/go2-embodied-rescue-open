# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import numpy as np
from training_public.support_v03 import cfg,T,S,make_model,sensor,gate_stats,gate_mask,gated_probs,wilson,GATES
from training_public.support_v03_inference import load_weights,classify

class SupportV03Tests(unittest.TestCase):
    def test_split(self):
        groups=cfg()["groups"];allseeds=sum(groups.values(),[])
        self.assertEqual(len(allseeds),len(set(allseeds)))
        self.assertTrue(set(allseeds).isdisjoint(set(range(110,120))|set(range(510,522))|set(range(610,614))|set(range(710,716))|set(range(810,816))|set(range(910,916))|set(range(1010,1016))|set(range(1110,1118))|set(range(1210,1214))))
    def test_native_occlusion_and_attitude(self):
        half=np.array([2.,2.]);hole=np.array([0.,1.,.25,.25]);rng=np.random.default_rng(20);sc=cfg()["nominal"]
        m,d,i=make_model(half,hole,[],False,[.28,.065]);dep,l,ref,n,total=sensor(m,d,i,np.array([-1.,-1.]),0,.34,.08,-.08,rng,sc,False)
        self.assertEqual(n,0);self.assertEqual(total,559)
        m,d,i=make_model(half,hole,[],True,[.28,.065]);dep,l,ref,n,total=sensor(m,d,i,np.array([-1.,-1.]),0,.34,.08,-.08,rng,sc,False)
        self.assertGreater(n,0);self.assertLess(dep[...,1].mean(),1.)
    def test_gate_geometry_and_ci(self):
        depth=np.zeros((1,3,len(T),len(S),2),np.float32);depth[...,1]=1.
        depth[:,1,:,:4,0]=.1
        z={"depth":depth,"reference":np.array([[.34,1]],np.float32)}
        stats=gate_stats(z);gate=next(g for g in GATES if g["reference"] and g["positive"]==2 and g["negative"]==4)
        mask=gate_mask(stats,gate);self.assertTrue(mask[0,0]);self.assertFalse(mask[0,1])
        p=np.array([[[.01,.98,.01]]*3])
        self.assertEqual(gated_probs(p,stats,gate)[0,1,1],0)
        self.assertLess(wilson(0,1000)[1],.01)
    def test_checkpoint(self):
        root=Path(__file__).resolve().parents[1];net=load_weights(root/"models/support_v03_weights.npz")
        depth=np.zeros((2,3,len(T),len(S),2),np.float32)
        lidar=np.zeros((2,72,2),np.float32);ref=np.zeros((2,2),np.float32)
        pred,p,mask=classify(net,depth,lidar,ref,GATES[0],1.01)
        self.assertEqual(p.shape,(2,3,3));self.assertFalse((pred==1).any())
if __name__=="__main__":unittest.main()
