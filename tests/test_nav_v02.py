# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from training_public.nav_v02 import DirectGRU, inputs, save, load, SCALE, windows

class DirectNavTest(unittest.TestCase):
    def test_goal_scan_rotation(self):
        f=np.r_[np.arange(72)/72.,0.,1.,.2].astype(np.float32)
        x=inputs(f,np.zeros(3))
        self.assertEqual(x.shape,(150,))
        self.assertAlmostEqual(float(x[72]),18/72,places=6)
        self.assertAlmostEqual(float(x[144]),0.,places=6)
        self.assertAlmostEqual(float(x[145]),1.,places=6)
    def test_bounded_output_and_checkpoint(self):
        torch.manual_seed(10);m=DirectGRU().eval()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"m.npz";save(m,p);n=load(p)
            f=np.r_[np.ones(72),.6,0.,.6].astype(np.float32)
            with torch.no_grad():
                a,h=m.infer(f,np.zeros(3),None);b,_=n.infer(f,np.zeros(3),None)
            np.testing.assert_allclose(a,b)
            self.assertTrue(np.all(np.abs(a)<=SCALE))
            self.assertEqual(tuple(h.shape),(1,1,64))
            arrays={k:v.detach().numpy().copy() for k,v in m.state_dict().items()}
            next(iter(arrays.values())).flat[0]=np.inf;np.savez(p,**arrays)
            with self.assertRaises(ValueError):load(p)
    def test_episode_windows_do_not_cross(self):
        e1=(np.ones((32,150),np.float32),np.ones((32,3),np.float32),np.ones(32,np.int64))
        e2=(np.full((32,150),2.,np.float32),np.full((32,3),2.,np.float32),np.full(32,2,np.int64))
        x,y,s,m=windows([e1,e2],24,8)
        for i in range(len(x)):
            observed=x[i,m[i]>0,0]
            self.assertTrue(torch.all(observed==observed[0]))
            self.assertTrue(torch.all(y[i,m[i]>0,0]==observed[0]))

    def test_native_raw_does_not_call_teacher(self):
        from training_public.nav_v01 import ROOT,model_for,rollout,layout,ReactiveGuidance
        from benchmark.fetch_assets import ensure_assets
        from benchmark.physics_benchmark import policy_session
        cache=ensure_assets(ROOT/".asset_cache")
        model=model_for(cache,"holdout_2700",layout(2700))
        policy=load(ROOT/"models/nav_v02_bc.npz")
        torch.set_num_threads(1)
        with patch.object(ReactiveGuidance,"step",side_effect=AssertionError("teacher called during raw inference")):
            result=rollout(model,policy_session(cache),None,"holdout_2700",700,"continuous_raw",continuous_model=policy)
        self.assertTrue(result["success"])
        self.assertEqual(result["detour_side_decisions"],0)
