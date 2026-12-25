# SPDX-License-Identifier: Apache-2.0
import unittest
import tempfile
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_v03 import MultiTerrainEnv
from training_public.terrain_footspace_v04 import FootspaceEnv,damped_map,JOINT_LIMITS,OBS_DIM,load_actor

class FootspaceV04Tests(unittest.TestCase):
    def test_damped_map(self):
        J=np.diag([.3,.2,.1])
        delta=np.array([.03,.01,.01])
        q=damped_map(J,delta)
        self.assertTrue(np.all(np.abs(q)<=JOINT_LIMITS))
        self.assertLess(np.linalg.norm(J@q-delta),np.linalg.norm(delta))
        np.testing.assert_array_equal(damped_map(np.zeros((3,3)),delta),np.zeros(3))
        with self.assertRaises(ValueError):damped_map(np.zeros((2,2)),delta)
    def test_safe_actor(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"actor.npz";arrays={}
            for i,(n,m) in enumerate([(OBS_DIM,64),(64,64),(64,12)]):
                arrays[f"w{i}"]=np.zeros((m,n),np.float32);arrays[f"b{i}"]=np.zeros(m,np.float32)
            arrays["b2"][0]=4.
            np.savez_compressed(p,**arrays);actor=load_actor(p)
            self.assertEqual(actor(np.zeros(OBS_DIM))[0],1.)
            self.assertTrue(np.all(actor(np.full(OBS_DIM,np.nan))==0.))
            arrays["b0"]=np.zeros(1);np.savez_compressed(p,**arrays)
            with self.assertRaises(ValueError):load_actor(p)
    def test_native_mapping_clearance_and_zero_parity(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("fetch assets first")
        env=FootspaceEnv(cache,"fixed");base=MultiTerrainEnv(cache,"fixed")
        o,_=env.reset(seed=3301);base.reset(seed=3301)
        self.assertEqual(o.shape,(OBS_DIM,));self.assertEqual(env.foot_clearance().shape,(4,))
        self.assertTrue(np.isfinite(env.foot_clearance()).all())
        self.assertTrue(np.all(np.abs(env.joint_delta(np.ones(12)))<=np.tile(JOINT_LIMITS,4)))
        for _ in range(60):
            env.step(np.zeros(12,np.float32));base.step(np.zeros(15,np.float32))
            np.testing.assert_array_equal(env.native.data.qpos,base.data.qpos)
        self.assertTrue(np.all(env.probe.leg_nonfoot>=0))
if __name__=="__main__":unittest.main()
