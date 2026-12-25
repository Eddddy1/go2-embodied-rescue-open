# SPDX-License-Identifier: Apache-2.0
import unittest
import tempfile
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_v03 import MultiTerrainEnv
from training_public.terrain_contact_v04 import ContactProbe
from training_public.terrain_joint_ppo_v04 import JointResidualEnv,OBS_DIM,ACT_DIM,load_actor,RESIDUAL_LIMITS

class V04JointTests(unittest.TestCase):
    def test_safe_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"actor.npz"
            arrays={"ray":np.array(1,dtype=np.uint8)}
            for i,(n,m) in enumerate([(OBS_DIM,64),(64,64),(64,ACT_DIM)]):
                arrays[f"w{i}"]=np.zeros((m,n),np.float32);arrays[f"b{i}"]=np.zeros(m,np.float32)
            arrays["b2"][0]=3.
            np.savez_compressed(p,**arrays)
            actor,ray=load_actor(p)
            self.assertTrue(ray);self.assertEqual(actor(np.zeros(OBS_DIM)).shape,(ACT_DIM,))
            self.assertEqual(actor(np.zeros(OBS_DIM))[0],1.)
            self.assertTrue(np.all(actor(np.full(OBS_DIM,np.nan))==0))
            arrays["w0"]=np.zeros((3,3));np.savez_compressed(p,**arrays)
            with self.assertRaises(ValueError):load_actor(p)

    def test_masked_rays_and_contact(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("fetch pinned assets")
        p=JointResidualEnv(cache,False,"fixed")
        r=JointResidualEnv(cache,True,"fixed")
        a,_=p.reset(seed=992);b,_=r.reset(seed=992)
        np.testing.assert_array_equal(a[:-6],b[:-6]);self.assertTrue(np.all(a[-6:]==0))
        for _ in range(30):
            a,*_=p.step(np.zeros(12,np.float32))
            b,*_=r.step(np.zeros(12,np.float32))
        np.testing.assert_array_equal(a[:-6],b[:-6])
        self.assertEqual(p.load.shape,(4,));self.assertTrue(np.all(p.load>=0))
        self.assertTrue(np.all(p.slip>=0));self.assertEqual(len(p.probe.foot_ids),4)

    def test_exact_frozen_control_parity(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("fetch pinned assets")
        base=MultiTerrainEnv(cache,"fixed")
        residual=JointResidualEnv(cache,False,"fixed")
        base.reset(seed=3301);residual.reset(seed=3301)
        while True:
            _,_,a,b,info=base.step(np.zeros(15,np.float32))
            _,_,c,d,info2=residual.step(np.zeros(12,np.float32))
            np.testing.assert_array_equal(base.data.qpos,residual.native.data.qpos)
            self.assertEqual((a,b),(c,d))
            if a or b:break
        self.assertEqual(info["status"],info2["status"])
        self.assertEqual(info2["mean_abs_joint_residual_rad"],0.)
        self.assertTrue(np.all(RESIDUAL_LIMITS<=.12))
if __name__=="__main__":unittest.main()
