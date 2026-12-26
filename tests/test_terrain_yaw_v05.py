# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_yaw_v05 import Env,DIM,load,gate,MODES,PRIOR
from training_public.rough_reference_guided_v04 import GuidedReference

class YawV05(unittest.TestCase):
    def test_numeric_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"a.npz";a={}
            for i,(n,m) in enumerate([(DIM,64),(64,64),(64,12)]):
                a[f"w{i}"]=np.zeros((m,n),np.float32);a[f"b{i}"]=np.zeros(m,np.float32)
            a["b2"][0]=5.;np.savez_compressed(p,**a);actor=load(p)
            self.assertEqual(actor(np.zeros(DIM))[0],1.)
            self.assertTrue(np.all(actor(np.full(DIM,np.nan))==0))
    def test_guard(self):
        b=[{"terrain":m,"status":"FALL"} for m in MODES]
        a=[{"terrain":m,"status":"SUCCESS"} for m in MODES]
        self.assertTrue(gate(a,[b,b]))
        self.assertFalse(gate(b,[b]))
    def test_reference_zero_parity(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.exists():self.skipTest("fetch public pinned reference")
        a=Env(cache,path,"fixed");b=GuidedReference(cache,"fixed",path,PRIOR["joint_order"]);b.set_gains(PRIOR["shared_guidance"])
        a.reset(seed=9991);b.reset(seed=9991)
        for _ in range(35):
            a.step(np.zeros(12,np.float32));b.step(np.zeros(15,np.float32))
            np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
if __name__=="__main__":unittest.main()
