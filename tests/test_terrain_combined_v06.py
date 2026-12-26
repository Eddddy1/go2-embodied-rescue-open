# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_combined_v06 import Combined,ContactRisk,NEW_DIM,load_new
from training_public.terrain_guidance_v05 import Decoupled
from training_public.terrain_yaw_v05 import load,MODES,gate

class CombinedTests(unittest.TestCase):
    def test_numeric_actor(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"a.npz";a={}
            for i,(n,m) in enumerate([(NEW_DIM,64),(64,64),(64,12)]):
                a[f"w{i}"]=np.zeros((m,n),np.float32);a[f"b{i}"]=np.zeros(m,np.float32)
            a["b2"][0]=5.;np.savez_compressed(p,**a)
            f=load_new(p);self.assertEqual(f(np.zeros(NEW_DIM))[0],1.)
            self.assertTrue(np.all(f(np.full(NEW_DIM,np.nan))==0))
    def test_strict_gate(self):
        b=[{"terrain":m,"status":"FALL"} for m in MODES]
        a=[{"terrain":m,"status":"SUCCESS"} for m in MODES]
        self.assertTrue(gate(a,[b,b]));self.assertFalse(gate(b,[b]))
    def test_native_combination(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.exists():self.skipTest("fetch assets")
        a=Combined(cache,path,"fixed",True);b=Decoupled(cache,"fixed",path,a.params)
        a.reset(seed=69991);b.reset(seed=69991)
        for _ in range(35):
            a.step(np.zeros(12,np.float32));b.step(np.zeros(15,np.float32));np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
        c=ContactRisk(cache,path,"fixed");o,_=c.reset(seed=69991)
        self.assertEqual(o.shape,(NEW_DIM,));self.assertTrue(np.isfinite(o).all())
        f=load(ROOT/"models/terrain_yaw_v05.npz")
        for _ in range(35):
            o,*_=c.step(f(o[:240]))
        self.assertTrue(np.isfinite(o).all())
if __name__=="__main__":unittest.main()
