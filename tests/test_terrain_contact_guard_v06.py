# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_contact_guard_v06 import Guard,NO_GUARD,C,MODES
from training_public.terrain_guidance_v05 import Decoupled

class ContactGuardTests(unittest.TestCase):
    def test_disjoint_splits(self):
        sets=[set(s for m in MODES for s in C[k][m]) for k in ("train","validation","test")]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
    def test_zero_residual_and_no_guard_parity(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.exists():self.skipTest("fetch public pinned reference")
        with np.load(ROOT/"models/terrain_guidance_v05.npz",allow_pickle=False) as z:p=z["params"]
        a=Guard(cache,path,"fixed",p,NO_GUARD);b=Decoupled(cache,"fixed",path,p)
        a.reset(seed=6401);b.reset(seed=6401)
        for _ in range(35):
            self.assertEqual(a.update_guard(),1.)
            self.assertEqual(a.speed_factor,1.)
            a.step(np.zeros(12,np.float32));b.step(np.zeros(15,np.float32))
            np.testing.assert_allclose(a.data.qpos,b.data.qpos,rtol=0,atol=1e-9)
    def test_attention_scales_bounded(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.exists():self.skipTest("fetch public pinned reference")
        with np.load(ROOT/"models/terrain_guidance_v05.npz",allow_pickle=False) as z:p=z["params"]
        e=Guard(cache,path,"fixed",p,C["candidates"][0]);e.reset(seed=6401)
        e.data.qpos[1]=.8
        amp=e.update_guard()
        self.assertLess(amp,1.)
        self.assertGreaterEqual(amp,.34999)
        self.assertEqual(e.speed_factor,1.)
