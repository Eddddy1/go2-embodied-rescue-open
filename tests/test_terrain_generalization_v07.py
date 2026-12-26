# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_generalization_v07 import C,FAMILIES,TransferCombined,TransferFrozen,scene_digest,gate,PRIOR

class BroadTerrainTests(unittest.TestCase):
    def test_seed_counts_and_strict_gate(self):
        seeds=[s for m in FAMILIES for s in C["families"][m]]
        self.assertEqual(len(seeds),40);self.assertEqual(len(set(seeds)),40)
        b=[{"family":m,"status":"STALL"} for m in FAMILIES]
        a=[{"family":m,"status":"SUCCESS"} for m in FAMILIES]
        self.assertTrue(gate(a,[b,b]))
        a[0]["status"]="FALL";self.assertFalse(gate(a,[b,b]))
    def test_same_geometry_in_every_arm(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.exists():self.skipTest("fetch pinned reference")
        for family in FAMILIES:
            f=TransferFrozen(cache,"irregular");f.set_gains(PRIOR["shared_guidance"]);f.set_family(family)
            r=TransferCombined(cache,path,"irregular",True);r.set_family(family)
            f.reset(seed=C["families"][family][0]);r.reset(seed=C["families"][family][0])
            self.assertEqual(scene_digest(f),scene_digest(r))
            if family=="noisy_rays":
                a=r.reference_observation();b=r.reference_observation()
                np.testing.assert_array_equal(a,b)
                self.assertEqual(a.shape,(235,));self.assertTrue(np.isfinite(a).all())
                self.assertTrue((np.abs(a[-187:])<=1.).all())
