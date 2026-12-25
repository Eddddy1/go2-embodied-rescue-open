# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import numpy as np
from training_public.rough_reference_v04 import permutation,scan_offsets,C,height_scan
from training_public.rough_reference_guided_v04 import GuidedBaseline
from training_public.terrain_distill_v04 import Student,save,load
from benchmark.fetch_assets import ROOT,ensure_assets
import tempfile,torch

class RoughV04Tests(unittest.TestCase):
    def test_permutations(self):
        for k in C["calibration_orders"]:self.assertEqual(sorted(permutation(k)),list(range(12)))
        np.testing.assert_array_equal(permutation("type_FLFRRLRR"),[0,3,6,9,1,4,7,10,2,5,8,11])
    def test_scan_order(self):
        w=scan_offsets();self.assertEqual(w.shape,(187,2))
        np.testing.assert_allclose(w[0],[-.8,-.5]);np.testing.assert_allclose(w[16],[.8,-.5]);np.testing.assert_allclose(w[17],[-.8,-.4])
    def test_native_ground_scan_excludes_robot(self):
        cache=ensure_assets(ROOT/".asset_cache")
        e=GuidedBaseline(cache,"fixed");e.set_gains({"cross_gain":1.2,"yaw_gain":1.8,"cross_limit":.4,"integral_gain":.45})
        e.reset(seed=4400)
        h=height_scan(e);self.assertEqual(h.shape,(187,));self.assertTrue(np.isfinite(h).all())
        # With the robot before the first strip, back portion is ordinary ground.
        self.assertAlmostEqual(float(h[0]),float(e.data.qpos[2]-.5),places=5)
    def test_student_npz_roundtrip(self):
        net=Student().eval();x=torch.zeros(1,235)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.npz";save(net,p);other=load(p)
            with torch.no_grad():torch.testing.assert_close(net(x),other(x))
    def test_transfer_weight_numeric_load(self):
        from training_public.terrain_transfer_ppo_v04 import load as load_transfer
        m=load_transfer(ROOT/"models/terrain_transfer_ppo_v04.npz")
        with torch.no_grad():self.assertEqual(tuple(m(torch.zeros(1,235)).shape),(1,12))
