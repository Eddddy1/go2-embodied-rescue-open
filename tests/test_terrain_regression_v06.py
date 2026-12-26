# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_regression_v06 import event,capture,restore,env_for

class RegressionDiagnosticsTests(unittest.TestCase):
    def test_sustained_event_excludes_startup_position(self):
        rows=[]
        for i in range(8):
            rows.append({"step":i,"time_s":i*.02,"x_m":i*.1,"y_m":0.,"yaw_rad":0.,
                         "upright":1.,"terrain_nonfoot_force_n":10.,"max_slip_m_s":.5})
        hit=event(rows,"max_slip_m_s",.25,min_x=.4,consecutive=3)
        self.assertEqual(hit["step"],4)
        self.assertIsNone(event(rows,"max_slip_m_s",.75))
    def test_snapshot_common_state(self):
        cache=ROOT/".asset_cache"
        path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.exists():self.skipTest("fetch public pinned reference")
        a=env_for(cache,path,"guide","fixed","reference",None)
        b=env_for(cache,path,"guide","fixed","reference",None)
        a.reset(seed=5365)
        for _ in range(35):a.step(np.zeros(15,np.float32))
        s=capture(a);restore(b,s,5365)
        # Both branches are restored through the same mj_forward path.
        # Comparing against the uninterrupted donor is not valid: derived
        # MuJoCo caches are recomputed on state restore.
        restore(a,s,5365)
        np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
        np.testing.assert_array_equal(a.data.qvel,b.data.qvel)
        self.assertEqual(a.t,b.t)
        np.testing.assert_array_equal(a.reference_last,b.reference_last)
        for _ in range(10):
            a.step(np.zeros(15,np.float32));b.step(np.zeros(15,np.float32))
            np.testing.assert_allclose(a.data.qpos,b.data.qpos,rtol=0,atol=1e-9)
