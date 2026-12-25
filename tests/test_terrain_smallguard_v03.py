# SPDX-License-Identifier: Apache-2.0
import unittest
import tempfile
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_smallguard_v03 import SmallGuardEnv,actor_from_params,load_actor

class SmallGuardTests(unittest.TestCase):
    def test_joint_low_speed_and_ray_gate(self):
        o=np.zeros(56,np.float32);o[5]=-1.;o[48]=1.;o[55]=1.
        p=[.05,.45,.5,.8];actor=actor_from_params(p);a=actor(o)
        self.assertGreater(a[12],0.);self.assertLessEqual(a[12],.200001)
        self.assertTrue(np.all(a[:12]==0))
        q=o.copy();q[51]=1.2;self.assertTrue(np.all(actor(q)==0))
        q=o.copy();q[45:51]=0;self.assertTrue(np.all(actor(q)==0))
        q=o.copy();q[5]=-.9;self.assertLess(actor(q)[12],a[12])
        q=o.copy();q[5]=-.75;self.assertTrue(np.all(actor(q)==0))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"params.npz";np.savez_compressed(path,params=np.array(p,np.float32))
            np.testing.assert_array_equal(a,load_actor(path)(o))
        with self.assertRaises(ValueError):actor_from_params([.1,.45,.5,.8])
    def test_native_smoothing_and_fail_closed(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("Run benchmark.fetch_assets first")
        env=SmallGuardEnv(cache,"fixed");env.reset(seed=24)
        a=np.zeros(15,np.float32);a[12]=.2
        env._latest=np.zeros(56,np.float32);env._latest[5]=-1.;env._latest[48]=1.;env._latest[55]=1.
        env.step(a);self.assertAlmostEqual(env.filtered_action[12],.02,places=6)
        env._latest[45]=-1.
        env.step(a);self.assertTrue(np.all(env.filtered_action==0))
if __name__=="__main__":unittest.main()
