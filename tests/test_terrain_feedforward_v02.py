# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_feedforward_v02 import FeedforwardRayEnv,actor_from_params,load_actor

class FeedforwardV02Tests(unittest.TestCase):
    def test_anticipation_and_bounds(self):
        p=np.array([.3,.2,-.3,.1,-.2,.1],np.float32)
        o=np.zeros(56,np.float32);o[5]=-1.;o[48]=1.;o[55]=1.
        actor=actor_from_params(p);a=actor(o)
        self.assertLess(a[12],0.);self.assertGreater(a[1],0.);self.assertLess(a[2],0.)
        q=o.copy();q[54]=1.
        np.testing.assert_array_equal(actor(q),a)
        self.assertLessEqual(np.max(np.abs(a[:12])),.4)
        q[45]=-1.;self.assertTrue(np.all(actor(q)==0.))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"params.npz";np.savez_compressed(path,params=p)
            np.testing.assert_array_equal(load_actor(path)(o),a)
            with self.assertRaises(ValueError):actor_from_params(np.full(6,np.nan))
    def test_smoothing_and_exact_fallback(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("Run benchmark.fetch_assets first")
        env=FeedforwardRayEnv(cache,False);env.reset(seed=24)
        a=np.zeros(15,np.float32)
        for _ in range(30):env.step(a)
        a[12]=-.3;env.step(a)
        self.assertAlmostEqual(env.filtered_action[12],-.06,places=6)
        env.step(a);self.assertAlmostEqual(env.filtered_action[12],-.108,places=6)
        a[12]=0;env.step(a);self.assertTrue(np.all(env.filtered_action==0.))
if __name__=="__main__":unittest.main()
