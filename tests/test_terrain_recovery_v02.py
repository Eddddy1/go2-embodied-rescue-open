# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_recovery_v02 import RecoveryRayEnv,actor_from_params,load_actor

class RecoveryV02Tests(unittest.TestCase):
    def test_pause_restart_and_fallback(self):
        p=np.array([25,12,25,1,0,0],np.float32)
        o=np.zeros(57,np.float32);o[5]=-1.;o[45:51]=.5;o[55]=1.
        a=actor_from_params(p)
        o[56]=30./200.;self.assertEqual(a(o)[12],-1.)
        o[56]=45./200.;self.assertEqual(a(o)[12],1.)
        o[56]=10./200.;self.assertEqual(a(o)[12],0.)
        o[56]=30./200.;o[45]=-1.;self.assertTrue(np.all(a(o)==0.))
        o[45]=.5;o[5]=-.65;self.assertTrue(np.all(a(o)==0.))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"params.npz";np.savez_compressed(path,params=p)
            np.testing.assert_array_equal(load_actor(path)(o),a(o))
        with self.assertRaises(ValueError):actor_from_params(np.full(6,np.nan))

    def test_native_speed_restoration(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("Run benchmark.fetch_assets first")
        env=RecoveryRayEnv(cache,False)
        env.reset(seed=24)
        a=np.zeros(15,np.float32)
        for _ in range(30):env.step(a)
        a[12]=-1.;o,*_=env.step(a)
        self.assertAlmostEqual(o[6],0.)
        self.assertAlmostEqual(env.speed,.7)
        a[12]=1.;o,*_=env.step(a)
        self.assertAlmostEqual(o[6],.95,places=6)
        self.assertAlmostEqual(env.speed,.7)
if __name__=="__main__":unittest.main()
