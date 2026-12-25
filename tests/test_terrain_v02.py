# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT
from training_public.terrain_v02 import RayTerrainEnv,actor_from_params,load_actor

class TerrainV02Tests(unittest.TestCase):
    def test_zero_and_fallback(self):
        o=np.zeros(56,np.float32);o[5]=-1.;o[45:51]=.5;o[54:56]=1.
        self.assertTrue(np.all(actor_from_params(np.zeros(10))(o)==0))
        a=actor_from_params(np.ones(10))
        self.assertGreater(np.max(np.abs(a(o))),0.)
        bad=o.copy();bad[45]=-1.
        self.assertTrue(np.all(a(bad)==0))
        bad=o.copy();bad[5]=-.65
        self.assertTrue(np.all(a(bad)==0))
        bad=o.copy();bad[51]=np.nan
        self.assertTrue(np.all(a(bad)==0))
        self.assertLessEqual(np.max(np.abs(a(o))),1.)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"actor.npz"
            np.savez_compressed(p,params=np.ones(10,dtype=np.float32))
            np.testing.assert_array_equal(load_actor(p)(o),a(o))
            with self.assertRaises(ValueError):actor_from_params(np.ones(11))

    def test_actual_range_and_determinism(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("Run benchmark.fetch_assets first")
        env=RayTerrainEnv(cache,False)
        env.reset(seed=3)
        env.data.qpos[0]=1.;env.data.qpos[1]=0.;env.data.qpos[3:7]=[1,0,0,0]
        mujoco.mj_forward(env.model,env.data)
        # Floor, 5 cm strip, then 9 cm strip are found by ray intersection.
        expected=np.array([0.,.05,.05,.09,.09,.09])/.13
        np.testing.assert_allclose(env.heights(),expected,rtol=0,atol=1e-8)
        # Mutation of the old oracle layout array has no effect on sensing.
        env.layout[:]=0.
        np.testing.assert_allclose(env.heights(),expected,rtol=0,atol=1e-8)
        env=RayTerrainEnv(cache,True)
        def run():
            o,_=env.reset(seed=24);states=[o]
            for _ in range(30):
                o,*_=env.step(np.zeros(15,np.float32));states.append(o)
            return np.array(states),env.friction
        a,f=run();b,g=run()
        np.testing.assert_array_equal(a,b);self.assertEqual(f,g)
        self.assertTrue(.75<=f<=1.15)
if __name__=="__main__":unittest.main()
