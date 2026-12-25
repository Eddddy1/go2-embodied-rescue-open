# SPDX-License-Identifier: Apache-2.0
"""Unit and optional native-physics integration checks."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

class TerrainResidualTests(unittest.TestCase):
    def test_npz_actor(self):
        from training_public.terrain_residual import load_actor
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"actor.npz"
            arrays={}
            for i,(inp,out) in enumerate([(54,64),(64,64),(64,13)]):
                arrays[f"w{i}"]=np.zeros((out,inp),np.float32)
                arrays[f"b{i}"]=np.zeros(out,np.float32)
            arrays["b2"][0]=4.
            np.savez_compressed(path,**arrays)
            actor=load_actor(path)
            self.assertEqual(actor(np.zeros(54)).shape,(13,))
            self.assertEqual(actor(np.zeros(54))[0],1.)
            arrays["w0"]=np.zeros((1,1))
            np.savez_compressed(path,**arrays)
            with self.assertRaises(ValueError):load_actor(path)

    def test_structured_actor(self):
        from training_public.terrain_search import make_actor
        actor=make_actor(np.ones(13))
        action=actor(np.ones(54))
        self.assertEqual(action.shape,(13,))
        self.assertTrue(np.max(np.abs(action))<=1.)
        np.testing.assert_array_equal(action[:3],action[3:6])
        np.testing.assert_array_equal(action[6:9],action[9:12])
        with self.assertRaises(ValueError):make_actor(np.full(13,np.nan))

    def test_seeded_physics(self):
        from benchmark.fetch_assets import ROOT
        from training_public.terrain_residual import TerrainEnv
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").exists():
            self.skipTest("Requires pinned assets; python -m benchmark.fetch_assets")
        env=TerrainEnv(cache,randomize=True)
        def rollout():
            o,_=env.reset(seed=99)
            observations=[o.copy()]
            for _ in range(30):
                o,*_=env.step(np.zeros(13,np.float32))
                observations.append(o.copy())
            return np.array(observations)
        a=rollout();b=rollout()
        self.assertEqual(a.shape,(31,54))
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.isfinite(a).all())

if __name__=="__main__":unittest.main()
