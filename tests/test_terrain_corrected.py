# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
import numpy as np
from training_public.terrain_corrected import CorrectedTerrainEnv,actor_from_params,load_actor
from benchmark.fetch_assets import ROOT

class CorrectedTerrainTests(unittest.TestCase):
    def test_actor_bounded_and_safe_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"actor.npz"
            np.savez_compressed(p,params=np.ones(12,dtype=np.float32))
            actor=load_actor(p)
            a=actor(np.ones(56,dtype=np.float32))
            self.assertEqual(a.shape,(15,))
            self.assertLessEqual(np.max(np.abs(a)),1.)
            np.testing.assert_array_equal(a[:3],a[3:6])
            np.testing.assert_array_equal(a[6:9],a[9:12])
            with self.assertRaises(ValueError):actor_from_params(np.full(12,np.nan))
    def test_seeded_frame_observations(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("Run benchmark.fetch_assets first")
        env=CorrectedTerrainEnv(cache,True)
        def rollout():
            o,_=env.reset(seed=92)
            row=[o]
            for _ in range(30):
                o,*_=env.step(np.zeros(15,np.float32))
                row.append(o)
                R=env.data.xmat[env.base].reshape(3,3)
                _,_,vel=env.proprio()
                np.testing.assert_allclose(vel[:3],env.data.qvel[3:6])
                np.testing.assert_allclose(vel[3:],R.T@env.data.qvel[:3])
            return np.array(row)
        np.testing.assert_array_equal(rollout(),rollout())

if __name__=="__main__":unittest.main()
