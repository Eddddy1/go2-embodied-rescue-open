# SPDX-License-Identifier: Apache-2.0
import unittest
import tempfile
from pathlib import Path
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT
from training_public.terrain_v03 import MultiTerrainEnv,actor_from_params,load_actor,feasible,MODES

class TerrainV03Tests(unittest.TestCase):
    def test_policy_and_fallback(self):
        p=np.array([.3,.5,.1,.1,-.2,.1],np.float32)
        o=np.zeros(56,np.float32);o[5]=-1.;o[48]=1.;o[55]=1.
        actor=actor_from_params(p);a=actor(o)
        self.assertLess(a[12],0.)
        self.assertTrue(np.max(np.abs(a[:12]))<=.25)
        q=o.copy();q[54]=1.;np.testing.assert_array_equal(actor(q),a)
        q[45]=-1.;self.assertTrue(np.all(actor(q)==0))
        q=o.copy();q[5]=-.6;self.assertTrue(np.all(actor(q)==0))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"params.npz";np.savez_compressed(path,params=p)
            np.testing.assert_array_equal(load_actor(path)(o),a)
        with self.assertRaises(ValueError):actor_from_params(np.full(6,np.nan))
    def test_validation_per_domain_gate(self):
        success={"reached":True,"fallen":False,"status":"SUCCESS","max_progress_x_m":3.25}
        fall={"reached":False,"fallen":True,"status":"FALL","max_progress_x_m":1.}
        stall={"reached":False,"fallen":False,"status":"STALL","max_progress_x_m":1.}
        base={m:[success,fall] for m in MODES}
        improved={m:[success,stall] for m in MODES}
        self.assertTrue(feasible(improved,base,True))
        shifted={"fixed":[fall,fall],"perturbed":[success,success],"irregular":[success,stall]}
        self.assertTrue(feasible(shifted,base,False))
        self.assertFalse(feasible(shifted,base,True))
    def test_irregular_ray_geometry_and_repeatability(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx").is_file():self.skipTest("Run benchmark.fetch_assets first")
        env=MultiTerrainEnv(cache,"irregular")
        def run():
            o,_=env.reset(seed=3121)
            physical=env.model.geom_size[env.terrain_ids].copy()
            quat=env.model.geom_quat[env.terrain_ids].copy()
            seq=[o]
            for _ in range(30):
                o,*_=env.step(np.zeros(15,np.float32));seq.append(o)
            return physical,quat,np.array(seq)
        a,b,c=run();d,e,f=run()
        np.testing.assert_array_equal(a,d);np.testing.assert_array_equal(b,e);np.testing.assert_array_equal(c,f)
        self.assertGreater(np.max(abs(b[:,3])),0.)
        env.data.qpos[0]=1.;env.data.qpos[1]=0.;env.data.qpos[3:7]=[1,0,0,0];mujoco.mj_forward(env.model,env.data)
        h=env.heights()
        self.assertGreater(np.max(h),.1)
        env.layout[:]=0
        np.testing.assert_array_equal(h,env.heights())
if __name__=="__main__":unittest.main()
