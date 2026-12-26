# SPDX-License-Identifier: Apache-2.0
import json
import unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_route_recovery_v07 import Route,trial,CONFIG
from training_public.terrain_getup_student_v06 import load
class RouteTests(unittest.TestCase):
    def test_splits_and_route(self):
        c=json.loads(CONFIG.read_text())
        a=set(sum(c["development_seeds"].values(),[]));b=set(sum(c["test_seeds"].values(),[]))
        self.assertFalse(a&b)
        x=np.array(c["waypoints"]);self.assertGreater(len(x),2);self.assertTrue(np.all(np.diff(x[:,0])>0))
    def test_native_route_and_force_cleanup(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.with_suffix(".onnx.data").exists():self.skipTest("fetch rough public asset")
        c=json.loads(CONFIG.read_text());e=Route(cache,"fixed",path,c);e.reset(seed=79901)
        t=e.data.time;q=e.data.qpos.copy();e.nav_step(np.array([0.,20.,0.,30.,0.,0.]))
        self.assertGreater(e.data.time,t);self.assertFalse(np.array_equal(q,e.data.qpos))
        self.assertTrue(np.all(e.data.xfrc_applied==0));self.assertEqual(e.recovery_obs(np.zeros(12,np.float32)).shape,(45,))
        self.assertEqual(e.reference_observation().shape,(235,))
    def test_paired_prefix(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.with_suffix(".onnx.data").exists():self.skipTest("fetch rough public asset")
        c=json.loads(CONFIG.read_text());c["max_steps"]=250
        actor=load(ROOT/"models/terrain_getup_student_v06.npz")
        a=trial(cache,path,actor,c,"fixed",79902,False,[35,60,14],True)
        b=trial(cache,path,actor,c,"fixed",79902,True,[35,60,14],True)
        k=min(len(a["trace"]),len(b["trace"]))
        # Identical physical states until the first state transition at a fall.
        for x,y in zip(a["trace"][:k],b["trace"][:k]):
            if x["state"]!=y["state"]:break
            self.assertEqual(x,y)
        self.assertEqual(a["push_updates"],b["push_updates"])
if __name__=="__main__":unittest.main()
