# SPDX-License-Identifier: Apache-2.0
import json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public.terrain_route_replan_v08 import ReplanRoute,CONFIG,BASE_CONFIG,trial_v08,gate
from training_public.terrain_route_recovery_v07 import trial
from training_public.terrain_getup_student_v06 import load

class ReplanTests(unittest.TestCase):
    def test_splits(self):
        d=json.loads(CONFIG.read_text())
        sets=[set(sum(d[k].values(),[])) for k in ("development","validation","test")]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
    def test_reanchor_no_physics_change(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.exists():self.skipTest("fetch assets")
        c=json.loads(BASE_CONFIG.read_text());p=json.loads(CONFIG.read_text())["candidates"][2]
        e=ReplanRoute(cache,"fixed",path,c,p);e.reset(seed=8991)
        e.nav_step(None);q=e.data.qpos.copy();v=e.data.qvel.copy();t=e.data.time
        e.reanchor();np.testing.assert_array_equal(e.anchor,q[:2]);np.testing.assert_array_equal(q,e.data.qpos);np.testing.assert_array_equal(v,e.data.qvel);self.assertEqual(t,e.data.time)
        self.assertTrue(e.can_retry());e.retry();self.assertFalse(e.can_retry())
    def test_pre_recovery_prefix(self):
        cache=ROOT/".asset_cache";path=cache/"rough_reference_v04/unitree_go2_rough/exported/policy.onnx"
        if not path.exists():self.skipTest("fetch assets")
        c=json.loads(BASE_CONFIG.read_text());c["max_steps"]=250;d=json.loads(CONFIG.read_text());a=load(ROOT/"models/terrain_getup_student_v06.npz")
        old=trial(cache,path,a,c,"fixed",8992,True,d["push"],True)
        new=trial_v08(cache,path,a,c,"fixed",8992,True,d["push"],d["candidates"][1],True)
        stop=next((i+1 for i,x in enumerate(old["events"]) if x["event"]=="HANDOFF"),len(old["events"]))
        self.assertEqual(old["events"][:stop],new["events"][:stop])
if __name__=="__main__":unittest.main()
