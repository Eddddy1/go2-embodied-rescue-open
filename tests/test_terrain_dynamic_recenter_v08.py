# SPDX-License-Identifier: Apache-2.0
import unittest,json
import numpy as np
import torch
from benchmark.fetch_assets import ROOT
from benchmark.physics_benchmark import make_model,policy_session
from training_public.terrain_dynamic_fall_v07 import Rig
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_dynamic_recenter_v08 import trial
from training_public.terrain_dynamic_recenter_stand_v08 import VAL,TEST
class RecenterTests(unittest.TestCase):
    def test_disjoint(self):
        self.assertTrue(set(VAL).isdisjoint(TEST));self.assertTrue(set(VAL+TEST).isdisjoint(range(80700,81100)))
    def test_live_state_handoff(self):
        cache=ROOT/".asset_cache"
        if not (cache/"policy/exported/policy.onnx.data").exists():self.skipTest("fetch assets")
        torch.set_num_threads(1)
        p=ROOT/"evidence/dynamic_fall_v08_data/v08_stand_test";man=json.loads((p/"manifest.json").read_text())
        i=next(i for i,r in enumerate(man["rows"]) if r["status"]=="DYNAMIC_FALL" and r["direction"]==-1)
        with np.load(p/"states.npz",allow_pickle=False) as z:state=z[f"state_{i}"].copy()
        m=make_model(man["rows"][i]["terrain"],cache);rig=Rig(m);rig.restore(state);t0=rig.d.time
        prior=load(ROOT/"models/terrain_getup_student_v06.npz");gait=policy_session(cache);param=json.loads((ROOT/"evidence/terrain_dynamic_recenter_stand_v08.json").read_text())["selected"]
        a=trial(m,state,prior,gait,param,live_rig=rig);b=trial(m,state,prior,gait,param)
        self.assertEqual(a,b);self.assertAlmostEqual(rig.d.time-t0,a["steps"]*.02,places=6)
if __name__=="__main__":unittest.main()
