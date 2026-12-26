# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from benchmark.physics_benchmark import make_model
from training_public.terrain_dynamic_residual_v08 import C,DIM,OLD_BANK,bank,gate,feature,residual_command,load_residual
from training_public.terrain_dynamic_fall_v07 import Rig
from training_public.terrain_getup_student_v06 import load
class ResidualRecoveryTests(unittest.TestCase):
    def test_splits(self):
        groups=[set(C[k]) for k in ("train","validation","test")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        self.assertFalse(set.union(*groups)&set(range(70700,71000)))
        self.assertEqual(C["source_train_groups"],["train","dagger"])
    def test_nonregression_gate(self):
        base={"summary":{k:{"success":4} for k in ("all","left","right","flat","strip")}}
        cand={"summary":{k:{"success":4} for k in ("all","left","right","flat","strip")}};cand["summary"]["all"]["success"]=5
        self.assertTrue(gate(cand,base));cand["summary"]["right"]["success"]=3;self.assertFalse(gate(cand,base))
    def test_model_contract(self):
        x=np.zeros(DIM,np.float32);p=load_residual(ROOT/"models/terrain_dynamic_residual_v08.npz")
        a=p(x);self.assertEqual(a.shape,(12,));self.assertLessEqual(float(np.max(abs(a))),1.)
    def test_native_zero_residual(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("run benchmark.fetch_assets first")
        row,state=bank(OLD_BANK,"train")[0]
        rig=Rig(make_model(row["terrain"],cache));rig.restore(state);prior=load(ROOT/"models/terrain_getup_student_v06.npz")
        prev=np.zeros(12,np.float32);origin=rig.d.qpos[:2].copy()
        x,a=feature(rig,prev,origin,0,prior);self.assertEqual(x.shape,(DIM,))
        np.testing.assert_array_equal(a,residual_command(prior,lambda x:np.zeros(12,np.float32),rig,prev,origin,0))
if __name__=="__main__":unittest.main()
