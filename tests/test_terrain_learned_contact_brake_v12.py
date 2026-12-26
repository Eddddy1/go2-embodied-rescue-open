# SPDX-License-Identifier: Apache-2.0
import unittest,json
import numpy as np
from benchmark.fetch_assets import ROOT
from benchmark.physics_benchmark import make_model
from training_public import terrain_learned_contact_brake_v12 as m
from training_public.terrain_peak_recovery_v09 import states
class LearnedBrakeTests(unittest.TestCase):
    def test_seed_disjoint(self):
        groups=[set(m.C[k]) for k in ("train","dagger","validation","test")]
        self.assertEqual(len(set.union(*groups)),sum(map(len,groups)))
        self.assertEqual(len(m.ACTIONS),7)
    def test_numeric_checkpoint(self):
        model=m.load(ROOT/"models/terrain_learned_contact_brake_v12.npz")
        self.assertIn(m.decide(model,np.zeros(m.DIM,np.float32)),range(len(m.ACTIONS)))
    def test_branch_teacher_preserves_native_state(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        rows,_=states(ROOT/"evidence/dynamic_fall_v11_data","v11_train")
        m.b.init(cache,rows)
        entry=ROOT/"evidence/dynamic_fall_v11_data/brake_entry_train"
        rec=json.loads((entry/"manifest.json").read_text())["records"][0]
        with np.load(entry/"states.npz",allow_pickle=False) as z:
            rig=m.Rig(make_model(rec["terrain"],cache));rig.restore(z[rec["key"]]);rig.start_peak();rig.origin=z[rec["key"]+"_origin"];prev=z[rec["key"]+"_prev"]
        before=rig.capture().copy();x=m.feature(rig,prev,0);self.assertEqual(x.shape,(m.DIM,))
        choice,cost,controls=m.branch_teacher(rig,prev,0)
        self.assertEqual(controls,7*4);self.assertTrue(np.isfinite(cost).all());self.assertEqual(choice,int(np.argmin(cost)))
        np.testing.assert_array_equal(rig.capture(),before)
        tau=rig.force_tau(m.ACTIONS[-1]);self.assertLessEqual(float(np.max(abs(tau))),m.ACTIONS[-1]["cap_tau"])
if __name__=="__main__":unittest.main()
