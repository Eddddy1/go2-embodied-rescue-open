# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from benchmark.physics_benchmark import make_model
from training_public.terrain_peak_phase_v10 import C,LO,HI,ZERO,PeakRig,train_rows,rollout
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_dynamic_recovery_symmetry_v07 import Reflect
class PeakPhaseTests(unittest.TestCase):
    def test_parameter_and_split_contract(self):
        self.assertEqual(LO.shape,(14,));self.assertTrue(np.all((ZERO>=LO)&(ZERO<=HI)))
        self.assertTrue(set(C["validation"]).isdisjoint(C["test"]))
        self.assertTrue(set(C["validation"]+C["test"]).isdisjoint(range(80700,91000)))
        rows=train_rows();self.assertTrue(all(80700<=r["seed"]<=80723 or 90900<=r["seed"]<=90905 for r,s in rows))
    def test_native_zero_equivalence_and_peak(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        row,state=train_rows()[0];m=make_model(row["terrain"],cache);prior=load(ROOT/"models/terrain_getup_student_v06.npz")
        mirror=Reflect(prior);a=rollout(m,state,prior,mirror);b=rollout(m,state,prior,mirror,ZERO)
        self.assertEqual(a["trace_sha256"],b["trace_sha256"])
        self.assertEqual(a["physics_steps"],10*a["steps"])
        self.assertGreaterEqual(a["max_displacement_m"]+1e-12,a["displacement_m"])
if __name__=="__main__":unittest.main()
