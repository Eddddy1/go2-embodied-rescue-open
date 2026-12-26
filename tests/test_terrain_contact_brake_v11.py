# SPDX-License-Identifier: Apache-2.0
import unittest,json
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from benchmark.physics_benchmark import make_model
from training_public import terrain_contact_brake_v11 as b
from training_public import terrain_contact_torque_brake_v11 as t
from training_public import terrain_peak_phase_v10 as p
from training_public.terrain_peak_recovery_v09 import states
class ContactBrakeTests(unittest.TestCase):
    def test_groups(self):
        g=[set(b.C[k]) for k in ("train","validation","test")]+[set(t.C[k]) for k in ("validation","test")]
        self.assertEqual(len(set.union(*g)),sum(map(len,g)))
    def test_native_no_brake_equivalence_and_peak(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        rows,_=states(ROOT/"evidence/dynamic_fall_v11_data","v11_train");row,state=next(q for q in rows if q[0]["status"]=="DYNAMIC_FALL")
        b.init(cache,rows);p.init(cache,rows);m=make_model(row["terrain"],cache)
        x=b.rollout(m,state,arm="v06");y=p.rollout(m,state,p.P,p.M)
        # Both use original clipped previous action, same actual PD control.
        self.assertEqual(x["trace_sha256"],y["trace_sha256"])
        self.assertEqual(x["physics_steps"],10*x["steps"]);self.assertGreaterEqual(x["max_displacement_m"],x["displacement_m"])
    def test_capture_target_and_contact_torque_bounded(self):
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        rows,_=states(ROOT/"evidence/dynamic_fall_v11_data","v11_train");row,state=next(q for q in rows if q[0]["status"]=="DYNAMIC_FALL")
        rig=t.TorqueRig(make_model(row["terrain"],cache));rig.restore(state);rig.start_peak()
        x=t.GRID[0];tau=rig.force_tau(x);self.assertTrue(np.isfinite(tau).all());self.assertLessEqual(np.max(abs(tau)),x["cap_tau"])
        target=b.capture_target(rig,b.GRID[0],np.clip(np.zeros(12),rig.lo,rig.hi));self.assertTrue(np.isfinite(target).all())
        self.assertTrue(np.all(target>=rig.lo) and np.all(target<=rig.hi))
if __name__=="__main__":unittest.main()
