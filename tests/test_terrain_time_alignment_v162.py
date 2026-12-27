# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from training_public.terrain_time_alignment_v160 import active_fr_descent,velocity_reference
from training_public.terrain_time_alignment_audit_v162 import run_receipt
ROOT=Path(__file__).resolve().parents[1]/"evidence"
DIRS=("terrain_v160_diagnostic","terrain_v161_design","terrain_v162_test","terrain_v162_parity")
class TimeAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q={d:json.loads((ROOT/d/"summary.json").read_text()) for d in DIRS}
    def test_reference_only_fr_velocity_and_endpoint(self):
        start=np.arange(12,dtype=float);end=start+12
        first=velocity_reference(start,end,0,True)
        self.assertTrue(np.array_equal(first[:3],end[:3]))
        self.assertTrue(np.array_equal(first[6:],end[6:]))
        self.assertTrue(np.array_equal(first[3:6],start[3:6]+1))
        self.assertTrue(np.array_equal(velocity_reference(start,end,11,True),end))
        self.assertTrue(np.array_equal(velocity_reference(start,end,0,False),end))
    def test_forecast_activation_requires_actual_support_release_and_swing(self):
        p=SimpleNamespace(latest={"FR_foot":{"swing":True,"target":[1.332,0.,.02]}},g={"GAIT_PERIOD":10},
            event_map={170:{"crossing":["FL_foot"],"actual_release":174},180:{"crossing":["FR_foot"],"actual_release":None}})
        self.assertTrue(active_fr_descent(p,181,1.22,.09,.032))
        p.event_map[170]["actual_release"]=None
        self.assertFalse(active_fr_descent(p,181,1.22,.09,.032))
        p.event_map[170]["actual_release"]=174;p.latest["FR_foot"]["swing"]=False
        self.assertFalse(active_fr_descent(p,181,1.22,.09,.032))
    def test_actual_model_tracking_gap_and_passive_force(self):
        q=self.q[DIRS[0]];a=q["variants"]["endpoint"]
        self.assertGreater(a["stage_detail"]["181"]["pred_end_vel"][0],27.)
        self.assertLess(a["stage_detail"]["181"]["actual_end_vel"][1],8.4)
        self.assertGreater(a["stage_detail"]["182"]["pred_acc"][0],500.)
        self.assertLess(a["stage_detail"]["182"]["actual_avg_acc"][1],-120.)
        for r in q["rows"]:
            self.assertEqual(r["actual_joint_damping"],[2.]);self.assertEqual(r["model_joint_damping"],[.1])
        a=self.q[DIRS[1]]["variants"]["endpoint"]
        self.assertEqual(a["clipped_force_samples"],78)
        self.assertLess(a["max_passive_damping_residual"],1e-10)
        self.assertGreater(a["force_ranges"]["partial_net"][0],0.)
        self.assertLess(a["force_ranges"]["partial_net"][0],.5)
    def test_replicated_negative_not_promoted(self):
        for d in DIRS[1:3]:
            q=self.q[d];a=q["variants"]["endpoint"];b=q["variants"]["interpolated"]
            self.assertEqual((a["strict"],b["strict"]),(0,0))
            self.assertEqual((a["fr_support"],b["fr_support"]),(0,0))
            self.assertEqual((a["fr_certified"],b["fr_certified"]),(8,8))
            self.assertEqual((a["fr_clips"],b["fr_clips"]),(78,44))
            self.assertTrue(all(x["fr_z_delta_m"]>0 for x in q["paired"]))
            self.assertEqual(b["active_native"],b["changed_native"])
            self.assertEqual(a["changed_native"],0)
    def test_five_cm_regression_and_counts(self):
        for d,n,steps in zip(DIRS,(8,16,16,16),(17760,35520,35520,53760)):
            q=self.q[d];self.assertEqual(q["n"],n);self.assertEqual(q["numeric_valid"],n)
            self.assertEqual(q["steps"],steps);self.assertEqual(q["queries"],20*steps)
            for a in q["variants"].values():
                self.assertEqual(a["invalid_proofs"],0);self.assertLess(a["max_recompute_error_m"],1e-10)
                self.assertEqual(a["strict"],8 if "parity" in d else 0)
                self.assertEqual(a["max_nonfoot_N"],0.)
        for a in self.q[DIRS[-1]]["variants"].values():
            self.assertEqual(a["all_four"],8);self.assertEqual(a["side_steps"],[0,0,0,0])
    def test_actual_time_aligned_archive_recompute(self):
        for d in DIRS:
            p=ROOT/d;f=sorted(p.glob("*_endpoint.json.xz"))[0]
            r=json.loads(lzma.decompress(f.read_bytes()));a=run_receipt(p,r)
            b=next(x for x in self.q[d]["rows"] if (x["seed"],x["pose"],x["variant"])==(a["seed"],a["pose"],a["variant"]))
            for k in ("events_decision","active_native","changed_native","fr_descent_clips","proof_queries"):self.assertEqual(a[k],b[k])
            self.assertLess(a["reference_error"],1e-10);self.assertLess(a["pd_error"],1e-10)
