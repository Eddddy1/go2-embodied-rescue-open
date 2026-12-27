# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
from pathlib import Path
import numpy as np
from training_public.terrain_planner_limits_v157 import finalize_options
from training_public.terrain_optimizer_audit_v159 import run_receipt
ROOT=Path(__file__).resolve().parents[1]/"evidence"
DIRS=("terrain_v157_diagnostic","terrain_v158_design","terrain_v159_test","terrain_v159_parity")
class OptimizerEnvelope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q={d:json.loads((ROOT/d/"summary.json").read_text()) for d in DIRS}
    def test_actual_model_bound_receipts(self):
        for d,q in self.q.items():
            for r in q["rows"]:
                v=r["variant"];t=r["planner_torque_upper"]
                if v=="native":
                    self.assertEqual(t,[23.7,23.7,45.43]*4);self.assertEqual(r["planner_velocity_upper"],[None]*12)
                elif v=="static":
                    self.assertEqual(t,[23.5]*12);self.assertEqual(r["planner_velocity_upper"],[30.]*12)
                else:
                    self.assertEqual(t,[23.5]*5+[12.4]+[23.5]*6);self.assertEqual(r["planner_velocity_upper"],[30.]*12)
                self.assertLess(r["max_request_reconstruction_error"],1e-10)
                self.assertLess(r["max_cap_reconstruction_error"],1e-10)
    def test_diagnostic_pd_not_feedforward_clip(self):
        a=self.q[DIRS[0]]["variants"]["native"]
        self.assertEqual(a["fr_all_clips"],78);self.assertEqual(a["ff_outside_physical_on_clip"],0)
        self.assertGreater(a["ff_range"][0],15.)
        self.assertGreater(a["pd_velocity_range"][0],3.7)
        self.assertLess(a["pd_position_range"][1],.01)
        self.assertGreater(a["physical_hi_min"]-a["pd_total_max"],12.4)
        self.assertLess(a["physical_hi_min"]-a["pd_total_max"],12.5)
    def test_strict_failure_and_risk_replicated(self):
        for d in (DIRS[1],DIRS[2]):
            q=self.q[d]["variants"]
            self.assertEqual(q["native"]["fl_releases"],8);self.assertEqual(q["static"]["fl_releases"],8)
            for v in q.values():self.assertEqual(v["strict"],0)
            self.assertEqual(q["fr_reserved"]["status"]["NONFOOT_CONTACT"],4)
            self.assertEqual(q["fr_reserved"]["stop_bodies"],{"FL_calf":4})
            self.assertEqual(q["fr_reserved"]["fr_all_clips"],0)
            self.assertEqual(q["native"]["fr_all_clips"],78);self.assertEqual(q["static"]["fr_all_clips"],76)
            self.assertEqual(q["static"]["fr_support"],0)
        self.assertEqual(self.q[DIRS[2]]["variants"]["fr_reserved"]["complete_fr_scope"],2)
    def test_five_fixture_pair_regression(self):
        q=self.q[DIRS[-1]]
        self.assertEqual(q["matched_groups"],8)
        for a in q["variants"].values():
            self.assertEqual(a["strict"],8);self.assertEqual(a["all_four"],8);self.assertEqual(a["side_steps"],[0,0,0,0])
            self.assertEqual(a["max_nonfoot_N"],0.)
    def test_real_archive_counts_and_recompute(self):
        for d,n,steps in zip(DIRS,(8,24,24,16),(17760,52521,52408,53760)):
            q=self.q[d];self.assertEqual(q["n"],n);self.assertEqual(q["numeric_valid"],n);self.assertEqual(q["steps"],steps);self.assertEqual(q["queries"],20*steps)
            p=ROOT/d;f=sorted(p.glob("*_native.json.xz"))[0]
            r=json.loads(lzma.decompress(f.read_bytes()));a=run_receipt(p,r)
            b=next(x for x in q["rows"] if (x["seed"],x["pose"],x["variant"])==(a["seed"],a["pose"],a["variant"]))
            for key in ("events_decision","planner_torque_upper","fr_descent_clips","proof_queries"):
                self.assertEqual(a[key],b[key])
            self.assertLess(a["proof_max_recompute_error_m"],1e-10)
