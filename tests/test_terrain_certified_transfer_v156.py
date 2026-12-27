# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
from pathlib import Path
import numpy as np
import mujoco as mj
from training_public.terrain_distance_certificate_v153 import checked_certificate
from training_public.terrain_certified_audit_v156 import run_receipt

ROOT=Path(__file__).resolve().parents[1]/"evidence"
DIRS=("terrain_v154_design","terrain_v155_validation","terrain_v156_test","terrain_v156_parity")
class CertifiedTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q={d:json.loads((ROOT/d/"summary.json").read_text()) for d in DIRS}
    def test_projection_invalid_and_overlap(self):
        m=mj.MjModel.from_xml_string("""<mujoco><worldbody>
          <geom type="cylinder" size=".2 .3" pos="0 0 0" euler="0 45 0"/>
          <geom type="box" size=".1 .4 .4" pos=".05 0 0"/>
          <geom type="ellipsoid" size=".1 .2 .3" pos="2 0 0"/>
        </worldbody></mujoco>""")
        d=mj.MjData(m);mj.mj_forward(m,d)
        self.assertEqual(checked_certificate(m,d,0,1)["lower_m"],0.)
        self.assertIsNone(checked_certificate(m,d,2,1))
        d.geom_xmat[0,0]=float("nan")
        self.assertIsNone(checked_certificate(m,d,0,1))
    def test_actual_fresh_attempts_and_not_promoted(self):
        for d,n,steps in zip(DIRS,(24,16,16,16),(52320,35520,35520,53760)):
            q=self.q[d];self.assertEqual(q["n"],n);self.assertEqual(q["numeric_valid"],n)
            self.assertEqual(q["steps"],steps);self.assertEqual(q["queries"],20*steps)
            for r in q["variants"].values():
                self.assertEqual(r["max_nonfoot_N"],0.)
                self.assertEqual(r["invalid_proofs"],0)
                self.assertLess(r["max_recompute_error_m"],1e-10)
                self.assertEqual(r["proof_queries"],4*r["proof_rows"])
                self.assertEqual(r["projection_axes"],17*r["proof_queries"])
                self.assertEqual(r["strict"],8 if "parity" in d else 0)
    def test_proof_release_and_support_conflict(self):
        d=self.q[DIRS[0]]["variants"];self.assertEqual(d["old"]["fl_releases"],0)
        for v in ("proof","proof_xz"):
            self.assertEqual(d[v]["fl_releases"],8);self.assertEqual(d[v]["fr_support"],0)
            self.assertEqual(d[v]["fr_certified"],8)
        x=self.q[DIRS[1]]["variants"];self.assertEqual(x["proof_drop"]["fr_support"],0)
        self.assertEqual(x["proof_drop"]["fr_streaks"],[0,0,2,2,0,0,0,0])
        x=self.q[DIRS[2]]["variants"];self.assertEqual(x["proof_drop2"]["fr_support"],2)
        self.assertEqual(x["proof_drop2"]["fr_certified"],6)
        self.assertLess(x["proof_drop2"]["fr_edge_min"],0.)
        self.assertEqual(x["proof_drop2"]["strict"],0)
    def test_five_cm_exact_native_parity(self):
        q=self.q[DIRS[-1]];self.assertEqual(q["identical_raw_sha_pairs"],8)
        for v in ("old","proof"):
            r=q["variants"][v];self.assertEqual(r["strict"],8);self.assertEqual(r["actual_all_four"],8)
            self.assertEqual(r["event_releases"],32);self.assertEqual(r["event_actual_support"],32)
            self.assertEqual(r["side_steps"],[0,0,0,0])
    def test_actual_geometry_archive_recomputed(self):
        # Recompute one actual native archive per cohort from saved transforms,
        # exact all-leg min witness/loads, and every decision window. The full
        # standalone auditor verifies every archived sample.
        for d in DIRS:
            p=ROOT/d;f=next(sorted(p.glob("*_proof*.json.xz")).__iter__())
            r=json.loads(lzma.decompress(f.read_bytes()));q=run_receipt(p,r)
            expected=next(x for x in self.q[d]["rows"] if x["seed"]==q["seed"] and x["pose"]==q["pose"] and x["variant"]==q["variant"])
            self.assertEqual(q["events_decision"],expected["events_decision"])
            self.assertEqual(q["proof_queries"],expected["proof_queries"])
            self.assertLess(q["proof_max_recompute_error_m"],1e-10)
    def test_all_real_releases_have_complete_samples_and_support(self):
        for q in self.q.values():
            for row in q["rows"]:
                for e in row["events_decision"]:
                    if e["actual_release"] is not None:
                        self.assertTrue(e["support"])
                        self.assertTrue(e["certified"])
                        self.assertTrue(all(n==e["expected"] for n in e["count"].values()))
