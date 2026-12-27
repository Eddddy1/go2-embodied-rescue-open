# SPDX-License-Identifier: Apache-2.0
import json,unittest
from pathlib import Path
import numpy as np
from training_public.terrain_event_transfer_v140 import sphere_box_signed,far_edge_exit
from training_public.terrain_all_leg_receipts_v139 import audit,read
from training_public.terrain_leg_archive_v141 import load

P=Path(__file__).resolve().parents[1]/"evidence/terrain_all_leg_v141"
class AllLegTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q=audit(P)
    def test_exact_sphere_box_and_transition(self):
        self.assertAlmostEqual(sphere_box_signed([1.,0.,.072],[1.,0.,.025],[.23,1.2,.025],.022),0.,places=12)
        self.assertAlmostEqual(sphere_box_signed([1.,0.,.05],[1.,0.,.025],[.23,1.2,.025],.022),-.022)
        self.assertAlmostEqual(sphere_box_signed([1.26,0.,.05],[1.,0.,.025],[.23,1.2,.025],.022),.008)
        self.assertTrue(far_edge_exit([1.198,0,.05],[1.342,0,0],.05,1.23,.032))
        self.assertFalse(far_edge_exit([1.198,0,.05],[.7,0,0],.05,1.23,.032))
        self.assertFalse(far_edge_exit([1.198,0,0],[1.342,0,0],.05,1.23,.032))
    def test_evidence_counts_and_full_raw_archive(self):
        self.assertEqual([self.q[s]["n"] for s in ("audit","event","validation")],[8,24,16])
        self.assertEqual([self.q[s]["steps"] for s in ("audit","event","validation")],[26880,71520,53340])
        for split,q in self.q.items():
            self.assertEqual(q["n"],q["numeric_valid"])
            self.assertEqual(q["queries"],q["steps"]*20)
            for r in read(P,split):
                a,raw=load(P,r["all_leg_trace_file"])
                self.assertEqual(raw.shape[:2],(r["steps"],4))
                self.assertEqual(raw.shape[2],5 if split=="audit" else 2)
                if split!="audit":self.assertEqual(int(a["query_count"]),r["steps"]*20)
                self.assertEqual(r["peak_nonfoot_N"],0.)
            self.assertLess(max(r["analytic_error_m"] for r in q["rows"]),1e-10)
    def test_original_and_event_guard(self):
        for split,var in (("audit","fixed"),("event","fixed")):
            rr=[r for r in self.q[split]["rows"] if r["variant"]==var]
            self.assertTrue(all(r["qualified"] and [e["boundary"] for e in r["events"]]==[170,180,230,240] for r in rr))
            self.assertEqual(sum(e["actual_confirmed_at_release"] for r in rr for e in r["events"]),8)
        rr=[r for r in self.q["event"]["rows"] if r["variant"]=="event_fixed"]
        self.assertTrue(all(r["qualified"] and len(r["events"])==4 and all(e["actual_confirmed_at_release"] for e in r["events"]) for r in rr))
        rr=[r for r in read(P,"event") if r["variant"]=="event"]
        self.assertTrue(all(r["status"]=="SUPPORT_TRANSFER_REJECT" and r["steps"]==185*12 and not r["qualified"] for r in rr))
        self.assertTrue(all(r["overlap_receipts"][-1]["boundary"]==180 for r in rr))
    def test_exact_edge_pilot_not_original_full_window_qualification(self):
        rr=[r for r in self.q["validation"]["rows"] if r["variant"]=="event_edge"]
        self.assertEqual(sum(r["qualified"] for r in rr),7)
        self.assertEqual(sum(e["actual_confirmed_at_release"] for r in rr for e in r["events"]),31)
        self.assertTrue(all(l["exact_foot_edge_min"]>=.005 for r in rr for e in r["events"] for l in e["legs"]))
        rejected=next(r for r in rr if not r["qualified"])
        self.assertEqual(rejected["status"],"SUPPORT_TRANSFER_REJECT")
        last=rejected["events"][-1];self.assertEqual(last["boundary"],240)
        self.assertLess(last["legs"][0]["exact_foot_early_no_top_min"],0)
        # Exact edge metric is explicitly not a replacement for original
        # conservative full-window requirement.
        self.assertTrue(all(any(l["foot_min_non_top"]<.005 for e in r["events"] for l in e["legs"]) for r in rr))
    def test_saved_receipts(self):
        stored=json.loads((P/"summary.json").read_text())
        for split,q in self.q.items():
            for k in ("n","steps","numeric_valid","queries"):
                self.assertEqual(q[k],stored[split][k])
            for r,s in zip(q["rows"],stored[split]["rows"]):
                self.assertEqual((r["seed"],r["pose"],r["variant"],r["status"]),(s["seed"],s["pose"],s["variant"],s["status"]))
                self.assertEqual(len(r["events"]),len(s["events"]))
