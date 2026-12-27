# SPDX-License-Identifier: Apache-2.0
import json,unittest
from pathlib import Path
from training_public.terrain_support_overlap_audit_v135 import audit,read
from training_public.terrain_support_overlap_v133 import phase_reference,BOUNDARY,DELAY

P=Path(__file__).resolve().parents[1]/"evidence/terrain_support_overlap_v135"

class SupportOverlap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=audit(P)

    def test_phase_clock_bounded(self):
        self.assertIsNone(phase_reference(169,170,173,10))
        self.assertIsNone(phase_reference(170,170,173,10))
        self.assertEqual(phase_reference(173,170,173,10),0.)
        self.assertAlmostEqual(phase_reference(179,170,173,10),6/7)
        self.assertIsNone(phase_reference(180,170,173,10))
        self.assertEqual((BOUNDARY,DELAY),(170,3))

    def test_archive_pairing_and_frozen_scope(self):
        self.assertEqual([self.a[s]["matched"] for s in ("design","validation","test")],[8,8,16])
        self.assertEqual([self.a[s]["n"] for s in ("design","validation","test")],[24,32,48])
        for split,q in self.a.items():
            self.assertEqual(q["numeric_valid"],q["n"])
            self.assertEqual(q["steps"],sum(v["steps"] for v in q["variants"].values()))
            for r in read(P,split):
                self.assertEqual(r["contract"]["native_budget"],3360)
                self.assertEqual(r["contract"]["strip"],[1.,0.,.23,1.2,.05])
                self.assertTrue(r["peak_nonfoot_N"]==0.)
                if r["status"]=="SUPPORT_TRANSFER_REJECT":
                    self.assertFalse(r["qualified"])
                    self.assertEqual(r["steps"],173*12)
                    self.assertTrue(r["overlap_receipts"][-1]["rejected"])

    def test_timing_improvement_is_not_contact_confirmation(self):
        for split,q in self.a.items():
            fixed=q["variants"]["fixed"];overlap=q["variants"]["overlap"]
            self.assertEqual(fixed["strict"],fixed["n"])
            self.assertEqual(overlap["strict"],overlap["n"])
            self.assertEqual(overlap["strict_margin"],overlap["n"])
            self.assertEqual(fixed["strict_margin"],0)
            self.assertEqual(overlap["confirmed_at_release"],0)
            self.assertEqual(overlap["outgoing_both_loaded"],overlap["overlap_samples"])
            self.assertLess(fixed["outgoing_both_loaded"],fixed["overlap_samples"])
        self.assertEqual(self.a["design"]["variants"]["confirmed"]["strict"],0)
        self.assertLess(self.a["validation"]["variants"]["bridge_confirmed"]["strict_confirm_margin"],8)
        self.assertLess(self.a["test"]["variants"]["bridge_confirmed"]["strict_confirm_margin"],16)

    def test_summary_recomputes_discrete_receipts(self):
        stored=json.loads((P/"summary.json").read_text())
        for split,q in self.a.items():
            for k in ("matched","n","steps","numeric_valid"):
                self.assertEqual(q[k],stored[split][k])
            for name,v in q["variants"].items():
                for k in ("strict","strict_margin","strict_confirm_margin","confirmed_at_release","outgoing_both_loaded","distance_queries","flags","solves","statuses"):
                    self.assertEqual(v[k],stored[split]["variants"][name][k])
