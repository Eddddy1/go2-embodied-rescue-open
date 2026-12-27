# SPDX-License-Identifier: Apache-2.0
import json,unittest
from pathlib import Path
from training_public.terrain_contact_sync_audit_v142 import audit,read,top_contacts
from training_public.terrain_continuity_audit_v144 import audit as continuity
from training_public.terrain_event_transfer_v140 import continuous_swing_phase,sweep_only_extension_phase

P=Path(__file__).resolve().parents[1]/"evidence/terrain_contact_v144"
class ContactSyncContinuity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=audit(P);cls.q=continuity(P)
    def test_phase_only_sweep_extension(self):
        self.assertEqual(continuous_swing_phase(235,235,243),0.)
        self.assertEqual(continuous_swing_phase(243,235,243),1.)
        self.assertAlmostEqual(sweep_only_extension_phase(236,235,240),.2)
        self.assertAlmostEqual(sweep_only_extension_phase(241,235,240),.8)
        self.assertAlmostEqual(sweep_only_extension_phase(242,235,240),1.)
        self.assertAlmostEqual(sweep_only_extension_phase(243,235,240),1.)
    def test_sync_exact_native_pre_state(self):
        self.assertEqual(len(self.s),10)
        self.assertEqual(sum(r["steps"] for r in self.s),32340)
        self.assertEqual(sum(r["n"] for r in self.s),370)
        a=[x for r in self.s for x in r["negative_with_zero_load"]]
        self.assertEqual(len(a),69)
        self.assertTrue(all(x["actual_top"] and x["pre_top"] and x["post_top"] and x["post_exact"]>x["pre_exact"] for x in a))
        self.assertEqual(max(r["actual_pre_contact_distance_max_error"] for r in self.s),0.)
        self.assertGreater(max(r["actual_post_contact_distance_max_error"] for r in self.s),.001)
    def test_continuity_negative_result_retained(self):
        self.assertEqual([self.q[s]["n"] for s in ("design","validation")],[24,24])
        self.assertEqual([self.q[s]["steps"] for s in ("design","validation")],[73980,75420])
        for split,ug,g in (("design","continuous_fixed","continuous_edge"),("validation","sweep_fixed","sweep_edge")):
            q=self.q[split];v=q["variants"]
            self.assertEqual(q["n"],q["numeric_valid"])
            self.assertEqual(q["queries"],q["steps"]*20)
            self.assertEqual(v["event_edge"]["strict"],7)
            self.assertEqual(v[ug]["strict"],8)
            self.assertEqual(v[g]["strict"],0)
            self.assertEqual(v[g]["status"],{"SUPPORT_TRANSFER_REJECT":8})
            self.assertEqual(v[g]["old_conservative_joint"],0)
        self.assertEqual(self.q["design"]["variants"]["continuous_fixed"]["actual_confirmed"],24)
        self.assertEqual(self.q["validation"]["variants"]["sweep_fixed"]["actual_confirmed"],32)
    def test_all_native_contact_receipts(self):
        n=0;neg=0
        for r in read(P):
            for x in r["contact_sync"]:
                n+=1
                a=top_contacts(x["actual_evaluation_contacts"]);pre=top_contacts(x["pre"]["contacts"]);post=top_contacts(x["post"]["contacts"])
                if a and pre:self.assertAlmostEqual(a[0]["dist"],pre[0]["dist"],places=12)
                if x["post"]["exact"]<0 and sum(max(0.,c["force"][0]) for c in a)<=0:
                    neg+=1
                    self.assertTrue(a and pre and post)
                    self.assertGreater(x["post"]["exact"],x["pre"]["exact"])
        self.assertEqual((n,neg),(1924,325))
    def test_discrete_receipts_recompute(self):
        z=json.loads((P/"continuity_summary.json").read_text())
        for s,q in self.q.items():
            for k in ("n","steps","numeric_valid","queries","matched"):self.assertEqual(q[k],z[s][k])
            for v,r in q["variants"].items():self.assertEqual(r,z[s]["variants"][v])
