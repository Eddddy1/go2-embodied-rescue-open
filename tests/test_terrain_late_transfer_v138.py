# SPDX-License-Identifier: Apache-2.0
import json,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from training_public.terrain_late_transfer_v136 import LateTransferPlan,transfer_phase,TOUCHDOWN,DEADLINE,TRACE_END
from training_public.terrain_late_transfer_audit_v138 import audit,read
from training_public.terrain_ssqp_strip_v127 import StripPlan

P=Path(__file__).resolve().parents[1]/"evidence/terrain_late_transfer_v138"
class LateSupportTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.a=audit(P)

    def test_distinct_contact_and_departure_events(self):
        incoming=("FL","RR")
        self.assertEqual((TOUCHDOWN,DEADLINE,TRACE_END),(173,175,179))
        for k in range(170,173):
            self.assertEqual(transfer_phase("FL",k,10,incoming,173,175),"incoming_swing")
            self.assertEqual(transfer_phase("FR",k,10,incoming,173,175),"outgoing_stance")
        for k in (173,174):
            self.assertEqual(transfer_phase("FL",k,10,incoming,173,175),"incoming_stance")
            self.assertEqual(transfer_phase("FR",k,10,incoming,173,175),"outgoing_stance")
        self.assertEqual(transfer_phase("FR",175,10,incoming,173,175),"outgoing_swing")
        self.assertIsNone(transfer_phase("FR",180,10,incoming,173,175))

    def gate(self,streak,prefix,stage):
        obj=LateTransferPlan.__new__(LateTransferPlan)
        obj.g={"foot_names":["FL","FR","RL","RR"]}
        obj.previous=("FL","RR");obj.touchdown_stage=173;obj.mode="late_confirmed"
        obj.streak=np.asarray(streak);obj.prefix_min=prefix;obj.current_margin=.020;obj.foot_margin=.020
        obj.actual_release=None;obj.release=175;obj.rejected=False;obj.receipts=[]
        with patch.object(StripPlan,"update"):obj.update(stage)
        return obj

    def test_guard_deadline_and_prefix_clearance(self):
        self.assertIsNone(self.gate([3,0,0,3],.005,173).actual_release)
        self.assertEqual(self.gate([3,0,0,3],.005,174).actual_release,174)
        self.assertTrue(self.gate([2,0,0,3],.010,175).rejected)
        self.assertTrue(self.gate([3,0,0,3],.0049,175).rejected)
        self.assertEqual(self.gate([3,0,0,3],.005,175).actual_release,175)

    def test_frozen_original_and_separate_stress_groups(self):
        self.assertEqual([self.a[s]["matched"] for s in ("design","validation","test","stress")],[8,8,16,6])
        self.assertEqual([self.a[s]["n"] for s in ("design","validation","test","stress")],[24,24,32,18])
        for split,q in self.a.items():
            self.assertEqual(q["numeric_valid"],q["n"])
            self.assertEqual(q["steps"],sum(v["steps"] for v in q["variants"].values()))
            for r in read(P,split):
                self.assertEqual(r["contract"]["native_budget"],3360)
                self.assertEqual(r["contract"]["strip"],[1.,0.,.23,1.2,.05])
                if r["status"]=="SUPPORT_TRANSFER_REJECT":
                    self.assertFalse(r["qualified"])
                    self.assertEqual(r["steps"],175*12)
                    self.assertTrue(r["overlap_receipts"][-1]["rejected"])

    def test_independent_contact_and_clearance_qualification(self):
        for split in ("design","validation","test"):
            q=self.a[split];base=q["variants"]["overlap"];late=q["variants"]["late_confirmed"]
            self.assertEqual(base["strict"],base["n"])
            self.assertEqual(base["strict_margin"],base["n"])
            self.assertEqual(base["actual_confirmed"],0)
            self.assertEqual(late["strict"],late["n"])
            self.assertEqual(late["strict_confirm_margin"],late["n"])
            self.assertEqual(late["own_loaded"],late["own_samples"])
            self.assertEqual(late["peak_nonfoot_N"],0.)

    def test_summary_recomputes_counts(self):
        stored=json.loads((P/"summary.json").read_text())
        for split,q in self.a.items():
            for k in ("matched","n","steps","numeric_valid"):
                self.assertEqual(q[k],stored[split][k])
            for name,v in q["variants"].items():
                for k in ("strict","strict_margin","strict_confirm_margin","actual_confirmed","own_loaded","queries","flags","solves","statuses"):
                    self.assertEqual(v[k],stored[split]["variants"][name][k])
