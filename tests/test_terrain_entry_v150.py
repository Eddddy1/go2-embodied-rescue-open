# SPDX-License-Identifier: Apache-2.0
import json,lzma,unittest
from pathlib import Path
from collections import Counter
from training_public.terrain_entry_audit_v148 import audit,read
from training_public.terrain_entry_track_v148 import ENTRY_X

P=Path(__file__).resolve().parents[1]/"evidence/terrain_entry_v150"
class EntryStanceTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q=audit(P)
    def test_evidence_derived_target_and_matched_contract(self):
        self.assertEqual(ENTRY_X,.708)
        self.assertLessEqual(ENTRY_X,.78-.022-.005-.026034620780424067)
        for split in ("diagnostic","design","test"):
            groups={}
            for r in read(P,split):
                self.assertEqual(r["contract"]["strip"],[1.,0.,.22,1.2,.09])
                self.assertEqual(r["contract"]["native_budget"],3360)
                groups.setdefault((r["domain"],r["seed"],r["pose"]),[]).append(r)
            for g in groups.values():self.assertEqual(len({json.dumps(r["contract"],sort_keys=True) for r in g}),1)
    def test_partial_bottleneck_removed_not_strict_success(self):
        self.assertEqual([self.q[s]["n"] for s in ("diagnostic","design","test")],[8,24,16])
        self.assertEqual([self.q[s]["steps"] for s in ("diagnostic","design","test")],[15949,49470,32669])
        for split,q in self.q.items():
            self.assertEqual(q["numeric_valid"],q["n"])
            self.assertEqual(q["queries"],q["steps"]*20)
            self.assertEqual(q["variants"]["base"]["strict"],0)
            self.assertEqual(q["variants"]["base"]["status"],{"NONFOOT_CONTACT":8})
        t=self.q["test"]["variants"];self.assertEqual(t["region"]["strict"],0)
        self.assertEqual(t["region"]["status"],{"SUPPORT_TRANSFER_REJECT":8})
        self.assertEqual(t["region"]["peak_nonfoot_N"],0.)
        self.assertEqual(t["region"]["actual_rl_near_stance_side"],0)
        self.assertGreater(t["base"]["actual_rl_near_stance_side"],0)
        self.assertGreater(t["region"]["rl_min_nonfoot"],.005)
        for r in read(P,"test"):
            if r["variant"]=="region":
                self.assertEqual(r["steps"],2100)
                self.assertTrue(r["overlap_receipts"][-1]["support"])
                self.assertFalse(r["overlap_receipts"][-1]["clearance"])
                self.assertLess(r["overlap_receipts"][-1]["nonfoot_min"]["FL_foot"],.005)
    def test_native_frame_tracking_not_torque_saturation(self):
        d=self.q["diagnostic"]["variants"]["base"]
        self.assertEqual(d["rl_torque_clips"],0)
        self.assertGreater(d["aligned_frame_x_forward"],.04)
    def test_static_and_frame_coordinates_distinct(self):
        q=json.loads((P/"exit_static_summary.json").read_text())
        self.assertEqual(len(q),16)
        self.assertEqual(sum(len(x["samples"]) for x in q),160)
        self.assertTrue(all(s["qualified"] for r in q for s in r["samples"] if s["x"]==1.352))
        t=json.loads((P/"exit_target_static.json").read_text())
        self.assertEqual((t["common"],t["derived"]),(1.352,1.392))
        self.assertTrue(any(not s["qualified"] for s in t["checks"] if s["x"]==1.392))
        z=json.loads(lzma.decompress((P/"exit_root_static.json.xz").read_bytes()))
        self.assertEqual(len(z),144)
        self.assertTrue(all(r["all_ik_qualified"] for r in z if r["root_shift_x"]==0 and r["exit_target_x"]==1.352))
        f=json.loads((P/"frame_target_static.json").read_text())
        self.assertEqual(len(f),64)
        self.assertTrue(all(.018<r["frame_minus_sphere"][0]<.021 for r in f))
    def test_summary_recomputes_counts(self):
        old=json.loads((P/"summary.json").read_text())
        for split,q in self.q.items():
            for k in ("n","steps","numeric_valid","queries","variants"):self.assertEqual(q[k],old[split][k])
