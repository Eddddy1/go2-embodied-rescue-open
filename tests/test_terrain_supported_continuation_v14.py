# SPDX-License-Identifier: Apache-2.0
import gzip,json,unittest
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public import terrain_supported_continuation_v14 as v

class SupportedContinuation(unittest.TestCase):
    def test_group_disjoint(self):
        seeds=sum(v.SEEDS.values(),[])
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertGreater(v.TARGET2,v.TARGET1)
        self.assertAlmostEqual(v.CENTER2,-.51)
    def test_native_receipts_and_shared_prefix(self):
        p=ROOT/"evidence/terrain_supported_continuation_v14"
        summary=json.loads((p/"summary.json").read_text())
        for split,seeds in v.SEEDS.items():
            base=None
            for arm,m in summary[split].items():
                r=v.read_archive(p,split,arm)
                self.assertEqual([x["seed"] for x in r],seeds)
                self.assertEqual(v.stats(r),m)
                for x in r:
                    self.assertLess(abs(x["initial_xy"][0]),.071)
                    self.assertEqual(v.digest(np.asarray(x["prefix_trace"])),x["first_trace_sha256"])
                    self.assertEqual(v.digest(np.asarray(x["second_trace"])),x["second_trace_sha256"])
                    self.assertEqual(x["native_substeps"],x["first_substeps"]+x["second_native_substeps"])
                    if x["success"]:
                        self.assertEqual(x["first_status"],"SUCCESS")
                        self.assertGreaterEqual(x["final_xy"][0],v.TARGET2-.03)
                        self.assertLessEqual(x["peak_body_edge_m"],.8)
                        self.assertLessEqual(x["peak_obstacle_force_N"],1)
                    if x["first_status"]!="SUCCESS":self.assertEqual(x["second_native_substeps"],0)
                if base is None:base=r
                else:self.assertTrue(v.matched(base,r))
        self.assertEqual(summary["two_gap_gate"],all(summary[k+"_gate"] for k in v.SEEDS))
        self.assertFalse(summary["route_promotion"])
    def test_exact_heldout_replay_receipt(self):
        p=ROOT/"evidence/terrain_supported_continuation_v14"
        video=json.loads((ROOT/"assets/terrain_supported_continuation_v14_demo.json").read_text())
        row=next(r for r in v.read_archive(p,video["split"],video["arm"]) if r["seed"]==video["seed"])
        self.assertTrue(row["success"] and video["exact_receipt"])
        self.assertEqual(row["terrain"],"irregular")
        for key in ("native_substeps","initial_xy","final_xy","peak_body_edge_m","peak_obstacle_force_N","handoff"):
            self.assertEqual(row[key],video[key])
    def test_gate_requires_success_and_nonregression(self):
        a={k:{"second_pass":1,"contacts":0,"falls":0,"exits":0} for k in ("all","fixed","irregular")}
        b={k:{"second_pass":0,"contacts":0,"falls":0,"exits":0} for k in a}
        self.assertTrue(v.gate(a,b));a["fixed"]["contacts"]=1;self.assertFalse(v.gate(a,b))
if __name__=="__main__":unittest.main()
