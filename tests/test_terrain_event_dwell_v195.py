# SPDX-License-Identifier: Apache-2.0
import hashlib,json,unittest
from pathlib import Path
from training_public.terrain_touchdown_timing_v193 import wait_grade,stable_other
from training_public.terrain_event_dwell_audit_v195 import audit_one,unpack

ROOT=Path(__file__).resolve().parents[1]
EVID=ROOT/"evidence"

def history():
    return [dict(step=10+i,fr_center=[1.3,0.,.031-.002*i],ground=[20.,0.,22.,25.],top=[0.]*4,side=[0.]*4) for i in range(3)]

class DwellQualification(unittest.TestCase):
    def test_measured_wait_gate_bound_and_fail_closed(self):
        q=wait_grade(history(),True,3,1.22,.032)
        self.assertTrue(q["admitted"])
        self.assertLessEqual(q["eta_s"]+3*.002,.024)
        for bad in ("geometry","other","edge","descending","eta","missing","side"):
            h=history();clear=True;streak=3
            if bad=="geometry":clear=False
            elif bad=="other":streak=2
            elif bad=="edge":h[-1]["fr_center"][0]=1.24
            elif bad=="descending":h[-1]["fr_center"][2]=.05
            elif bad=="eta":
                h[-2]["fr_center"][2]=.081;h[-1]["fr_center"][2]=.08
            elif bad=="missing":h=h[:2]
            elif bad=="side":h[-2]["side"][3]=3.
            self.assertFalse(wait_grade(h,clear,streak,1.22,.032)["admitted"],bad)
    def test_stable_support_requires_all_three_and_no_side(self):
        self.assertTrue(stable_other([10.,0.,0.,1.1],[0.,0.,20.,0.],[0.]*4))
        self.assertFalse(stable_other([10.,10.,0.,1.1],[0.,0.,0.,0.],[0.]*4))
        self.assertFalse(stable_other([10.,0.,20.,1.1],[0.]*4,[0.,0.,0.,1.1]))
    def test_v193_original_archive_and_gate(self):
        r=json.loads((EVID/"terrain_v193_timing"/"archive_timing.json").read_text())
        for key,n,src in (("design_endpoint",4,"terrain_v188_design"),("heldout_endpoint",8,"terrain_v189_test")):
            a=r[key]
            self.assertEqual(a["n"],n);self.assertEqual(a["fr_no_load"],n)
            self.assertEqual(a["candidate_wait_admitted"],n)
            self.assertEqual(a["certified"],n);self.assertEqual(a["actual_support"],0)
            self.assertGreaterEqual(a["z_range_m"][0],.022)
            for x in a["rows"]:
                self.assertEqual(hashlib.sha256((EVID/src/x["source"]).read_bytes()).hexdigest(),x["source_sha256"])
    def test_development_actual_release_but_not_strict(self):
        r=json.loads((EVID/"terrain_v194_design"/"summary.json").read_text())
        a=r["variants"]["endpoint"];b=r["variants"]["planned_dwell"]
        self.assertEqual((a["strict"],b["strict"]),(0,0))
        self.assertEqual((a["actual_release_by_leg"]["FR_foot"],b["actual_release_by_leg"]["FR_foot"]),(0,4))
        self.assertEqual(b["actual_release_by_leg"]["RR_foot"],4)
        self.assertEqual(b["used_dwell_releases"],4)
        self.assertEqual(b["stable_dwell_samples"],48)
    def test_frozen_source_and_receipts(self):
        for name,n in (("terrain_v194_design",8),("terrain_v195_test",16),("terrain_v195_parity",16)):
            d=EVID/name;summary=json.loads((d/"summary.json").read_text());self.assertEqual(summary["attempts"],n)
            for line in (d/"frozen_code_sha256.txt").read_text().splitlines():
                digest,path=line.split();self.assertEqual(digest,hashlib.sha256((ROOT/path).read_bytes()).hexdigest())
            p=sorted(d.glob("*_planned_dwell.json.xz"))[0]
            a=audit_one(d,unpack(p))
            b=next(x for x in summary["rows"] if x["seed"]==a["seed"] and x["pose"]==a["pose"] and x["variant"]==a["variant"])
            self.assertEqual(a["decisions"],b["decisions"])
            self.assertEqual(a["reserve"],b["reserve"])
            self.assertEqual(a["wait"],b["wait"])
            self.assertLess(a["max_recompute_err_m"],1e-10)
    def test_actual_release_and_total_budget_guards(self):
        for name in ("terrain_v194_design","terrain_v195_test","terrain_v195_parity"):
            s=json.loads((EVID/name/"summary.json").read_text())
            self.assertEqual(s["numeric_valid"],s["attempts"])
            for x in s["rows"]:
                self.assertEqual(x["contract"]["native_budget"],3360)
                self.assertLessEqual(x["steps"],3360);self.assertLessEqual(x["peak_applied_Nm"],23.5+1e-10)
                for d in x["decisions"]:
                    if d["actual_release"] is not None:
                        self.assertTrue(d["actual_support"] and d["clearance"])
                        self.assertTrue(all(v>=3 for v in d["streak"].values()))
                        self.assertIn(d["stage"]-d["boundary"],(4,5,6))
                        if d["stage"]==d["boundary"]+6:
                            self.assertEqual(d["crossing"],["FR_foot"])
                            self.assertTrue(d["used_dwell"])
                            self.assertEqual(x["stable_dwell_samples"],12)
if __name__=="__main__":unittest.main()
