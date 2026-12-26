# SPDX-License-Identifier: Apache-2.0
import csv,gzip,json,unittest
from pathlib import Path
from benchmark.fetch_assets import ROOT
class LiveRouteReceiptTests(unittest.TestCase):
    def test_live_route_receipt_contract(self):
        r=json.loads((ROOT/"evidence/terrain_route_live_recenter_v08.json").read_text())
        self.assertEqual(len(r["arms"]["live_recenter"]["trials"]),8)
        for a,b in zip(r["arms"]["v06_student"]["trials"],r["arms"]["live_recenter"]["trials"]):
            k=next((i+1 for i,x in enumerate(a["events"]) if x["event"]=="STUDENT_START"),len(a["events"]))
            self.assertEqual(a["events"][:k],b["events"][:k])
            self.assertLessEqual(b["elapsed_s"],32.00001)
            for e in b["events"]:
                if e["event"]=="HANDOFF":self.assertTrue(e["continuity"])
    def test_trace_monotone_and_boundary_terminal(self):
        groups={}
        with gzip.open(ROOT/"evidence/terrain_route_live_recenter_v08_traces.csv.gz","rt") as f:
            for r in csv.DictReader(f):groups.setdefault((r["arm"],r["seed"]),[]).append(r)
        for (arm,seed),rs in groups.items():
            if arm!="live_recenter":continue
            steps=[int(x["step"]) for x in rs];self.assertTrue(all(b>a for a,b in zip(steps,steps[1:])))
            for i,r in enumerate(rs):
                if abs(float(r["y"]))>.8 or float(r["x"])<-.5 or float(r["x"])>=5:self.assertEqual(i,len(rs)-1)
if __name__=="__main__":unittest.main()
