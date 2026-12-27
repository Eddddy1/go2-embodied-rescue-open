import json,unittest
from pathlib import Path
from training_public.terrain_ssqp_startup_audit_v123 import read,summarize,choose,groups
P=Path(__file__).resolve().parents[1]/"evidence/terrain_ssqp_startup_v123"
class StartupFactorial(unittest.TestCase):
    def test_design_factorial_and_frozen_selection(self):
        rr=read(P,"design");g=groups(rr);s=summarize(rr)
        self.assertEqual(len(rr),64);self.assertEqual(len(g),16)
        self.assertEqual(s["steps"],115200);self.assertEqual(choose(s),"both")
        self.assertEqual({k:v["qualified"] for k,v in s["metrics"].items()},{"old":13,"warm":11,"stance":15,"both":16})
        self.assertEqual(s["comparisons"]["both"]["lost"],0)
        for r in rr:
            if r["options"]["startup"]:
                self.assertEqual(r["startup_receipt"]["start_stage"],30)
                self.assertEqual(r["startup_receipt"]["transition_count"],1)
            else:self.assertIsNone(r["startup_receipt"])
    def test_independent_gates(self):
        v=summarize(read(P,"validation"));t=summarize(read(P,"test"))
        self.assertEqual((v["n"],v["steps"],v["metrics"]["both"]["qualified"]),(80,144000,40))
        self.assertEqual((t["n"],t["steps"],t["metrics"]["both"]["qualified"]),(160,288000,79))
        self.assertEqual(t["comparisons"]["both"]["gained"],13)
        self.assertEqual(t["comparisons"]["both"]["lost"],0)
        self.assertEqual(t["comparisons"]["both"]["new_physical_risk"],0)
        self.assertEqual(t["metrics"]["both"]["settled"],80)
        self.assertEqual(t["metrics"]["both"]["flags_by_phase"][0],75)
        self.assertEqual(t["metrics"]["old"]["flags_by_phase"][0],245)
        failed=[r for r in read(P,"test") if r["variant"]=="both" and not r["qualified"]]
        self.assertEqual(len(failed),1)
        self.assertEqual((failed[0]["seed"],failed[0]["name"],failed[0]["nonconverged"]),(12331,"forward",16))
        self.assertTrue(failed[0]["settled"])
    def test_timing_and_report(self):
        s=json.loads((P/"summary.json").read_text())
        self.assertEqual(s["selected"],"both");self.assertFalse(s["flat_qualified"])
        t=summarize(read(P,"timing"))
        self.assertEqual((t["n"],t["steps"]),(8,14400))
        self.assertEqual(t["groups"],4)
        self.assertEqual(t["metrics"]["both"]["solves"],600)
        for key in ("design","validation","test","timing"):
            z=summarize(read(P,key))
            self.assertEqual(z["steps"],s[key]["steps"])
            for a in z["metrics"]:
                for k in ("qualified","nonconverged","solves","overruns","flags_by_phase"):
                    self.assertEqual(z["metrics"][a][k],s[key]["metrics"][a][k])
