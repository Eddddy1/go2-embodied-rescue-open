import json,unittest
from pathlib import Path
import numpy as np
from training_public.terrain_ssqp_strip_v127 import safe_target,swing_ref,X0,X1,H,EROSION,STRIP_SCENE
from training_public.terrain_ssqp_strip_audit_v129 import read,groups,audit,qualify
P=Path(__file__).resolve().parents[1]/"evidence/terrain_ssqp_strip_v129"
class StripOracleNegative(unittest.TestCase):
    def test_target_geometry_and_swing(self):
        for x in np.linspace(.6,1.4,101):
            p=safe_target([x,0.,0.])
            self.assertTrue(np.allclose(p,safe_target(p)))
            self.assertTrue(p[0]<=X0-EROSION+1e-12 or p[0]>=X1+EROSION-1e-12 or X0+EROSION-1e-12<=p[0]<=X1-EROSION+1e-12)
        a=safe_target([X1-.05,.14,H]);b=safe_target([X1+.032,.14,0.])
        self.assertTrue(np.allclose(swing_ref(a,b,0,.05),a));self.assertTrue(np.allclose(swing_ref(a,b,1,.05),b))
        self.assertAlmostEqual(swing_ref(a,b,.5,.05)[2],.08)
        self.assertIn('pos="1 0 .025" size=".23 1.2 .025"',STRIP_SCENE)
    def test_matching_physical_receipts(self):
        for split,n,steps in (("design",24,45138),("validation",24,45138),("test",48,90281)):
            rows=read(P,split);g=groups(rows)
            self.assertEqual(len(g),n//3);self.assertEqual(len(rows),n);self.assertEqual(sum(r["steps"] for r in rows),steps)
            for r in rows:
                self.assertTrue(r["numeric_valid"]);self.assertEqual(r["status"],"NONFOOT_CONTACT");self.assertFalse(qualify(r))
                self.assertGreaterEqual(r["peak_nonfoot_N"],12);self.assertFalse(r["rear_final"])
                if r["arm"]=="blind":self.assertEqual(sum(r["top_steps"]),0)
                else:self.assertTrue(all(v>0 for v in r["top_steps"]))
    def test_exact_failure_and_summary(self):
        rows=read(P,"test");q=audit(P);arch=json.loads((P/"summary.json").read_text())
        self.assertEqual(q["test"]["n"],48);self.assertEqual(q["test"]["arms"]["oracle_soft"]["stop_contact_bodies"],{"FL_calf→terrain_0":16})
        self.assertEqual(q["test"]["arms"]["oracle_region"]["stop_contact_bodies"],{"FL_calf→terrain_0":16})
        self.assertEqual(q["test"]["arms"]["blind"]["stop_contact_bodies"],{"FL_calf→terrain_0":8,"FR_calf→terrain_0":8})
        for r in rows:
            z=r["stop_receipt"];self.assertEqual(z["step"],r["steps"])
            top=max(z["contacts"],key=lambda c:c["normal_force_N"])
            if r["arm"]!="blind":
                self.assertGreater(top["pos"][0],1.20)
                self.assertLess(top["pos"][0],1.24)
                self.assertLess(z["feet"][0][0],X1+EROSION)
        for s in ("design","validation","test"):
            self.assertEqual(q[s]["steps"],arch[s]["steps"])
            for a in ("blind","oracle_soft","oracle_region"):
                for k in ("pass_count","statuses","top_contact_foot_steps","stop_contact_bodies","solves"):
                    self.assertEqual(q[s]["arms"][a][k],arch[s]["arms"][a][k])
                self.assertAlmostEqual(q[s]["arms"][a]["root_last_sample_median"],arch[s]["arms"][a]["root_last_sample_median"],places=12)
