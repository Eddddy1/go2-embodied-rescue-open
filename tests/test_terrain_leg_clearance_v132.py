import json,unittest
from pathlib import Path
from training_public.terrain_leg_clearance_audit_v132 import audit,read
from training_public.terrain_leg_candidate_v131 import choose,captures
from training_public.terrain_leg_clearance_v130 import RESERVE

P=Path(__file__).resolve().parents[1]/"evidence/terrain_leg_clearance_v132"
class WholeLegExit(unittest.TestCase):
    def test_actual_snapshot_and_static_geometry_selection(self):
        cap=captures(P);self.assertEqual(len(cap),8)
        q=audit(P);c=q["capture"];self.assertEqual(c["snapshots"],102);self.assertEqual(c["restored_exact"],8)
        self.assertEqual(c["raw_first_path_samples"],1248);self.assertEqual(c["corrected_path_samples"],1248)
        self.assertEqual(c["static_distance_queries"],24960)
        self.assertGreater(c["native_zero_positive_aabb"],0)
        for x in ("1.262","1.282"):
            self.assertEqual(c["static_scan"][x]["fixed_root"]["feasible"],0);self.assertEqual(c["static_scan"][x]["observed_root"]["feasible"],0)
        self.assertEqual(c["static_scan"]["1.302"]["fixed_root"]["feasible"],8)
        self.assertEqual(c["static_scan"]["1.342"]["fixed_root"]["feasible"],0)
        self.assertEqual(c["static_scan"]["1.342"]["observed_root"]["feasible"],8)
        self.assertEqual(choose(cap)["desired_m"],1.342)
        self.assertFalse(choose(cap)["fixed_root_feasible_at_desired"])
    def test_independent_physical_success_not_guard_success(self):
        q=audit(P);self.assertEqual((q["design"]["n"],q["design"]["steps"]),(24,59532))
        self.assertEqual((q["test"]["n"],q["test"]["steps"]),(48,119064))
        self.assertEqual(q["test"]["variants"]["old"]["strict"],0)
        self.assertEqual(q["test"]["variants"]["clearance"]["strict"],16)
        self.assertEqual(q["test"]["variants"]["clearance"]["peak_nonfoot_max_N"],0.)
        self.assertEqual(q["test"]["variants"]["clearance_guard"]["statuses"],{"DESCENT_ADMISSION_REJECT":16})
        self.assertEqual(q["test"]["variants"]["clearance_guard"]["guard_first_stage"],{"168":16})
        self.assertTrue(q["ungated_local_qualified"])
        self.assertFalse(q["closed_loop_guard_qualified"])
    def test_live_geometric_margin_limitation(self):
        q=audit(P);t=q["actual_trace"];self.assertEqual((t["n"],t["steps"]),(8,21702))
        self.assertEqual(t["true_geometry"]["clearance"]["samples"],528)
        self.assertEqual(t["true_geometry"]["old"]["samples"],294)
        self.assertTrue(all(x<0 for x in t["true_geometry"]["old"]["min_nonfoot_each"]))
        self.assertTrue(all(0<x<RESERVE for x in t["true_geometry"]["clearance"]["min_nonfoot_each"]))
        a=json.loads((P/"summary.json").read_text())
        self.assertEqual(q["selection"],a["selection"])
        for s in ("design","test","actual_trace"):
            self.assertEqual(q[s]["steps"],a[s]["steps"])
            for v in q[s]["variants"]:
                for k in ("strict","statuses","flags","solves"):
                    self.assertEqual(q[s]["variants"][v][k],a[s]["variants"][v][k])
