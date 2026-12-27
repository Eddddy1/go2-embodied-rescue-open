import json,unittest
from pathlib import Path
from training_public.terrain_ssqp_iteration_v124 import read,summarize,groups,audit
P=Path(__file__).resolve().parents[1]/"evidence/terrain_ssqp_iteration_v126"

class FixedIterationBudget(unittest.TestCase):
    def test_pair_contract_and_exact_native_counts(self):
        expect={"design":(32,57600,16),"validation":(80,144000,40),"test":(160,288000,80),"timing":(8,14400,4)}
        for split,(n,steps,pairs) in expect.items():
            rr=read(P,split);g=groups(rr);s=summarize(rr)
            self.assertEqual((s["n"],s["steps"],s["valid"],s["groups"]),(n,steps,n,pairs))
            for a in g.values():
                self.assertEqual(a["two"]["startup_receipt"],a["three"]["startup_receipt"])
                self.assertTrue(a["two"]["options"]["startup"] and a["three"]["options"]["warm"])
                for v,r in a.items():
                    self.assertEqual(r["status"],"COMPLETE")
                    self.assertEqual(r["steps"],1800)
                    self.assertEqual(len(r["solves"]),150)
                    self.assertLessEqual(max(z["iterations"] for z in r["solves"]),r["options"]["iters"])
    def test_qualified_only_offline_and_keep_constraint_tail(self):
        q=audit(P);t=q["test"];v=q["validation"]
        self.assertTrue(q["design_admitted"])
        self.assertTrue(q["offline_flat_qualified"])
        self.assertFalse(q["hard_realtime_demonstrated"])
        self.assertEqual((t["metrics"]["two"]["qualified"],t["metrics"]["three"]["qualified"]),(80,80))
        self.assertEqual((t["metrics"]["two"]["nonconverged"],t["metrics"]["three"]["nonconverged"]),(745,186))
        self.assertEqual(t["comparison"]["lost"],0)
        self.assertEqual(t["comparison"]["new_physical_risk"],0)
        self.assertGreater(v["metrics"]["three"]["constraint_violation_quantiles"][-1],1.)
        self.assertGreater(t["metrics"]["three"]["constraint_violation_quantiles"][-1],t["metrics"]["two"]["constraint_violation_quantiles"][-1])
    def test_archive_and_static_terrain_smoke(self):
        a=json.loads((P/"terrain_api_contract.json").read_text())
        self.assertEqual(a["native_steps"],0);self.assertEqual(a["mpc_solves"],0)
        self.assertTrue(a["contact_setter_and_restore_accepted"])
        self.assertTrue(a["unattached_translation_bound_constructed_and_updated"])
        self.assertEqual([r["height"] for r in a["terrain_queries"]],[0.,.05,.09,.13])
        self.assertTrue(all(r["height"]==r["query_height"] for r in a["terrain_queries"]))
        q=audit(P);arch=json.loads((P/"summary.json").read_text())
        self.assertEqual(q["offline_flat_qualified"],arch["offline_flat_qualified"])
        for split in ("design","validation","test","timing"):
            for v in ("two","three"):
                for k in ("qualified","nonconverged","overruns","iterations_hist","time_limits"):
                    self.assertEqual(q[split]["metrics"][v][k],arch[split]["metrics"][v][k])
                for k in ("stage_gap_quantiles","constraint_violation_quantiles","timing_quantiles_s","norm_dx_quantiles","norm_du_quantiles"):
                    for x,y in zip(q[split]["metrics"][v][k],arch[split]["metrics"][v][k]):self.assertAlmostEqual(x,y,places=12)
