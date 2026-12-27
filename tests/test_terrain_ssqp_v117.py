import json
from pathlib import Path
import unittest
import numpy as np
from training_public.terrain_ssqp_audit_v117 import read_rows,summarize,pass_rule
from training_public.terrain_ssqp_flat_v115 import FILES
P=Path(__file__).resolve().parents[1]/"evidence/terrain_ssqp_v117"

class SSQPFlatQualification(unittest.TestCase):
    def test_archive_and_budget(self):
        rows=read_rows(P)
        self.assertEqual(len(rows),26)
        self.assertEqual(sum(r["steps"] for r in rows),46800)
        for r in rows:
            self.assertEqual(r["steps"],1800)
            self.assertEqual(len(r["solves"]),150)
            self.assertEqual(r["qualified"],pass_rule(r))
            self.assertTrue(r["numeric_valid"])
            self.assertEqual(r["status"],"COMPLETE")
            self.assertEqual(r["peak_nonfoot_N"],0.)
        self.assertEqual({r["seed"] for r in rows},{0,11701,11702,11703,11704})
        q=summarize(rows);arch=json.loads((P/"summary.json").read_text())
        def check(a,b):
            if isinstance(a,dict):
                self.assertEqual(set(a),set(b))
                for k in a:check(a[k],b[k])
            elif isinstance(a,list):
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):check(x,y)
            elif isinstance(a,float):self.assertAlmostEqual(a,b,places=12)
            else:self.assertEqual(a,b)
        check(q,arch)
        self.assertEqual(q["test"]["qualified"],16)
        self.assertFalse(q["original_course_qualified"])
        self.assertFalse(q["shared_actuator_contract"])
    def test_forward_stop_is_actual_failure(self):
        rows=read_rows(P)
        a=[r for r in rows if r["name"]=="forward" and r["seed"]>0]
        self.assertEqual(len(a),4)
        self.assertTrue(all(r["tracking_ratio"]>.99 and not r["settled"] and not pass_rule(r) for r in a))
        self.assertTrue(all(max(x["speed"] for x in r["rows"] if x["time"]>=r["seconds"]-.24)>.1 for r in a))
        p=[r for r in rows if r["name"]=="forward" and r["seed"]==0]
        self.assertEqual(len(p),2)
        self.assertEqual(p[0]["rows"],p[1]["rows"])
        self.assertTrue(any("trajectory_stage_gap" in v["status"] for r in p for v in r["solves"]))
    def test_external_contract(self):
        c=json.loads((P/"v115_contract.json").read_text())
        self.assertEqual(c["native_steps"],0)
        self.assertEqual(c["source_digests"],FILES)
        self.assertTrue(c["mapping_equal"])
        self.assertLess(c["state_roundtrip_max_error"],1e-12)
        self.assertTrue(all(r["distance_m"]<1e-12 for r in c["foot_fk"].values()))
        self.assertEqual(c["upstream"]["joint_names"],c["original"]["joint_names"])
        self.assertEqual(c["upstream"]["motors"],c["original"]["motors"])
        self.assertAlmostEqual(c["upstream"]["total_mass_kg"],c["original"]["total_mass_kg"],places=10)
