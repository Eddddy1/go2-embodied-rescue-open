import json,unittest
from pathlib import Path
import numpy as np
from training_public.terrain_ssqp_common_audit_v120 import read,audit,groups,qualify
from training_public.terrain_ssqp_common_v118 import effort_limit,schedule,END_STAGE

P=Path(__file__).resolve().parents[1]/"evidence/terrain_ssqp_common_v120"
class SharedPlantMPC(unittest.TestCase):
    def test_same_plant_motor_and_command(self):
        rows=read(P,"test")
        self.assertEqual(len(rows),240)
        g=groups(rows)
        self.assertEqual(len(g),80)
        for a in g.values():
            self.assertEqual(len({r["contract"]["initial_sha"] for r in a.values()}),1)
            self.assertEqual(len({r["contract"]["initial_geom_sha"] for r in a.values()}),1)
            self.assertEqual(len({r["contract"]["command_sha"] for r in a.values()}),1)
            self.assertTrue(all(r["max_applied_Nm"]<=23.5 for r in a.values()))
        req=np.array([100.,100.,-100.,-100.])
        vel=np.array([0.,30.,0.,-30.])
        self.assertTrue(np.array_equal(effort_limit(req,vel,np.tile([-45.43,45.43],(4,1))),[23.5,0.,-23.5,0.]))
        self.assertTrue(np.allclose(schedule("forward")[150],0))
        self.assertEqual(END_STAGE,130)

    def test_actual_stop_and_solver_qualification(self):
        rows=read(P,"test")
        t=[r for r in rows if r["arm"]=="terminal_mpc"]
        c=[r for r in rows if r["arm"]=="continuous_mpc"]
        self.assertEqual(sum(r["settled"] for r in t),80)
        self.assertEqual(sum(qualify(r) for r in t),72)
        self.assertEqual(sum(qualify(r) for r in c),0)
        self.assertTrue(all(r["status"]=="COMPLETE" and r["terminal_events"][0]["stage"]==130 and r["terminal_four_support_fraction"]==1. for r in t))
        bad=[r for r in t if not qualify(r)]
        self.assertEqual(len(bad),8)
        self.assertTrue(all(r["nonconverged"]>15 and r["settled"] for r in bad))
        self.assertTrue(all(r["contract"]["initial_pose"]=="reference_default" for r in bad))

    def test_recompute_receipts_keep_debug_separate(self):
        result=audit(P);arch=json.loads((P/"summary.json").read_text())
        def rec(a,b):
            if isinstance(a,dict):
                self.assertEqual(set(a),set(b))
                for k in a:rec(a[k],b[k])
            elif isinstance(a,float):self.assertAlmostEqual(a,b,places=12)
            else:self.assertEqual(a,b)
        rec(result,arch)
        self.assertEqual(result["contract_debug"]["attempts"],6)
        self.assertEqual(result["contract_debug"]["steps"],8464)
        self.assertEqual(result["test"]["total_steps"],431652)
        self.assertEqual(result["test"]["terminal_vs_reference"]["lost"],1)
        self.assertFalse(result["qualified_for_course"])
