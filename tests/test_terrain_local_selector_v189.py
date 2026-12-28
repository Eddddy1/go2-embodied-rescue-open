# SPDX-License-Identifier: Apache-2.0
import hashlib,json,lzma,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from training_public.terrain_damping_diagnostic_v187 import motor_request,summarize as summarize_damping
from training_public.terrain_local_selector_v188 import (activation,residual_vector,add_optional_residual,
   choose_from_predictions,CHOICES,RESIDUAL_NM)
from training_public.terrain_local_selector_audit_v189 import audit_one,unpack

ROOT=Path(__file__).resolve().parents[1]
EVID=ROOT/"evidence"

class LocalSelector(unittest.TestCase):
    def test_signed_motor_and_opt_in_only(self):
        q=np.zeros(12);v=np.ones(12);ff=np.arange(12,dtype=float)
        ref=motor_request(ff,q,q,q,v,np.tile([-1.,1.],(12,1)))
        np.testing.assert_array_equal(ref,ff-.2)
        self.assertIs(add_optional_residual(ref,None),ref)
        for a in CHOICES:
            r=residual_vector(a);self.assertLessEqual(np.linalg.norm(r),RESIDUAL_NM+1e-12)
            np.testing.assert_array_equal(r[:3],0.);np.testing.assert_array_equal(r[6:],0.)
            np.testing.assert_array_equal(add_optional_residual(ref,r),ref+r)
    def test_activation_requires_actual_transfer_and_missing_confirmed_load(self):
        ev={"crossing":["FR_foot"],"actual_release":None,"streak":np.zeros(4,dtype=int),"targets":{"FR_foot":[1.33,0.,0.]}}
        p=SimpleNamespace(g={"foot_names":["FL_foot","FR_foot","RL_foot","RR_foot"],"GAIT_PERIOD":10},rejected=False,
            event_map={170:{"crossing":["FL_foot"],"actual_release":174},180:ev})
        # A planned stance can still need measured incoming touchdown; don't
        # bypass the deadline and don't act before the prior actual release.
        self.assertIs(activation(p,184,[1.31,0.,.025],1.22,.032,.09),ev)
        self.assertIsNone(activation(p,185,[1.31,0.,.025],1.22,.032,.09))
        self.assertIsNone(activation(p,181,[1.24,0.,.025],1.22,.032,.09))
        ev["streak"][1]=3;self.assertIsNone(activation(p,181,[1.31,0.,.025],1.22,.032,.09))
        ev["streak"][1]=0;p.event_map[170]["actual_release"]=None
        self.assertIsNone(activation(p,181,[1.31,0.,.025],1.22,.032,.09))
    def test_candidate_cannot_trade_away_clearance_or_other_support(self):
        base=dict(valid=True,peak_nonfoot_N=0.,side_samples=0,other_streak=10,fr_streak=0,min_up=1.,min_root_z=.34,
            min_fr_edge_m=.01,min_fr_nonfoot_m=.01,fr_end_z=.035,floor_contact_center_z=.022,fr_end_xy=[1.31,0.],residual_Nm=[0.,0.,0.])
        improved=base|{"fr_end_z":.026,"residual_Nm":[0.,0.,2.]}
        self.assertEqual(choose_from_predictions([base,improved])[0],1)
        for delta in ({"min_fr_edge_m":.0049},{"min_fr_nonfoot_m":.0049},{"side_samples":1},
                      {"other_streak":9},{"peak_nonfoot_N":2.},{"min_root_z":.18},{"valid":False}):
            self.assertEqual(choose_from_predictions([base,improved|delta]),(0,0.))
    def test_v187_heldout_predictive_gate_and_source_receipts(self):
        d=EVID/"terrain_v187_damping";summary=json.loads((d/"summary.json").read_text())
        self.assertTrue(summary["admit_model_based_selector"])
        for name,src in (("design","terrain_v161_design"),("heldout","terrain_v162_test")):
            cases=json.loads(lzma.decompress((d/f"{name}_receipts.json.xz").read_bytes()))
            self.assertEqual(summarize_damping(cases),summary[name])
            self.assertEqual(summary[name]["stages"],16)
            self.assertEqual(summary[name]["native_short_branch_steps"],768)
            self.assertEqual(summary[name]["corrected_vs_proxy_wins"],16)
            self.assertLess(summary[name]["metrics"]["pd_native"]["fr_v_error"],1e-8)
            for c in cases:
                self.assertEqual(c["source_sha256"],hashlib.sha256((EVID/src/c["source"]).read_bytes()).hexdigest())
                self.assertTrue(all(max(s["check_req_applied_passive_actuator"])<1e-8 for s in c["stages"]))
    def test_frozen_controller_source_and_actual_receipt_recompute(self):
        for name,n in (("terrain_v188_design",8),("terrain_v189_test",16),("terrain_v189_parity",16)):
            d=EVID/name;summary=json.loads((d/"summary.json").read_text());self.assertEqual(summary["attempts"],n)
            for line in (d/"frozen_code_sha256.txt").read_text().splitlines():
                digest,path=line.split();self.assertEqual(digest,hashlib.sha256((ROOT/path).read_bytes()).hexdigest())
            files=sorted(d.glob("*_oracle_selector.json.xz"))
            a=audit_one(d,unpack(files[0]))
            b=next(x for x in summary["rows"] if x["seed"]==a["seed"] and x["pose"]==a["pose"] and x["variant"]==a["variant"])
            self.assertEqual(a["decisions"],b["decisions"])
            self.assertEqual(a["forecast_clone_steps"],b["forecast_clone_steps"])
            self.assertLess(a["max_recompute_err_m"],1e-10)
            self.assertLess(a["max_clip_error"],1e-8)
    def test_legacy_no_options_exact_physics(self):
        r=json.loads((EVID/"terrain_v189_legacy"/"legacy_parity.json").read_text())
        self.assertEqual(r["old_stable_sha256"],r["new_stable_sha256"])
        self.assertEqual(r["actual_attempts"],2)
        self.assertEqual(r["old"]["steps"]+r["new"]["steps"],r["native_steps"])
        self.assertNotIn("local_selector_v188",r["new"])
        self.assertNotIn("options",r["new"])
        self.assertEqual(r["excluding_only"],"solves[*].seconds")
if __name__=="__main__":unittest.main()
