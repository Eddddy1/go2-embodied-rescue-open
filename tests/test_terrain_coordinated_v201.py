# SPDX-License-Identifier: Apache-2.0
import hashlib,json,lzma,unittest
from pathlib import Path
from training_public.terrain_support_scheduler_v199 import LEGS,MAX_REALIZED_DWELLS,reserve_grade,wait_grade,risk_grade,stable_on_plan
from training_public.terrain_coordinated_audit_v201 import audit_one,unpack
ROOT=Path(__file__).resolve().parents[1];EVID=ROOT/"evidence"
def hist(z=.04,velocity=-.9,missing=1):
    rows=[]
    for i in range(3):
        g=[20.]*4;g[missing]=0.
        feet=[[1.31,0.,.022] for _ in LEGS];feet[missing][2]=z+(i-2)*.002*velocity
        rows.append(dict(step=12+i,stage=1,ground=g,top=[0.]*4,side=[0.]*4,feet=feet,planes=[0.]*4))
    return rows
def grade(typ,rows,missing=1,remaining=2):
    incoming=[LEGS[missing],LEGS[(missing+2)%4]];streaks=[10]*4;streaks[missing]=0
    targets={n:[1.33,0.,0.] for n in incoming}
    return typ(rows,incoming,streaks,targets,True,.78,1.22,.09,.032,remaining)
class Coordinated(unittest.TestCase):
    def test_generic_late_risk_is_leg_agnostic_and_budgeted(self):
        for j in range(4):
            q=grade(risk_grade,hist(missing=j),j)
            self.assertTrue(q["admitted"],(j,q))
            self.assertEqual(q["measurement_grade"]["missing"],LEGS[j])
            self.assertFalse(grade(risk_grade,hist(z=.025,missing=j),j)["admitted"])
            self.assertFalse(grade(risk_grade,hist(missing=j),j,0)["admitted"])
    def test_actual_wait_strict_planned_contact_and_contiguity(self):
        rows=hist(z=.026)
        self.assertTrue(grade(wait_grade,rows)["admitted"])
        rows[-1]["ground"][3]=0.;rows[-1]["top"][3]=15. # wrong planned surface
        self.assertFalse(stable_on_plan(rows[-1],["RR_foot"],.09))
        self.assertFalse(grade(wait_grade,rows)["admitted"])
        rows=hist(z=.026);rows[1]["step"]=90
        self.assertFalse(grade(wait_grade,rows)["admitted"])
    def test_reserve_requires_prior_actual_support(self):
        rows=hist();self.assertTrue(reserve_grade(rows,["FR_foot","RR_foot"],.09,True,1)["admitted"])
        self.assertFalse(reserve_grade(rows,["FR_foot","RR_foot"],.09,False,1)["admitted"])
        rows[-1]["planes"][0]=None
        self.assertFalse(reserve_grade(rows,["FR_foot","RR_foot"],.09,True,1)["admitted"])
    def test_v199_audited_all_four_stages(self):
        p=EVID/"terrain_v199_audit"/"all_four_archive.json.xz";r=json.loads(lzma.decompress(p.read_bytes()))
        a=r["heldout_planned_dwell"]["legs"]
        self.assertEqual(a["FR_foot"]["wait_admitted"],8);self.assertEqual(a["RR_foot"]["missing_at_old_deadline"],0)
        self.assertEqual(a["RL_foot"]["wait_admitted"],7);self.assertEqual(a["RL_foot"]["missing_loaded_at_deadline"],7)
        for row in r["heldout_planned_dwell"]["rows"]:
            self.assertEqual(hashlib.sha256((EVID/"terrain_v195_test"/row["source"]).read_bytes()).hexdigest(),row["sha256"])
    def test_dev_negative_not_promoted_and_budget(self):
        a=json.loads((EVID/"terrain_v200_design"/"summary.json").read_text())["variants"]
        b=json.loads((EVID/"terrain_v200_late_design"/"summary.json").read_text())["variants"]["late_risk"]
        self.assertEqual(a["prior_dwell"]["actual_release_by_leg"]["FR_foot"],4)
        self.assertEqual(a["coordinated"]["waits_per_run"],[2,2,0,0])
        self.assertEqual(a["coordinated"]["actual_release_by_leg"]["FR_foot"],2)
        self.assertEqual(b["strict"],0);self.assertEqual(b["support_by_leg"]["FR_foot"],4)
        self.assertEqual(b["actual_release_by_leg"]["FR_foot"],0)
        self.assertEqual(b["stable_dwell_samples"],25); self.assertEqual(b["native_dwell_samples"],48)
    def test_frozen_and_independent_actual_receipts(self):
        for name,n in (("terrain_v200_design",12),("terrain_v200_late_design",4),("terrain_v201_test",16),("terrain_v201_parity",16)):
            d=EVID/name;s=json.loads((d/"summary.json").read_text());self.assertEqual(s["attempts"],n)
            for line in (d/"frozen_code_sha256.txt").read_text().splitlines():
                digest,path=line.split();self.assertEqual(digest,hashlib.sha256((ROOT/path).read_bytes()).hexdigest())
            f=sorted(d.glob("*_late_risk.json.xz")) or sorted(d.glob("*_coordinated.json.xz"))
            actual=audit_one(d,unpack(f[0]));row=next(x for x in s["rows"] if x["seed"]==actual["seed"] and x["pose"]==actual["pose"] and x["variant"]==actual["variant"])
            self.assertEqual(actual["decisions"],row["decisions"]);self.assertEqual(actual["wait"],row["wait"])
            self.assertLessEqual(actual["realized_waits"],MAX_REALIZED_DWELLS)
            self.assertLess(actual["max_recompute_err_m"],1e-10)
            for x in row["decisions"]:
                if x["actual_release"] is not None:self.assertTrue(x["actual_support"] and x["clearance"] and all(v>=3 for v in x["streak"].values()))
if __name__=="__main__":unittest.main()
