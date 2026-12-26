# SPDX-License-Identifier: Apache-2.0
import json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public import terrain_domain_gate_v18 as v
from training_public.terrain_foot_branch_v15 import digest
class DomainGateV18Tests(unittest.TestCase):
    def test_seeds_factors(self):
        seeds=[s for split in v.SEEDS.values() for rows in split.values() for s in rows]
        self.assertEqual(len(seeds),len(set(seeds)));self.assertEqual(len(seeds),50)
        for s in seeds:
            for d in v.DOMAINS:
                f,m,h=v.factors(s,d);self.assertEqual((f,m,h),v.factors(s,d))
                self.assertTrue(.62<=f<=1. and 1.<=m<=1.2 and 1.<=h<=1.22)
        self.assertEqual(v.factors(18200,"nominal"),(1.,1.,1.))
    def test_full_native_archive(self):
        p=ROOT/"evidence/domain_gate_v18";s=json.loads((p/"summary.json").read_text())
        n=substeps=0
        for split in v.SEEDS:
            rows={a:v.read_rows(p,split,a) for a in v.ARMS};base=rows["baseline"]
            for arm,rr in rows.items():
                self.assertTrue(v.matched(base,rr));self.assertEqual(v.stats(rr),s[split]["raw"][arm])
                n+=len(rr);substeps+=sum(x["native_substeps"] for x in rr)
                for r in rr:
                    self.assertEqual(digest(np.asarray(r["second_trace"])),r["second_trace_sha256"])
                    self.assertEqual(r["native_substeps"],r["first_substeps"]+r["second_native_substeps"])
                    self.assertEqual(r["native_substeps"],r["sampled_physics_substeps"])
                    self.assertAlmostEqual(r["setup"]["mass_kg_after"],r["setup"]["mass_kg_before"]*r["setup"]["mass_scale"])
                    self.assertAlmostEqual(r["setup"]["strip_ray_after"],r["setup"]["strip_ray_before"]*r["setup"]["strip_height_scale"])
                    if r["success"]:self.assertLessEqual(r["peak_body_edge_m"],.8);self.assertLessEqual(r["peak_obstacle_force_N"],1.)
            common=[all(rows[a][i]["sampled_numeric_valid"] for a in v.ARMS) for i in range(len(base))]
            for a in v.ARMS:self.assertEqual(v.stats([r for r,k in zip(rows[a],common) if k]),s[split]["common_all_arms_eligible"][a])
        self.assertEqual(n,250);self.assertEqual(substeps,1442204);self.assertFalse(s["integrated_gate"]);self.assertFalse(s["route_promotion"])
    def test_native_domain_assignment(self):
        from training_public.rough_reference_v04 import fetch_reference
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        ref=fetch_reference(cache/"rough_reference_v04")
        e=v.DomainProbe(cache,"fixed",ref);q=e.domain_reset(18284,"combined")
        self.assertLess(q["friction_scale"],1.);self.assertGreater(q["mass_scale"],1.);self.assertGreater(q["strip_height_scale"],1.)
        np.testing.assert_allclose(np.asarray(q["foot_friction_after"]),np.asarray(q["foot_friction_before"])*q["friction_scale"],atol=1e-12)
        self.assertAlmostEqual(q["strip_ray_after"],q["strip_ray_before"]*q["strip_height_scale"])
    def test_retained_success_replay_receipt(self):
        p=ROOT/"evidence/domain_gate_v18";q=json.loads((ROOT/"assets/terrain_domain_v18_demo.json").read_text())
        a=next(r for r in v.read_rows(p,"test","integrated") if r["seed"]==q["seed"]);b=next(r for r in v.read_rows(p,"test","baseline") if r["seed"]==q["seed"])
        self.assertTrue(a["success"] and b["success"] and q["exact_receipt"] and q["baseline_also_success"])
        self.assertEqual(a["interventions"],q["interventions"]);self.assertGreater(q["interventions"]["snag"],0)
        for k in ("native_substeps","peak_body_edge_m","peak_obstacle_force_N","initial_xy","final_xy","second_trace_sha256"):self.assertEqual(a[k],q[k])
if __name__=="__main__":unittest.main()
