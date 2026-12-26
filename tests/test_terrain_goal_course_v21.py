# SPDX-License-Identifier: Apache-2.0
import json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public import terrain_goal_course_v21 as v
from training_public import terrain_domain_gate_v18 as d
class GoalCourseV21Tests(unittest.TestCase):
    def test_fresh_seeds_and_goal(self):
        allseeds=[s for a in v.SEEDS.values() for ss in a.values() for s in ss]
        self.assertEqual(len(allseeds),50);self.assertEqual(len(set(allseeds)),50)
        self.assertFalse(set(allseeds)&{s for a in d.SEEDS.values() for ss in a.values() for s in ss})
        np.testing.assert_array_equal(v.GOAL,np.array([3.6,0.]))
    def test_exact_native_receipts(self):
        p=ROOT/"evidence/goal_course_v21";s=json.loads((p/"summary.json").read_text());n=steps=0
        for split in v.SEEDS:
            rows={a:v.read_rows(p,split,a) for a in v.ARMS};base=rows["baseline"]
            for arm,rr in rows.items():
                self.assertTrue(v.matched(base,rr));self.assertEqual(v.stats(rr),s[split]["all_attempts"][arm])
                n+=len(rr);steps+=sum(r["native_substeps"] for r in rr)
                for r in rr:
                    self.assertEqual(r["native_substeps"],r["first_substeps"]+r["second_substeps"]+r["goal_return_substeps"])
                    self.assertEqual(r["native_substeps"],r["physics_force_samples"])
                    self.assertEqual(v.digest(np.asarray(r["second_trace"])),r["second_trace_sha256"])
                    self.assertEqual(v.digest(np.asarray(r["goal_trace"])),r["goal_trace_sha256"])
                    if r["success"]:
                        self.assertTrue(r["second_success"]);self.assertGreaterEqual(r["goal_stable_controls"],15);self.assertLess(r["goal_distance"],v.GOAL_RADIUS)
                        self.assertLessEqual(r["peak_obstacle_force_N"],1.);self.assertLessEqual(r["peak_body_edge_m"],.8)
            common=[all(rows[a][i]["numeric_valid"] for a in v.ARMS) for i in range(len(base))]
            for a in v.ARMS:self.assertEqual(v.stats([r for r,k in zip(rows[a],common) if k]),s[split]["all_arm_common_valid"][a])
        self.assertEqual((n,steps),(250,1274347));self.assertFalse(any(s["qualified"].values()));self.assertFalse(s["route_promotion"])
    def test_selected_goal_success_video(self):
        p=ROOT/"evidence/goal_course_v21";q=json.loads((ROOT/"assets/terrain_goal_course_v21_demo.json").read_text())
        r=next(x for x in v.read_rows(p,"test",q["arm"]) if x["seed"]==q["seed"])
        b=next(x for x in v.read_rows(p,"test","baseline") if x["seed"]==q["seed"])
        self.assertTrue(r["success"] and q["exact_receipt"]);self.assertFalse(b["success"]);self.assertEqual(q["domain"],"combined")
        for k in ("native_substeps","peak_body_edge_m","peak_obstacle_force_N","initial_xy","final_xy","goal_distance","goal_stable_controls","second_trace_sha256","goal_trace_sha256"):self.assertEqual(q[k],r[k])
    def test_direct_target_does_not_infer_teacher(self):
        from training_public.rough_reference_v04 import fetch_reference
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        ref=fetch_reference(cache/"rough_reference_v04");e=v.CourseProbe(cache,"fixed",ref);e.domain_reset(21200,"nominal");e.substeps=0;e.max_edge=0.;e.peak_force=0.
        # Standard live first-gap acquisition, then the new direct actor.
        st,_,_=v.v14.prefix(e);self.assertEqual(st,"SUCCESS")
        e.course_arm="v20_distilled";e.course_phase="SECOND";e.active=True;e.init_course_controller()
        def forbidden(_):raise AssertionError("reference teacher inferred during direct target")
        e.reference_action=forbidden
        st,_=v.native(e,np.array([.30,0.,0.]),2)
        self.assertEqual(e.new_started,1);self.assertGreater(e.new_controls,0)
        self.assertIn(st,("RUNNING","CONTACT","BODY_CLEARANCE_EXIT","FALL"))
if __name__=="__main__":unittest.main()
