# SPDX-License-Identifier: Apache-2.0
import json,unittest
import numpy as np
from benchmark.fetch_assets import ROOT
from training_public import terrain_foot_branch_v15 as v
from training_public import terrain_strip_guard_v15 as g
from training_public.terrain_foot_receipts_v15 import read
from training_public import terrain_supported_continuation_v14 as old
class FootBranchV15(unittest.TestCase):
    def test_train_numeric_archive(self):
        p=ROOT/"evidence/foot_branch_v15";r=json.loads((p/"summary.json").read_text());t=r["train"]
        with np.load(ROOT/"datasets/foot_branch_v15/train.npz",allow_pickle=False) as z:a={k:z[k] for k in z.files}
        self.assertEqual(a["x"].shape,(222,90))
        self.assertTrue(set(a["seed"])<=set(v.SEEDS["train"]))
        for k,x in a.items():
            self.assertTrue(np.isfinite(x).all());self.assertEqual(v.digest(x),t["array_hashes"][k])
        self.assertEqual(t["class_counts"],np.bincount(a["action"],minlength=len(v.MODES)).tolist())
        self.assertEqual(t["updates"],1200)
        self.assertEqual(t["branch_substeps"],110439)
        with np.load(ROOT/"models/terrain_foot_branch_v15.npz",allow_pickle=False) as z:w={k:z[k] for k in z.files}
        self.assertIn(v.predictor(w)(a["x"][0]),range(len(v.MODES)))
        rows=read(p,"train_teacher");self.assertEqual(v.metrics(rows),t["summary"])
    def test_matched_receipts_and_native_bounds(self):
        for module,name in ((v,"foot_branch_v15"),(g,"strip_guard_v15")):
            p=ROOT/"evidence"/name;s=json.loads((p/"summary.json").read_text())
            seeds=sum(module.SEEDS.values(),[]);self.assertEqual(len(seeds),len(set(seeds)))
            for split in ("validation","test"):
                base=None
                for arm,m in s[split].items():
                    rows=read(p,f"{split}_{arm}");self.assertEqual([r["seed"] for r in rows],module.SEEDS[split])
                    self.assertEqual(module.metrics(rows) if module is v else module.stats(rows),m)
                    for r in rows:
                        self.assertEqual(v.digest(np.asarray(r["second_trace"])),r["second_trace_sha256"])
                        self.assertEqual(v.digest(np.asarray(r["foot_samples"])),r["diagnostic_sha256"])
                        self.assertEqual(r["native_substeps"],r["first_substeps"]+r["second_native_substeps"])
                        self.assertEqual(r["branch_substeps"],0)
                        if r["success"]:
                            self.assertEqual(r["first_status"],"SUCCESS");self.assertLessEqual(r["peak_body_edge_m"],.8);self.assertLessEqual(r["peak_obstacle_force_N"],1.)
                        if r["foot_samples"]:
                            d=np.asarray(r["foot_samples"]);self.assertEqual(d.shape[1],51)
                            self.assertLessEqual(np.max(d[:,18]),.38+1e-12)
                    if base is None:base=rows
                    else:self.assertTrue(old.matched(base,rows))
            self.assertFalse(s["route_promotion"])
    def test_retrospective_stall_and_exact_replay(self):
        r=read(ROOT/"evidence/foot_branch_diagnose_v15","report");self.assertEqual(len(r),4)
        ref={x["seed"]:x for x in old.read_archive(ROOT/"evidence/terrain_supported_continuation_v14","test","envelope")}
        for x in r:
            y=ref[x["seed"]]
            self.assertTrue(x["archived_v14_parity"]);self.assertEqual(x["status"],y["status"]);self.assertEqual(x["native_substeps"],y["native_substeps"]);np.testing.assert_allclose(x["final_xy"],y["final_xy"],rtol=0,atol=1e-12)
        for x in r[:3]:
            self.assertEqual(x["status"],"SECOND_TIMEOUT");self.assertLess(x["diagnostics"]["strip_mean_vx"],.02);self.assertLess(x["diagnostics"]["strip_mean_torque_saturation"],.001)
        self.assertEqual(r[-1]["status"],"SUCCESS")
    def test_native_zero_parity_and_teacher_restore(self):
        from training_public.rough_reference_v04 import fetch_reference
        from training_public.terrain_second_gap_v13 import snapshot
        cache=ROOT/".asset_cache"
        if not (cache/"go2/go2.xml").exists():self.skipTest("fetch assets")
        ref=fetch_reference(cache/"rough_reference_v04")
        e=v.FootProbe(cache,"fixed",ref);e.reset(seed=15568);e.substeps=0;e.max_edge=0.;e.peak_force=0.
        st,_,_=old.prefix(e);self.assertEqual(st,"SUCCESS")
        e.active=True;s=snapshot(e);q0=e.saturations;n0=e.motor_samples
        k,scores,steps,qualities=v.branch_teacher(e)
        np.testing.assert_array_equal(snapshot(e)[0],s[0]);self.assertEqual((e.saturations,e.motor_samples),(q0,n0))
        self.assertGreater(steps,0);self.assertEqual(scores.shape,(5,));self.assertEqual(qualities.shape,(5,2))
        self.assertIn(k,range(5))
        # Exact same machine controls for original baseline and zero residual.
        a=old.worker((cache,ref,14505,"envelope"));b,_=v.worker((cache,ref,14505,"baseline",None))
        self.assertEqual(a["status"],b["status"]);self.assertEqual(a["native_substeps"],b["native_substeps"])
        np.testing.assert_array_equal(a["final_xy"],b["final_xy"])
        self.assertEqual(a["first_trace_sha256"],b["first_trace_sha256"])
    def test_demo_receipt(self):
        q=json.loads((ROOT/"assets/terrain_foot_branch_v15_demo.json").read_text());r=next(x for x in read(ROOT/"evidence/foot_branch_v15","test_heuristic") if x["seed"]==q["seed"])
        self.assertTrue(q["exact_receipt"] and r["success"]);self.assertGreater(q["nonzero_residual_controls"],0)
        for k in ("native_substeps","peak_body_edge_m","peak_obstacle_force_N","initial_xy","final_xy","second_trace_sha256"):self.assertEqual(q[k],r[k])
if __name__=="__main__":unittest.main()
