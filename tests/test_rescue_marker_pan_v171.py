# SPDX-License-Identifier: Apache-2.0
"""Recompute receipts from actual archived RGB/segmentation; no hardware."""
import gzip,hashlib,importlib.util,json,math,unittest
from pathlib import Path
import numpy as np
HAS_CV=importlib.util.find_spec("cv2") is not None
ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/"evidence/rescue_marker_pan_v171"
def read(name):return json.loads(gzip.open(PATH/f"{name}_rows.json.gz","rt").read())
@unittest.skipUnless(HAS_CV,"optional vision dependency")
class RescueMarkerPanV171(unittest.TestCase):
    def test_fixed_runtime_extrinsic_and_cycle(self):
        from training_public.rescue_marker_pan_report_v171 import estimate_pan_xy,selected_view
        np.testing.assert_allclose(estimate_pan_xy([.2,.1,1.],[2.,3.],0.,math.pi/2),[2.56,4.],atol=1e-12)
        np.testing.assert_allclose(estimate_pan_xy([.2,.1,1.],[2.,3.],math.pi/2,0.),[2.2,4.36],atol=1e-12)
        self.assertEqual([selected_view(t) for t in (0,5,10,15)],["front","left","right","front"])
        lock=json.loads((PATH/"locked_protocol.json").read_text())
        for name,expected in lock["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT/"training_public"/name).read_bytes()).hexdigest(),expected)
    def test_old_clear_oracle_partition(self):
        from training_public.rescue_marker_pan_report_v171 import old_visibility
        data=json.loads(gzip.open(ROOT/"evidence/rescue_marker_motion_v168/test_routes.json.gz","rt").read())
        q=old_visibility(data)
        self.assertEqual(q,json.loads((PATH/"v168_visibility_reaudit.json").read_text()))
        self.assertEqual(q["totals"],dict(full_projection=12,clear_oracle_qualified=12,actual_qualified=2,any_visible=7))
    def test_dynamic_pair_parity_and_budget(self):
        from training_public.rescue_marker_pan_report_v171 import summarize,YAW_DEG,selected_view
        dev=read("development");test=read("test")
        self.assertEqual(len(dev),16);self.assertEqual(len(test),20)
        self.assertEqual({r["layout_seed"] for r in test},set(range(17100,17120)))
        for seed in range(16900,16908):
            a=next(r for r in dev if r["layout_seed"]==seed and r["mode"]=="front")
            b=next(r for r in dev if r["layout_seed"]==seed and r["mode"]=="pan")
            self.assertEqual(a["trace"],b["trace"]);self.assertEqual(a["physics"],b["physics"]);self.assertEqual(a["status"],b["status"])
            fronts=[f for f in b["frames"] if f["view"]=="front"]
            self.assertEqual(len(a["frames"]),len(fronts))
            self.assertEqual([(f["rgb_sha"],f["visible_mask_sha"],f["clear_mask_sha"]) for f in a["frames"]],[(f["rgb_sha"],f["visible_mask_sha"],f["clear_mask_sha"]) for f in fronts])
        for r in [x for x in dev if x["mode"]=="pan"]+test:
            self.assertEqual(len(r["frames"])%3,0)
            self.assertEqual(len(r["frames"]),r["native_rgb_renders"])
            for f,l,h in zip(r["frames"][::3],r["frames"][1::3],r["frames"][2::3]):
                self.assertEqual([q["view"] for q in (f,l,h)],["front","left","right"])
                self.assertEqual(f["tick"],l["tick"]);self.assertEqual(f["tick"],h["tick"])
                A=np.array([[0.,0.,-1.],[-1.,0.,0.],[0.,1.,0.]])
                R=np.asarray(f["evaluator_camera_matrix"])
                for q in (l,h):
                    np.testing.assert_allclose(q["evaluator_camera_pos_m"],f["evaluator_camera_pos_m"],atol=1e-10)
                    yaw=math.radians(YAW_DEG[q["view"]]);c,s=math.cos(yaw),math.sin(yaw)
                    want=A.T@np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@A
                    np.testing.assert_allclose(R.T@np.asarray(q["evaluator_camera_matrix"]),want,atol=1e-10)
            self.assertEqual(sum(q["view"]==selected_view(q["tick"]) for q in r["frames"]),len(r["frames"])//3)
        m=summarize(test);ref=json.loads((PATH/"test_summary.json").read_text())["arms"]
        for arm in m:
            for field in ("scenes","present","absent","report_present","report_absent","captured_frames","actual_qualified_scenes","joint_report_goal"):
                self.assertEqual(m[arm][field],ref[arm][field])
        self.assertEqual(m["front_2hz"]["captured_frames"],m["cyclic_2hz"]["captured_frames"])
        self.assertEqual(m["all_6hz"]["captured_frames"],3*m["front_2hz"]["captured_frames"])
    def test_static_oracle_constraints_and_diagnostic(self):
        from training_public.rescue_marker_pan_report_v171 import static_summary
        for split in ("oracle_development","oracle_test"):
            data=read(split);q=static_summary(data)
            self.assertEqual(q,json.loads((PATH/f"{split}_summary.json").read_text()))
            for r in data:
                if r["direct_grid_path_m"] is None:self.assertFalse(r["candidates"]);continue
                self.assertLessEqual(len(r["candidates"]),8)
                for c in r["candidates"]:
                    self.assertLessEqual(c["extra_grid_m"],2.+1e-9)
                    self.assertTrue(c["numeric_valid"]);self.assertFalse(c["native_obstacle_contact"])
        d=json.loads(gzip.open(PATH/"static_test_pose_diagnostic.json.gz","rt").read())
        self.assertEqual(d["summary"]["repeated_rgb_renders"],72)
        self.assertTrue(all(all(c["hash_parity"].values()) for r in d["receipts"] for c in r["candidates"]))
        self.assertEqual((d["summary"]["qualified_raw_pose_scenes"],d["summary"]["qualified_locked_pose_scenes"]),(9,3))
    def test_archived_native_images(self):
        from training_public.rescue_marker_contract import sha
        from training_public.rescue_marker_pan_report_v171 import PanRuntime
        rt=PanRuntime();count=0
        for name in ("development","test","oracle_development","oracle_test"):
            for r in read(name):
                if "sample_archive" not in r:continue
                with np.load(PATH/r["sample_archive"],allow_pickle=False) as z:
                    if "indices" in z:
                        pairs=[(r["candidates"][int(i)],rgb,vm,cm) for i,rgb,vm,cm in zip(z["indices"],z["rgb"],z["visible_mask"],z["clear_mask"])]
                    else:
                        fs={(f["tick"],f["view"]):f for f in r["frames"]}
                        pairs=[(fs[(int(t),str(v))],rgb,vm,cm) for t,v,rgb,vm,cm in zip(z["ticks"],z["views"],z["rgb"],z["visible_mask"],z["clear_mask"])]
                    for f,rgb,vm,cm in pairs:
                        count+=1
                        self.assertEqual((sha(rgb),sha(vm),sha(cm)),(f["rgb_sha"],f["visible_mask_sha"],f["clear_mask_sha"]))
                        self.assertEqual((int(vm.sum()),int(cm.sum())),(f["visible_pixels"],f["clear_pixels"]))
                        a,d=rt.report(rgb,np.array(f["odom_xy_m"]),f["odom_yaw_rad"],f["view"])
                        self.assertEqual(d["detected_ids"],f["detected_ids"]);self.assertEqual(a is None,f["report"] is None)
                        if a:np.testing.assert_allclose(a["estimated_world_xy_m"],f["report"]["estimated_world_xy_m"],atol=1e-5,rtol=1e-5)
        self.assertGreater(count,100)
