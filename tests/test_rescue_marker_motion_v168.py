# SPDX-License-Identifier: Apache-2.0
"""Archive integrity and RGB-only observer regression, no hardware run."""
import gzip
import importlib.util
import json
import unittest
from pathlib import Path
import numpy as np

HAS_CV=importlib.util.find_spec("cv2") is not None
ROOT=Path(__file__).resolve().parents[1]/"evidence/rescue_marker_motion_v168"

def read(split):
    return json.loads(gzip.open(ROOT/f"{split}_routes.json.gz","rt").read())

@unittest.skipUnless(HAS_CV,"optional vision dependency: requirements-marker.txt")
class RescueMarkerMotionV168(unittest.TestCase):
    def test_runtime_planar_pose(self):
        from training_public.rescue_marker_motion_report_v168 import estimate_world_xy,OPTICAL_MOUNT,locked_gates
        np.testing.assert_allclose(estimate_world_xy([.2,.3,1.],[2.,3.],0.,OPTICAL_MOUNT),[3.36,2.8],atol=1e-12)
        np.testing.assert_allclose(estimate_world_xy([.2,.3,1.],[2.,3.],np.pi/2,OPTICAL_MOUNT),[2.2,4.36],atol=1e-12)
        self.assertEqual(locked_gates()["full_locked"]["max_rms_px"],.25)
    def test_parity_native_and_dev_pairs(self):
        from training_public.rescue_marker_motion_report_v168 import summarize
        parity=read("parity");self.assertEqual(len(parity),12)
        q=summarize(parity);self.assertEqual(q,json.loads((ROOT/"parity_summary.json").read_text()))
        self.assertEqual(len(q["parity"]),4);self.assertTrue(all(x["all_equal"] for x in q["parity"]))
        dev=read("development");self.assertEqual(len(dev),16)
        for ls in range(16700,16708):
            p=next(r for r in dev if r["layout_seed"]==ls and r["mode"]=="prototype")
            c=next(r for r in dev if r["layout_seed"]==ls and r["mode"]=="observed")
            self.assertEqual(p["trace"],c["trace"]);self.assertEqual(p["physics"],c["physics"])
            self.assertEqual(p["status"],c["status"])
        mount=json.loads((ROOT/"mount_audit.json").read_text())
        self.assertGreater(mount["optical_forward_clearance_to_base_mesh_extent_m"],.02)
        self.assertLess(mount["prototype_mount_body_m"][0],mount["max_visual_mesh_front_body_x_m"])
    def test_locked_test_denominator(self):
        from training_public.rescue_marker_motion_report_v168 import summarize
        data=read("test");q=summarize(data);expected=json.loads((ROOT/"test_summary.json").read_text())
        self.assertEqual(len(data),20);self.assertEqual({x["layout_seed"] for x in data},set(range(16800,16820)))
        self.assertEqual(sum(r["marker"]["target_present"] for r in data),12)
        self.assertEqual(q["native_steps"],expected["native_steps"]);self.assertEqual(q["status"],expected["status"])
        for arm in q["arms"]:
            for key in ("scene_present","scene_absent_false","scene_any_visible","scene_mostly_visible","frame_present","frame_absent_false"):
                self.assertEqual(q["arms"][arm][key],expected["arms"][arm][key])
        for r in data:
            self.assertEqual(r["marker"]["camera_contract"],"optical_mesh_only")
            self.assertEqual(r["native_rgb_renders"],len(r["frames"]))
            self.assertEqual(r["native_segmentation_renders"],2*len(r["frames"]))
            self.assertEqual(r["physics"]["dt_s"],.002)
            self.assertTrue(all(b["tick"]-a["tick"]==5 for a,b in zip(r["frames"],r["frames"][1:])))
    def test_actual_archived_rgb_receipts(self):
        from training_public.rescue_marker_contract import sha
        from training_public.rescue_marker_motion_report_v168 import RuntimeObserver
        count=0
        for split in ("parity","development","test"):
            for r in read(split):
                if not r.get("frames"):continue
                obs=RuntimeObserver(r["marker"].get("camera_mount_body_m",[.22,0.,.06]))
                frames={f["tick"]:f for f in r["frames"]}
                with np.load(ROOT/r["sample_archive"],allow_pickle=False) as z:
                    for tick,rgb,mask,clear in zip(z["ticks"],z["rgb"],z["visible_mask"],z["clear_mask"]):
                        f=frames[int(tick)];count+=1
                        self.assertEqual(sha(rgb),f["rgb_sha"]);self.assertEqual(sha(mask),f["visible_mask_sha"]);self.assertEqual(sha(clear),f["clear_mask_sha"])
                        self.assertEqual(int(mask.sum()),f["visible_pixels"]);self.assertEqual(int(clear.sum()),f["clear_pixels"])
                        result,raw=obs.report(rgb,np.asarray(f["odom_xy_m"]),f["odom_yaw_rad"])
                        for k,a in result.items():
                            old=f["reports"][k];self.assertEqual(a is None,old is None)
                            if a:
                                np.testing.assert_allclose(a["camera_cv_xyz_m"],old["camera_cv_xyz_m"],atol=1e-5,rtol=1e-5)
                                np.testing.assert_allclose(a["estimated_world_xy_m"],old["estimated_world_xy_m"],atol=1e-5,rtol=1e-5)
                        self.assertEqual({k:v["detected_ids"] for k,v in raw.items()},f["detected_ids"])
        self.assertGreater(count,100)
