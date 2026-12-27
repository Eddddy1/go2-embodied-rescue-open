# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import os
import unittest
from pathlib import Path
import numpy as np

HAS_CV=importlib.util.find_spec("cv2") is not None
ROOT=Path(__file__).resolve().parents[1]/"evidence/rescue_marker_v165"

@unittest.skipUnless(HAS_CV,"optional vision dependency: requirements-marker.txt")
class RescueMarkerV165(unittest.TestCase):
    def test_splits_native_receipts_and_labels(self):
        from training_public.rescue_marker_contract import sha
        seen=set();nr=ns=0
        for split,count in (("development",12),("calibration",24),("test",48),("negative_stress",8)):
            rec=json.loads((ROOT/f"{split}_scene_receipts.json").read_text())
            self.assertEqual(len(rec["scenes"]),count);self.assertEqual(rec["frames"],3*count)
            self.assertEqual(rec["native_rgb_renders"],3*count)
            self.assertEqual(rec["native_segmentation_renders"],6*count);self.assertEqual(rec["dynamics_steps"],0)
            nr+=rec["native_rgb_renders"];ns+=rec["native_segmentation_renders"]
            for s in rec["scenes"]:
                self.assertNotIn(s["seed"],seen);seen.add(s["seed"])
                with np.load(ROOT/s["shard"],allow_pickle=False) as z:
                    i=s["shard_index"];self.assertEqual(int(z["seeds"][i]),s["seed"])
                    for r in s["frames"]:
                        k=r["frame"];self.assertEqual(sha(z["rgb"][i,k]),r["rgb_sha"])
                        self.assertEqual(sha(z["visible_mask"][i,k]),r["mask_sha"])
                        self.assertEqual(sha(z["clear_mask"][i,k]),r["clear_sha"])
                        self.assertEqual(int(z["visible_mask"][i,k].sum()),r["visible_pixels"])
                        if not s["target_present"]:self.assertIsNone(r["truth_cv_m"]);self.assertEqual(r["visible_pixels"],0)
        self.assertEqual((len(seen),nr,ns),(92,276,552))
    def test_actual_calibration_lock_and_test_scene_metrics(self):
        from training_public.rescue_marker_report_v165 import summary
        q=summary(ROOT);self.assertEqual(q,json.loads((ROOT/"summary.json").read_text()))
        self.assertEqual(q["locked_gate_sha256"],"87380590b8d3e5718a8cae87e20ac15108dffb411d5989513d29bf17f09ddd34")
        self.assertEqual((q["full_vs_contract64_paired_gain"],q["full_vs_contract64_paired_loss"]),(17,0))
        self.assertEqual(q["two_view_report_losses"],5);self.assertEqual(q["combined_absent_stress"]["n"],24)
        self.assertEqual(q["combined_absent_stress"]["false_reports"],0)
        self.assertGreater(q["combined_absent_stress"]["wilson95"][1],.1)
        m=json.loads((ROOT/"test_metrics.json").read_text())
        f=m["full"]["selected_single"];c=m["contract64"]["selected_single"]
        self.assertEqual((f["scene_present"]["positive"],f["scene_present"]["count"]),(24,32))
        self.assertEqual((f["scene_mostly_visible"]["positive"],f["scene_mostly_visible"]["count"]),(24,24))
        self.assertEqual(f["per_family"]["occluded"]["positive"],0)
        self.assertEqual(c["scene_present"]["positive"],7)
        self.assertLess(f["errors"]["position_error_m"]["p95"],.06)
    def test_recompute_rgb_detector_and_lock(self):
        from training_public.rescue_marker_detector_v164 import load_and_detect,calibrate,metrics
        lock=json.loads((ROOT/"locked_gate.json").read_text())["resolutions"]
        for s in ("calibration","test","negative_stress"):
            rows=load_and_detect(ROOT,s)
            old=json.loads((ROOT/f"{s}_detections.json").read_text())
            self.assertEqual(len(rows),len(old))
            for r,b in zip(rows,old):
                self.assertEqual((r["seed"],r["frame"]),(b["seed"],b["frame"]))
                for res in lock:
                    self.assertEqual(r["detections"][res]["detected_ids"],b["detections"][res]["detected_ids"])
                    if r["detections"][res]["pose"] is not None:
                        np.testing.assert_allclose(r["detections"][res]["pose"]["tvec_cv_m"],b["detections"][res]["pose"]["tvec_cv_m"],rtol=1e-5,atol=1e-5)
            for res,l in lock.items():
                if s=="calibration":
                    self.assertEqual(calibrate(rows,res)["selected_gate"],l["selected_gate"])
                a=metrics(rows,res,l["selected_gate"])
                expected=json.loads((ROOT/f"{s}_metrics.json").read_text())[res]["selected_single"]
                for k in ("scene_present","scene_absent_false","scene_mostly_visible","frame_present"):
                    self.assertEqual(a[k],expected[k])
    def test_relative_report_without_truth_input(self):
        from training_public.rescue_marker_detector_v164 import Detector
        from training_public.rescue_marker_report_v165 import relative_report
        from training_public.rescue_marker_contract import intrinsics
        self.assertEqual(intrinsics(64,64)[0,2],31.5)
        self.assertEqual(intrinsics(64,64)[1,2],31.5)
        rec=json.loads((ROOT/"test_scene_receipts.json").read_text())
        lock=json.loads((ROOT/"locked_gate.json").read_text())["resolutions"]["full"]["selected_gate"]
        for family,want in (("near",True),("distractor",False)):
            s=next(r for r in rec["scenes"] if r["family"]==family)
            with np.load(ROOT/s["shard"],allow_pickle=False) as z:im=z["rgb"][s["shard_index"],0]
            out=relative_report(Detector().detect(im),lock)
            self.assertEqual(out is not None,want)
            if out:self.assertEqual(out["instrumented_marker_id"],7);self.assertNotIn("world_xyz",out)
    @unittest.skipUnless(os.environ.get("GO2_MARKER_NATIVE_RENDER")=="1","optional EGL native rendering smoke")
    def test_native_render_independent(self):
        from training_public.rescue_marker_v163 import render_scene
        from training_public.rescue_marker_detector_v164 import Detector,evaluate_pose
        meta,rgb,mask,clear=render_scene(16300,"near")
        self.assertEqual(rgb.shape,(3,240,320,3))
        self.assertGreater(int(mask[0].sum()),100)
        det=Detector().detect(rgb[0])
        self.assertEqual(det["target_count"],1)
        self.assertLess(evaluate_pose(det,meta["frames"][0]["truth_cv_m"])["position_error_m"],.15)
