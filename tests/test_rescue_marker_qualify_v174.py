# SPDX-License-Identifier: Apache-2.0
"""Causal selected-view and actual RGB pose-receipt qualification checks."""
import copy,gzip,hashlib,importlib.util,json,shutil,tempfile,unittest
from pathlib import Path
import numpy as np
HAS_CV=importlib.util.find_spec("cv2") is not None
ROOT=Path(__file__).resolve().parents[1];PATH=ROOT/"evidence/rescue_marker_qualify_v174"

def read(name):return json.loads(gzip.open(PATH/name,"rt").read())

@unittest.skipUnless(HAS_CV,"optional marker vision dependency")
class RescueMarkerQualifyV174(unittest.TestCase):
    def test_causal_view_selection(self):
        from training_public.rescue_marker_qualify_v173 import choose_frames,gate_accept,BASELINE,RAW
        from training_public.rescue_marker_pan_report_v171 import DIRECTIONS
        def det(rms=None):
            return dict(target_count=int(rms is not None),pose=None if rms is None else dict(min_side_px=20.,border_margin_px=5.,reprojection_rms_px=rms))
        row={"frames":[dict(tick=t,view=v,raw_detection=det(.40) if (t,v)==(0,"front") else det(),rgb_sha=f"{t}-{v}") for t in range(0,25,5) for v in DIRECTIONS]}
        self.assertFalse(gate_accept(det(.4),BASELINE));self.assertTrue(gate_accept(det(.4),RAW))
        s=choose_frames(row,"revisit",BASELINE);self.assertEqual([f["view"] for f,_ in s],["front","front","right","front","left"])
        self.assertEqual(s[1][1],"prior_raw_rejected_revisit")
        q=copy.deepcopy(row)
        # Mutate only a frame never selected by this schedule and all evaluator labels.
        q["frames"][1]["raw_detection"]=det(.1)
        for x in q["frames"]:x.update(raw_error={"arbitrary":True},visibility={"actual_qualified":False},evaluator_camera_pos_m=[100,100,100])
        self.assertEqual([(f["tick"],f["view"],why) for f,why in s],[(f["tick"],f["view"],why) for f,why in choose_frames(q,"revisit",BASELINE)])
        self.assertEqual(len(s),len(choose_frames(row,"cyclic",BASELINE)))
    def test_prespecified_source_and_lock(self):
        from training_public.rescue_marker_qualify_v173 import cal
        q=json.loads((PATH/"preregistered_protocol.json").read_text());lock=json.loads((PATH/"locked_candidate.json").read_text())
        for name,sha in q["source_sha256"].items():self.assertEqual(hashlib.sha256((ROOT/"training_public"/name).read_bytes()).hexdigest(),sha)
        for name,sha in lock["calibration_input_sha256"].items():self.assertEqual(hashlib.sha256((PATH/name).read_bytes()).hexdigest(),sha)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for name in lock["calibration_input_sha256"]:shutil.copyfile(PATH/name,p/name)
            new=cal(p)
            for k in ("gate","eligible","eligible_count","grid_count","selected_grid_index","selected_scheduler","cal_dynamic_seeds","cal_static_seeds"):
                self.assertEqual(new[k],lock[k])
    def test_independent_metrics_and_budget(self):
        from training_public.rescue_marker_qualify_v173 import evaluate,metrics,gate_accept,BASELINE
        lock=json.loads((PATH/"locked_candidate.json").read_text())
        for split in ("cal","test"):
            d=read(f"{split}_dynamic.json.gz");s=read(f"{split}_static.json.gz")
            self.assertEqual(len(d),20);self.assertEqual(len(s),36)
            self.assertEqual(sum(r["marker"]["target_present"] for r in d),12)
            self.assertEqual(sum(r["marker"]["target_present"] for r in s),12)
            if split=="test":
                self.assertFalse(set(r["layout_seed"] for r in d)&set(lock["cal_dynamic_seeds"]))
                self.assertFalse(set(r["layout_seed"] for r in s)&set(lock["cal_static_seeds"]))
            q=evaluate(PATH,split,lock);expect=json.loads((PATH/f"{split}_summary.json").read_text())
            for field in ("native_steps","numeric_valid","dynamic_rgb_renders","static_rgb_renders","qualification_fail","selected_gain","selected_loss"):
                self.assertEqual(q[field],expect[field])
            for gate in ("baseline","candidate","raw"):
                a=q["arms"][gate+"_cyclic"];b=q["arms"][gate+"_revisit"];c=q["arms"][gate+"_all"]
                self.assertEqual(a["captured_frames"],b["captured_frames"]);self.assertEqual(c["captured_frames"],3*a["captured_frames"])
                for sched in ("front","cyclic","revisit","all"):
                    x=q["arms"][gate+"_"+sched];y=expect["arms"][gate+"_"+sched]
                    for k in ("report_present","report_absent","actual_qualified_present","joint_report_goal","revisits"):
                        self.assertEqual(x[k],y[k])
            for r in d+s:
                for f in r["frames"]:
                    self.assertEqual(gate_accept(f["raw_detection"],BASELINE),f["report"] is not None)
    def test_actual_static_board_stress_and_hashes(self):
        from training_public.rescue_marker_contract import sha
        from training_public.rescue_marker_pan_report_v171 import PanRuntime
        from training_public.rescue_marker_qualify_v173 import gate_accept,BASELINE
        rt=PanRuntime();seen=0
        for split in ("cal","test"):
            rows=read(f"{split}_static.json.gz");neg=[x for x in rows if not x["marker"]["target_present"]]
            self.assertEqual(len(neg),24)
            self.assertTrue(all(any(f["board_visibility"]["actual_qualified"] for f in r["frames"]) for r in neg))
            with np.load(PATH/f"{split}_static_images.npz",allow_pickle=False) as z:
                for i,r in enumerate(rows):
                    self.assertEqual(int(z["seeds"][i]),r["layout_seed"])
                    for j,f in enumerate(r["frames"]):
                        rgb,vis,clear=z["rgb"][i,j],z["visible_mask"][i,j],z["clear_mask"][i,j];seen+=1
                        self.assertEqual((sha(rgb),sha(vis),sha(clear)),(f["rgb_sha"],f["visible_mask_sha"],f["clear_mask_sha"]))
                        self.assertEqual((int(vis.sum()),int(clear.sum())),(f["visible_pixels"],f["clear_pixels"]))
                        a,det=rt.report(rgb,np.asarray(f["odom_xy_m"]),f["odom_yaw_rad"],f["view"])
                        self.assertEqual(det["detected_ids"],f["raw_detection"]["detected_ids"])
                        self.assertEqual(a is None,f["report"] is None)
                        self.assertEqual(det["pose"] is None,f["raw_detection"]["pose"] is None)
                        if det["pose"] is not None:
                            np.testing.assert_allclose(det["pose"]["tvec_cv_m"],f["raw_detection"]["pose"]["tvec_cv_m"],atol=1e-5,rtol=1e-5)
                        if not r["marker"]["target_present"]:self.assertIsNone(f["raw_error"])
        self.assertEqual(seen,216)
    def test_actual_dynamic_sample_hashes(self):
        from training_public.rescue_marker_contract import sha
        from training_public.rescue_marker_pan_report_v171 import PanRuntime
        rt=PanRuntime();n=0
        for split in ("cal","test"):
            for r in read(f"{split}_dynamic.json.gz"):
                f={(x["tick"],x["view"]):x for x in r["frames"]}
                with np.load(PATH/r["sample_archive"],allow_pickle=False) as z:
                    for tick,view,rgb,vis,clear in zip(z["ticks"],z["views"],z["rgb"],z["visible_mask"],z["clear_mask"]):
                        old=f[int(tick),str(view)];n+=1
                        self.assertEqual((sha(rgb),sha(vis),sha(clear)),(old["rgb_sha"],old["visible_mask_sha"],old["clear_mask_sha"]))
                        a,det=rt.report(rgb,np.asarray(old["odom_xy_m"]),old["odom_yaw_rad"],old["view"])
                        self.assertEqual(det["detected_ids"],old["raw_detection"]["detected_ids"]);self.assertEqual(a is None,old["report"] is None)
                        if det["pose"] is not None:
                            self.assertIsNotNone(old["raw_detection"]["pose"])
                            np.testing.assert_allclose(det["pose"]["tvec_cv_m"],old["raw_detection"]["pose"]["tvec_cv_m"],atol=1e-5,rtol=1e-5)
        self.assertGreater(n,100)
