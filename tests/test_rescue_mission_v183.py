# SPDX-License-Identifier: Apache-2.0
"""Archive-backed mission, protocol, independent sensor and physical-state checks."""
import hashlib,json,math,unittest
from pathlib import Path
import numpy as np
from training_public.nav_frontier_diagnose_v175 import read
from training_public.rescue_mission_v183 import PARITY,DEV,TEST,summary
from training_public.rescue_task_v182 import CONF,GATE,GATE_SHA,verified_pair,estimate_world
from training_public.rescue_marker_detector_v164 import Detector
from training_public.rescue_marker_qualify_v173 import gate_accept
from training_public.rescue_marker_contract import sha
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"evidence/rescue_mission_v183"

class MissionV183(unittest.TestCase):
    def test_protocol_and_prior_gate_unchanged(self):
        q=json.loads((DATA/"protocol_lock.json").read_text())
        self.assertEqual(q["config"],CONF);self.assertEqual(q["gate"],GATE);self.assertEqual(q["v174_gate_sha"],GATE_SHA)
        self.assertEqual(q["parity"],list(PARITY));self.assertEqual(q["development"],list(DEV));self.assertEqual(q["test"],list(TEST))
        self.assertFalse(set(PARITY)&set(DEV));self.assertFalse(set(TEST)&set(DEV));self.assertFalse(set(TEST)&set(PARITY))
        for p,h in q["source_sha256"].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),h)
    def test_original_runtime_parity(self):
        a=json.loads((DATA/"parity.json").read_text());self.assertEqual(len(a),4)
        for r in a:
            self.assertTrue(r["exact"]);self.assertEqual(r["legacy_trace"],r["persistent"]["trace"])
            self.assertEqual(r["legacy_physics"]["native_steps"],r["persistent"]["native_steps"])
            self.assertEqual(r["persistent"]["reset_count"],1)
    def test_non_independent_or_inconsistent_evidence_rejected(self):
        a=dict(station=1,image_sha="a",tick=5,instrumented_marker_id=7,estimated_xy=[0.,0.],estimated_world_xy_m=[2.,0.])
        b=dict(a,station=2,image_sha="b",tick=10,estimated_xy=[.5,0.],estimated_world_xy_m=[2.04,.01])
        self.assertTrue(verified_pair(a,b))
        for update in (dict(station=1),dict(image_sha="a"),dict(tick=5),dict(estimated_xy=[.1,0.]),dict(estimated_world_xy_m=[2.3,0.]),dict(instrumented_marker_id=23)):
            self.assertFalse(verified_pair(a,dict(b,**update)))
    def test_development(self):self.check_split("development",DEV)
    def test_heldout(self):self.check_split("test",TEST)
    def check_split(self,split,seeds):
        rows=read(DATA/f"{split}_rows.json.gz");self.assertEqual(len(rows),2*len(seeds))
        self.assertEqual({r["seed"] for r in rows},set(seeds))
        det=Detector()
        for r in rows:
            self.assertEqual(r["reset_count"],1);self.assertEqual(r["native_steps"],r["controls_20ms"]*10)
            self.assertAlmostEqual(r["duration_s"],r["native_steps"]*.002,places=6)
            self.assertEqual(len(r["frames"]),r["rgb_renders"]);self.assertEqual(r["rgb_renders"],r["segmentation_renders"])
            self.assertLessEqual(r["rgb_renders"],18)
            self.assertEqual(len({x["tick"] for x in r["frames"]}),len(r["frames"]))
            self.assertTrue(all(x["tick"]%5==0 for x in r["frames"]))
            self.assertEqual(sum(x["command"][0]>0 for x in r["control_trace"]),len(r["guard_receipts"]))
            p=DATA/r["archive"];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),r["archive_sha256"])
            with np.load(p,allow_pickle=False) as z:
                roots=z["roots"];np.testing.assert_array_equal(roots[:,0],np.arange(len(roots)))
                self.assertIn(len(roots),[r["controls_20ms"],r["controls_20ms"]+1]);self.assertTrue(np.isfinite(roots).all())
                self.assertEqual(len(z["rgb"]),len(r["frames"]));self.assertEqual(len(z["mask"]),len(r["frames"]))
                for f,rgb,mask in zip(r["frames"],z["rgb"],z["mask"]):
                    self.assertEqual(sha(rgb),f["rgb_sha"]);self.assertEqual(sha(mask),f["mask_sha"])
                    self.assertEqual(int(mask.sum()),f["board_pixels"])
                    q=det.detect(rgb,"full");self.assertEqual(q["detected_ids"],f["detected_ids"])
                    self.assertEqual(gate_accept(q,GATE),f["report"] is not None)
                    if f["report"]:
                        rep=f["report"]
                        np.testing.assert_allclose(q["pose"]["tvec_cv_m"],rep["camera_cv_xyz_m"],atol=1e-6)
                        xy=estimate_world(rep,rep["estimated_xy"],rep["estimated_yaw"],rep["view"])
                        np.testing.assert_allclose(xy,rep["estimated_world_xy_m"],atol=1e-9)
                for e in r["transitions"]:
                    self.assertAlmostEqual(e["sim_time_s"],e["tick"]*.1,places=6)
                    np.testing.assert_allclose(roots[e["tick"]*5,1:3],e["actual_xy"],atol=1e-10)
                for e in r["actual_arrivals"]:
                    self.assertEqual(e["qualified"],e["actual_distance_m"]<=CONF["physical_arrival_m"])
                if r["safe"]:self.assertTrue(all(e["grid"] and e["live"] for e in r["guard_receipts"]))
            if r["report"]:
                a,b=r["report"]["evidence"];self.assertTrue(verified_pair(a,b))
                expected=(np.asarray(a["estimated_world_xy_m"])+b["estimated_world_xy_m"])/2
                np.testing.assert_allclose(r["report"]["position_xy_m"],expected,atol=1e-10)
                if r["meta"]["target_present"]:
                    self.assertAlmostEqual(r["report_error_m"],np.linalg.norm(expected-np.asarray(r["meta"]["true_face_world"])[:2]),places=9)
            if r["strict_positive"]:self.assertTrue(r["report_correct"] and r["returned"] and r["actual_position_pair"])
        q=summary(rows);arch=json.loads((DATA/f"{split}_summary.json").read_text())
        for k in ("strict_gain","strict_loss","correct_gain","correct_loss","new_unsafe"):self.assertEqual(q[k],arch[k])
        for mode in q["arms"]:
            for k,v in q["arms"][mode].items():
                if isinstance(v,float):self.assertAlmostEqual(v,arch["arms"][mode][k],places=9)
                else:self.assertEqual(v,arch["arms"][mode][k])
if __name__=="__main__":unittest.main()
