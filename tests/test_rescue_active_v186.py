# SPDX-License-Identifier: Apache-2.0
"""Independent archive-backed validation of bounded active view mission."""
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from training_public import nav_v01 as old
from training_public.nav_frontier_diagnose_v175 import read
from training_public.rescue_active_v185 import ACTIVE, VisibilityMission, target_hypothesis, candidates, view_choice, VIEW_LIMIT
from training_public.rescue_mission_v186 import DEV, TEST, MODES, locks, summarize
from training_public.rescue_mission_qualified_v186 import locks as qualified_locks, summarize_qualified
from training_public.rescue_task_v182 import CONF, GATE, verified_pair, estimate_world
from training_public.rescue_marker_detector_v164 import Detector
from training_public.rescue_marker_qualify_v173 import gate_accept
from training_public.rescue_marker_contract import sha

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"evidence/rescue_active_v186"
QUAL = ROOT/"evidence/rescue_active_qualified_v186"
DIAG = ROOT/"evidence/rescue_visibility_v184"


def report(station=2):
    return dict(station=station, estimated_world_xy_m=[2.,0.], estimated_xy=[.5,0.],
                range_m=1.3, min_side_px=20., reprojection_rms_px=.2, tick=5, image_sha="abc")


class ViewContract(unittest.TestCase):
    def test_hypothesis(self):
        self.assertIsNone(target_hypothesis([],2))
        self.assertIsNone(target_hypothesis([report(1)],2))
        q=target_hypothesis([report()],2)
        self.assertGreater(q["uncertainty_m"],ACTIVE["base_uncertainty_m"])
        self.assertEqual(q["source_image_sha"],"abc")
        self.assertIsNone(target_hypothesis([report(),dict(report(),estimated_world_xy_m=[3.,0.])],2))

    def test_candidate_guards(self):
        e=np.full(old.grid(np.empty((0,5))).shape,-1.)
        b=np.zeros_like(e,dtype=bool)
        xy=np.array([.5,0.]); scan=np.full(72,4.)
        q=target_hypothesis([report()],2)
        self.assertIsNone(candidates(e,b,scan,xy,0.,q)[0])  # missing finite evidence
        scan[36]=3.0
        g,choices=candidates(e,b,scan,xy,0.,q)
        self.assertIsNotNone(g)
        best=max((c for c in choices if c["eligible"]),key=lambda c:c["score"])
        np.testing.assert_allclose(best["goal"],g)
        self.assertTrue(best["known_free"] and best["grid"] and best["turn_clear"])
        self.assertIsNone(candidates(np.zeros_like(e),b,scan,xy,0.,q)[0]) # unknown no claim
        b[old.cell(xy)]=True
        self.assertIsNone(candidates(e,b,scan,xy,0.,q)[0])

    def test_orientation(self):
        xy=np.zeros(2)
        self.assertEqual(view_choice(xy,0.,[2.,0.])[0],0)
        self.assertEqual(view_choice(xy,0.,[1.,2.])[0],1)
        self.assertEqual(view_choice(xy,0.,[1.,-2.])[0],2)
        self.assertFalse(view_choice(xy,0.,[-1.,0.])[2])
        self.assertLess(VIEW_LIMIT,np.pi/3)

    def test_lock(self):
        lock=json.loads((DATA/"lock.json").read_text())
        self.assertEqual(lock,json.loads(json.dumps(locks())))
        self.assertFalse(set(DEV)&set(TEST))
        self.assertEqual(CONF["total_s"],65.)
        self.assertEqual(ACTIVE["max_observations"],18)
        self.assertEqual(json.loads((QUAL/"lock.json").read_text()),json.loads(json.dumps(qualified_locks(DATA))))

    def test_static_counterfactual(self):
        rows=read(DIAG/"rows.json.gz");summary=json.loads((DIAG/"summary.json").read_text())
        self.assertEqual(len(rows),summary["old_rows"])
        self.assertEqual(sum(len(r["frames"]) for r in rows),summary["true_archived_frames"])
        source_dirs={"dev":"rescue_mission_v183","old_test":"rescue_mission_v183","old_align":"rescue_mission_align_v183"}
        for row in rows:
            source=ROOT/"evidence"/source_dirs[row["label"]]/row["source_path"]
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),row["source_archive_sha256"])
            with np.load(source,allow_pickle=False) as old:
                for f in row["frames"]:
                    i=f["archive_index"]
                    self.assertEqual(sha(old["rgb"][i]),f["archive_rgb_sha"])
                    self.assertEqual(sha(old["mask"][i]),f["archive_mask_sha"])
            self.assertEqual(row["native_steps"],0)
            fn=DIAG/row["output_archive"]
            self.assertEqual(hashlib.sha256(fn.read_bytes()).hexdigest(),row["output_archive_sha256"])
            with np.load(fn,allow_pickle=False) as z:
                mask=z["masks"]
                self.assertEqual(mask.shape,(len(row["frames"]),3,2,240,320))
                for i,f in enumerate(row["frames"]):
                    for j,rec in enumerate(f["alternatives"]):
                        self.assertEqual(sha(mask[i,j,0]),rec["replay_mask_sha"])
                        self.assertEqual(sha(mask[i,j,1]),rec["clear_mask_sha"])
                        self.assertEqual(int(mask[i,j,0].sum()),rec["replay_mask_pixels"])
                        self.assertEqual(int(mask[i,j,1].sum()),rec["clear_mask_pixels"])

    def test_development_a(self):
        rows=read(DATA/"development_rows.json.gz")
        self.check_rows(DATA,rows,DEV,MODES)
        self.assertEqual(summarize(rows),json.loads((DATA/"development_summary.json").read_text()))

    def test_development_b(self):
        rows=read(QUAL/"development_rows.json.gz")
        base=read(DATA/"development_rows.json.gz")
        self.check_rows(QUAL,rows,DEV,("active",))
        reused=[r for r in base if r["mode"]=="baseline"]
        q=summarize_qualified(reused+rows)
        q.update(primary_new_attempts=len(rows),reused_a_development_baselines=len(reused))
        self.assertEqual(q,json.loads((QUAL/"development_summary.json").read_text()))
        for r in rows:
            original=next(x for x in base if x["seed"]==r["seed"] and x["mode"]==("baseline" if r["active_survey_abstained"] else "active"))
            # Admission-only revision must be physically identical to the
            # expected previous control for every matched development seed.
            self.assertEqual(r["trace"],original["trace"])
            self.assertEqual(r["native_steps"],original["native_steps"])
            self.assertEqual(r["report_correct"],original["report_correct"])
            self.assertEqual(r["returned"],original["returned"])

    def test_test(self):
        rows=read(QUAL/"test_rows.json.gz")
        self.check_rows(QUAL,rows,TEST,MODES)
        q=summarize_qualified(rows);q.update(primary_new_attempts=len(rows),reused_a_development_baselines=0)
        self.assertEqual(q,json.loads((QUAL/"test_summary.json").read_text()))

    def check_rows(self,data,rows,seeds,modes):
        self.assertEqual({(r["seed"],r["mode"]) for r in rows},{(s,m) for s in seeds for m in modes})
        self.assertEqual(len(rows),len(modes)*len(seeds))
        det=Detector()
        for r in rows:
            self.assertEqual(r["reset_count"],1);self.assertEqual(r["native_steps"],r["controls_20ms"]*10)
            self.assertAlmostEqual(r["duration_s"],r["native_steps"]*.002,places=6)
            self.assertLessEqual(r["duration_s"],CONF["total_s"])
            self.assertEqual(len(r["frames"]),r["rgb_renders"]);self.assertEqual(r["rgb_renders"],r["segmentation_renders"])
            self.assertLessEqual(r["rgb_renders"],ACTIVE["max_observations"])
            self.assertEqual(len({f["tick"] for f in r["frames"]}),len(r["frames"]))
            self.assertTrue(all(f["tick"]%5==0 for f in r["frames"]))
            self.assertEqual(sum(x["command"][0]>0 for x in r["control_trace"]),len(r["guard_receipts"]))
            fn=data/r["archive"]
            self.assertEqual(hashlib.sha256(fn.read_bytes()).hexdigest(),r["archive_sha256"])
            with np.load(fn,allow_pickle=False) as z:
                roots=z["roots"];np.testing.assert_array_equal(roots[:,0],np.arange(len(roots)))
                self.assertTrue(np.isfinite(roots).all());self.assertEqual(len(z["rgb"]),len(r["frames"]))
                for frame,rgb,mask in zip(r["frames"],z["rgb"],z["mask"]):
                    self.assertEqual(sha(rgb),frame["rgb_sha"]);self.assertEqual(sha(mask),frame["mask_sha"])
                    self.assertEqual(int(mask.sum()),frame["board_pixels"])
                    q=det.detect(rgb,"full");self.assertEqual(gate_accept(q,GATE),frame["report"] is not None)
                    if frame["report"]:
                        rep=frame["report"]
                        np.testing.assert_allclose(q["pose"]["tvec_cv_m"],rep["camera_cv_xyz_m"],atol=1e-6)
                        np.testing.assert_allclose(estimate_world(rep,rep["estimated_xy"],rep["estimated_yaw"],rep["view"]),rep["estimated_world_xy_m"],atol=1e-9)
                for trans in r["transitions"]:
                    np.testing.assert_allclose(roots[trans["tick"]*5,1:3],trans["actual_xy"],atol=1e-10)
            self.assertLessEqual(len(r["active_decisions"]),1)
            if r.get("active_survey_abstained"):
                self.assertEqual(r["active_decisions"],[])
                self.assertIsNone(r["active_extra_station"])
            if r["mode"]=="baseline":
                self.assertEqual(r["active_decisions"],[])
                self.assertIsNone(r["active_extra_station"])
            for dec in r["active_decisions"]:
                src=next(f for f in r["frames"] if f["rgb_sha"]==dec["hypothesis"]["source_image_sha"])
                self.assertIsNotNone(src["report"]);self.assertLessEqual(src["tick"],dec["tick"])
                self.assertGreaterEqual(ACTIVE["max_observations"]-dec["capture_count"],ACTIVE["min_remaining_images"])
                shape=dec["map_shape"]
                b=np.unpackbits(np.frombuffer(bytes.fromhex(dec["blocked_hex"]),dtype=np.uint8))[:np.prod(shape)].reshape(shape).astype(bool)
                new,records=candidates(np.array(dec["evidence"]),b,np.array(dec["scan"]),np.array(dec["estimated_xy"]),dec["estimated_yaw"],dec["hypothesis"])
                self.assertEqual(len(records),len(dec["choices"]))
                if new is None:self.assertIsNone(dec["selected"])
                else:np.testing.assert_allclose(new,dec["selected"],atol=1e-10)
            if r["report"]:
                a,b=r["report"]["evidence"];self.assertTrue(verified_pair(a,b))
                if r["strict_positive"]:self.assertTrue(r["actual_position_pair"] and r["returned"])


if __name__=="__main__":unittest.main()
