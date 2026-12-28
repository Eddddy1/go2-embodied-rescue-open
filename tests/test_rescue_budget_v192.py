# SPDX-License-Identifier: Apache-2.0
"""Native archive and protocol verification for OOD marker budget experiments."""
import hashlib,json,unittest
from pathlib import Path
import numpy as np

from training_public.nav_frontier_diagnose_v175 import read
from training_public.rescue_fixture_ood_v190 import case,observed_pose,OOD_DIAG,OOD_TEST,NOMINAL_TEST,STRATA
from training_public.rescue_mission_ood_v190 import locks as lock190,summarize
from training_public.rescue_mission_budget_v192 import locks as lock192,summary_rows
from training_public.rescue_budget_report_v192 import account
from training_public.rescue_active_v185 import ACTIVE
from training_public.rescue_task_v182 import CONF,GATE,estimate_world,verified_pair
from training_public.rescue_marker_detector_v164 import Detector
from training_public.rescue_marker_qualify_v173 import gate_accept
from training_public.rescue_marker_contract import sha

ROOT=Path(__file__).resolve().parents[1]/"evidence"
D=ROOT/"rescue_ood_v190";C=ROOT/"rescue_budget_v192";A=ROOT/"rescue_ood_audit_v190"


class BudgetV192(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(json.loads((D/"lock.json").read_text()),json.loads(json.dumps(lock190())))
        self.assertEqual(json.loads((C/"lock.json").read_text()),json.loads(json.dumps(lock192(D))))
        self.assertFalse(set(OOD_DIAG)&set(OOD_TEST));self.assertFalse(set(OOD_DIAG)&set(NOMINAL_TEST));self.assertFalse(set(OOD_TEST)&set(NOMINAL_TEST))
        for seeds,g in ((OOD_DIAG,"ood_diagnosis"),(OOD_TEST,"ood_test")):
            factors=[case(s,g) for s in seeds]
            for k in STRATA:
                q=[r for r in factors if r["stratum"]==k]
                self.assertEqual(len(q),2);self.assertEqual({r["synthetic_odom_drift"] for r in q},{True,False})
        self.assertEqual(CONF["total_s"],65.);self.assertEqual(ACTIVE["max_observations"],18)

    def test_diagnosis(self):
        rows=read(D/"diagnosis_rows.json.gz")
        self.check_rows(D,rows,[(s,"ood_diagnosis",m) for s in OOD_DIAG for m in ("early","frozen")])
        self.assertEqual(summarize(rows,"early","frozen"),json.loads((D/"diagnosis_summary.json").read_text()))

    def test_development(self):
        rows=read(C/"development_rows.json.gz");ref=[r for r in read(D/"diagnosis_rows.json.gz") if r["mode"]=="frozen"]
        self.check_rows(C,rows,[(s,"ood_diagnosis","candidate") for s in OOD_DIAG])
        q=summary_rows(ref+rows,"frozen","candidate");q.update(primary_new_attempts=len(rows),reused_development_frozen=len(ref))
        self.assertEqual(q,json.loads((C/"development_summary.json").read_text()))

    def test_independent(self):
        rows=read(C/"test_rows.json.gz")
        self.check_rows(C,rows,[(s,g,m) for g,seeds in (("ood_test",OOD_TEST),("nominal_retention",NOMINAL_TEST)) for s in seeds for m in ("frozen","candidate")])
        q={g:summary_rows([r for r in rows if r["group"]==g],"frozen","candidate") for g in ("ood_test","nominal_retention")}
        q.update(primary_new_attempts=len(rows),reused_development_frozen=0)
        self.assertEqual(q,json.loads((C/"test_summary.json").read_text()))

    def test_static(self):
        rows=read(A/"static_audit.json.gz");summary=json.loads((A/"summary.json").read_text())
        self.assertEqual(len(rows),summary["static_failures"])
        self.assertEqual(sum(r["new_rgb"] for r in rows),summary["static_rgb"])
        for r in rows:
            self.assertEqual(r["native_steps"],0)
            fn=A/r["archive"];self.assertEqual(hashlib.sha256(fn.read_bytes()).hexdigest(),r["archive_sha256"])
            source=D/r["source_archive"];self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),r["source_archive_sha256"])
            with np.load(fn,allow_pickle=False) as z:
                mask=z["masks"]
                self.assertEqual(mask.shape,(len(r["frames"]),3,2,240,320))
                for i,f in enumerate(r["frames"]):
                    for j,v in enumerate(f["views"]):
                        self.assertEqual(sha(mask[i,j,0]),v["actual_mask_sha"])
                        self.assertEqual(sha(mask[i,j,1]),v["hidden_mask_sha"])
                        self.assertEqual(int(mask[i,j,0].sum()),v["actual_pixels"])
                        self.assertEqual(int(mask[i,j,1].sum()),v["hidden_panel_pixels"])

    def test_omissions(self):
        accounting,om=account(ROOT)
        saved=json.loads((C/"accounting.json").read_text())
        for k,v in accounting.items():self.assertEqual(saved[k],v)
        self.assertEqual(om,json.loads((C/"omission_audit.json").read_text()))
        self.assertTrue(all(not f["candidate_rendered"] for f in om["rows"]))
        self.assertEqual(sum(v["deferred"] for v in om["counts"].values()),len(om["rows"]))

    def check_rows(self,data,rows,expected):
        self.assertEqual(len(rows),len(expected))
        self.assertEqual({(r["seed"],r["group"],r["mode"]) for r in rows},set(expected))
        det=Detector()
        for r in rows:
            self.assertEqual(r["fixture"],case(r["seed"],r["group"]))
            self.assertEqual(r["reset_count"],1);self.assertEqual(r["native_steps"],r["controls_20ms"]*10)
            self.assertAlmostEqual(r["duration_s"],r["native_steps"]*.002,places=6)
            self.assertLessEqual(r["duration_s"],CONF["total_s"])
            self.assertEqual(r["rgb_renders"],len(r["frames"]));self.assertEqual(r["rgb_renders"],r["segmentation_renders"])
            self.assertLessEqual(r["rgb_renders"],ACTIVE["max_observations"])
            ticks={f["tick"] for f in r["frames"]}
            self.assertEqual(len(ticks),len(r["frames"]));self.assertTrue(all(t%5==0 for t in ticks))
            self.assertEqual(sum(x["command"][0]>0 for x in r["control_trace"]),len(r["guard_receipts"]))
            runtime={x["tick"]:x for x in r["runtime_pose_trace"]}
            for x in r["control_trace"]:
                y=runtime[x["tick"]];xy,yaw=observed_pose(r["fixture"],x["tick"],np.array(x["estimated_xy"]),x["estimated_yaw"])
                np.testing.assert_allclose(xy,y["observed_xy"],atol=1e-12);self.assertAlmostEqual(yaw,y["observed_yaw"],places=12)
            fn=data/r["archive"];self.assertEqual(hashlib.sha256(fn.read_bytes()).hexdigest(),r["archive_sha256"])
            with np.load(fn,allow_pickle=False) as z:
                roots=z["roots"];self.assertTrue(np.isfinite(roots).all())
                np.testing.assert_array_equal(roots[:,0],np.arange(len(roots)))
                for f,img,mask in zip(r["frames"],z["rgb"],z["mask"]):
                    self.assertEqual(sha(img),f["rgb_sha"]);self.assertEqual(sha(mask),f["mask_sha"])
                    self.assertEqual(int(mask.sum()),f["board_pixels"])
                    q=det.detect(img,"full");self.assertEqual(bool(gate_accept(q,GATE)),f["report"] is not None)
                    if f["report"]:
                        rep=f["report"];pose=runtime[f["tick"]]
                        np.testing.assert_allclose(rep["estimated_xy"],pose["observed_xy"],atol=1e-12)
                        self.assertAlmostEqual(rep["estimated_yaw"],pose["observed_yaw"],places=12)
                        np.testing.assert_allclose(q["pose"]["tvec_cv_m"],rep["camera_cv_xyz_m"],atol=1e-6)
                        np.testing.assert_allclose(estimate_world(rep,rep["estimated_xy"],rep["estimated_yaw"],rep["view"]),rep["estimated_world_xy_m"],atol=1e-9)
                for e in r["transitions"]:np.testing.assert_allclose(roots[e["tick"]*5,1:3],e["actual_xy"],atol=1e-10)
            for e in r["transitions"]:
                event=e["event"];t=e["tick"]
                if event["kind"]=="budget_render_deferred":
                    self.assertEqual(r["mode"],"candidate");self.assertNotIn(t,ticks)
                    self.assertLess(event["station"],2)
                    self.assertFalse(any(f["report"] and f["tick"]<t for f in r["frames"]))
                    self.assertEqual(sum(f["tick"]<t for f in r["frames"]),event["capture_count"])
                    ctrl=next(x for x in r["control_trace"] if x["tick"]==t)
                    np.testing.assert_array_equal(ctrl["command"],np.zeros(3))
                if event["kind"]=="budget_final_expiry_handoff":
                    self.assertEqual(r["mode"],"candidate")
                    self.assertGreaterEqual(ACTIVE["max_observations"]-event["capture_count"],ACTIVE["min_remaining_images"])
                    self.assertTrue(any(x["event"]["kind"]=="scan_finished" and x["tick"]==t for x in r["transitions"]))
                    self.assertTrue(any(x["event"]["kind"]=="active_ray_decision" and x["tick"]==t for x in r["transitions"]))
            if r["report"]:
                a,b=r["report"]["evidence"];self.assertTrue(verified_pair(a,b))
                if r["strict_positive"]:self.assertTrue(r["actual_position_pair"] and r["returned"] and r["report_correct"])

if __name__=="__main__":unittest.main()
