# SPDX-License-Identifier: Apache-2.0
"""Reproducible evidence and frozen-gate checks for v196–198 discovery."""
import hashlib,json,unittest
from pathlib import Path
import numpy as np
from training_public.nav_frontier_diagnose_v175 import read
from training_public.rescue_fixture_discovery_v196 import case,observed_pose,OOD_DEV,OOD_HOLDOUT,NOMINAL_HOLDOUT
from training_public.rescue_mission_discovery_v198 import locks,summary_rows
from training_public.rescue_discovery_v197 import select_goal,DISCOVERY
from training_public.rescue_task_v182 import CONF,GATE,estimate_world,verified_pair
from training_public.rescue_active_v185 import ACTIVE
from training_public.rescue_marker_detector_v164 import Detector
from training_public.rescue_marker_qualify_v173 import gate_accept
from training_public.rescue_marker_contract import sha
from training_public.nav_stall_v73 import turn_clear

ROOT=Path(__file__).resolve().parents[1]/"evidence"
OLD=ROOT/"rescue_budget_v192";A=ROOT/"rescue_discovery_audit_v196";D=ROOT/"rescue_discovery_v198"

class DiscoveryV198(unittest.TestCase):
    def test_lock(self):
        self.assertEqual(json.loads((D/"lock.json").read_text()),json.loads(json.dumps(locks(OLD,A))))
        self.assertFalse(set(OOD_DEV)&set(OOD_HOLDOUT));self.assertFalse(set(OOD_DEV)&set(NOMINAL_HOLDOUT))
        self.assertEqual(CONF["total_s"],65.);self.assertEqual(ACTIVE["max_observations"],18)
    def test_diagnostic(self):
        rows=read(A/"static_yaw.json.gz");q=json.loads((A/"summary.json").read_text())
        self.assertEqual(sum(r["new_rgb"] for r in rows),q["new_static_rgb"])
        self.assertEqual(sum(r["native_steps"] for r in rows),0)
        for row in rows:
            source=OLD/row["source_archive"];self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),row["source_archive_sha256"])
            fn=A/row["archive"];self.assertEqual(hashlib.sha256(fn.read_bytes()).hexdigest(),row["archive_sha256"])
            with np.load(fn,allow_pickle=False) as z:
                masks=z["masks"]
                for i,f in enumerate(row["frames"]):
                    self.assertEqual(sha(masks[i,0]),f["static_original"]["mask_sha"])
                    for j,v in enumerate(f["yaw_alternatives"]):
                        self.assertEqual(sha(masks[i,1+2*j]),v["actual_mask_sha"])
                        self.assertEqual(sha(masks[i,2+2*j]),v["hidden_mask_sha"])
    def test_development(self):
        rows=read(D/"development_rows.json.gz")
        self.check(D,rows,[(s,"ood_test","discovery") for s in OOD_DEV])
        ref=[r|{"mode":"baseline"} for r in read(OLD/"test_rows.json.gz") if r["mode"]=="candidate" and r["group"]=="ood_test"]
        q=summary_rows(ref+rows);q.update(primary_new_attempts=len(rows),reused_development_baselines=len(ref))
        self.assertEqual(q,json.loads((D/"development_summary.json").read_text()))
    def test_holdout(self):
        rows=read(D/"test_rows.json.gz")
        self.check(D,rows,[(s,g,m) for g,seeds in (("ood_holdout",OOD_HOLDOUT),("nominal_holdout",NOMINAL_HOLDOUT)) for s in seeds for m in ("baseline","discovery")])
        q={g:summary_rows([r for r in rows if r["group"]==g]) for g in ("ood_holdout","nominal_holdout")}
        q.update(primary_new_attempts=len(rows),reused_development_baselines=0)
        self.assertEqual(q,json.loads((D/"test_summary.json").read_text()))
    def check(self,data,rows,expected):
        self.assertEqual(len(rows),len(expected));self.assertEqual({(r["seed"],r["group"],r["mode"]) for r in rows},set(expected))
        det=Detector()
        for r in rows:
            self.assertEqual(r["fixture"],case(r["seed"],r["group"]))
            self.assertEqual(r["native_steps"],r["controls_20ms"]*10);self.assertEqual(r["reset_count"],1)
            self.assertLessEqual(r["duration_s"],CONF["total_s"]);self.assertLessEqual(r["rgb_renders"],18)
            self.assertEqual(r["rgb_renders"],r["segmentation_renders"]);self.assertEqual(r["rgb_renders"],len(r["frames"]))
            self.assertEqual(len({f["tick"] for f in r["frames"]}),len(r["frames"]))
            self.assertTrue(all(f["tick"]%5==0 for f in r["frames"]))
            self.assertEqual(sum(x["command"][0]>0 for x in r["control_trace"]),len(r["guard_receipts"]))
            fn=data/r["archive"];self.assertEqual(hashlib.sha256(fn.read_bytes()).hexdigest(),r["archive_sha256"])
            runtime={x["tick"]:x for x in r["runtime_pose_trace"]};feedback={f["tick"]:f for f in r["optical_feedback"]}
            if r["mode"]=="discovery":self.assertEqual(len(feedback),len(r["frames"]))
            with np.load(fn,allow_pickle=False) as z:
                roots=z["roots"];self.assertTrue(np.isfinite(roots).all())
                for f,img,mask in zip(r["frames"],z["rgb"],z["mask"]):
                    self.assertEqual(sha(img),f["rgb_sha"]);self.assertEqual(sha(mask),f["mask_sha"])
                    self.assertEqual(int(mask.sum()),f["board_pixels"])
                    q=det.detect(img,"full");self.assertEqual(bool(gate_accept(q,GATE)),f["report"] is not None)
                    pos=runtime[f["tick"]]
                    if f["report"]:
                        rep=f["report"];np.testing.assert_allclose(rep["estimated_xy"],pos["observed_xy"],atol=1e-12)
                        np.testing.assert_allclose(estimate_world(rep,rep["estimated_xy"],rep["estimated_yaw"],rep["view"]),rep["estimated_world_xy_m"],atol=1e-9)
                    if f["tick"] in feedback:
                        w=feedback[f["tick"]]
                        self.assertEqual(w["image_sha"],f["rgb_sha"]);self.assertEqual(w["accepted"],bool(f["report"]))
                        if w["weak"]:
                            self.assertIsNone(f["report"]);self.assertTrue(w["weak"]["nav_only"]);self.assertEqual(q["detected_ids"].count(7),1)
                            np.testing.assert_allclose(estimate_world({"camera_cv_xyz_m":q["pose"]["tvec_cv_m"]},np.asarray(w["estimated_xy"]),w["estimated_yaw"],w["view"]),w["weak"]["center"],atol=1e-9)
                for e in r["transitions"]:
                    np.testing.assert_allclose(roots[e["tick"]*5,1:3],e["actual_xy"],atol=1e-10)
                    ev=e["event"]
                    if ev["kind"]=="discovery_sweep_turn":
                        b=np.unpackbits(np.frombuffer(bytes.fromhex(ev["blocked_hex"]),dtype=np.uint8))[:np.prod(ev["map_shape"])].reshape(ev["map_shape"]).astype(bool)
                        self.assertTrue(turn_clear(b,np.asarray(ev["scan"]),np.asarray(ev["estimated_xy"]),ev["estimated_yaw"]))
            for dec in r["active_decisions"]:
                if dec.get("phase") not in ("discovery","recovery"):continue
                b=np.unpackbits(np.frombuffer(bytes.fromhex(dec["blocked_hex"]),dtype=np.uint8))[:np.prod(dec["map_shape"])].reshape(dec["map_shape"]).astype(bool)
                goal,q=select_goal(np.asarray(dec["evidence"]),b,np.asarray(dec["scan"]),np.asarray(dec["estimated_xy"]),dec["estimated_yaw"],
                   dec["history"],dec["hypothesis"],None if dec["normal"] is None else np.asarray(dec["normal"]),dec["phase"]=="recovery")
                self.assertEqual(len(q),len(dec["choices"]))
                if goal is None:self.assertIsNone(dec["selected"])
                else:np.testing.assert_allclose(goal,dec["selected"],atol=1e-12)
            if r["report"]:
                a,b=r["report"]["evidence"];self.assertTrue(verified_pair(a,b))
                self.assertNotIn("nav_only",a);self.assertNotIn("nav_only",b)
                if r["strict_positive"]:self.assertTrue(r["actual_position_pair"] and r["returned"])
            if r["strict_negative"]:
                self.assertTrue(set(range(len(r["waypoints"]))).issubset({a["station"] for a in r["actual_arrivals"] if a["qualified"]}))
                self.assertIsNone(r["report"]);self.assertTrue(r["returned"])

if __name__=="__main__":unittest.main()
