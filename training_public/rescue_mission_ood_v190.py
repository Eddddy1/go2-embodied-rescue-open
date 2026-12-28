# SPDX-License-Identifier: Apache-2.0
"""v190 OOD protocol: matched original v183 early recovery vs frozen v186 B.

All rendered frames are native selected camera observations at the original
2 Hz cadence. Synthetic odometry bias, when declared, is applied to the
already estimated pose at both controller and observer, never to simulation
truth or directly to a report. No privileged geometry in any mission.
"""
import argparse,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import cv2
from training_public import nav_v01 as old,nav_motion_v67 as v67
from training_public.nav_censor_v82 import DOMAINS
from training_public.nav_frontier_diagnose_v175 import map_block,save,read
from training_public.rescue_session_v181 import NativeSession
from training_public.rescue_task_v182 import Mission,OpticalObserver,CONF,GATE,GATE_SHA,ANGLES
from training_public.rescue_mission_v183 import UNSAFE
from training_public.rescue_active_v185 import ACTIVE
from training_public.rescue_active_qualified_v186 import QualifiedVisibilityMission
from training_public.rescue_fixture_ood_v190 import case,ood_model,observed_pose,SCOPE,STRATA,OOD_DIAG,OOD_TEST,NOMINAL_TEST
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session

class ObservedOptical(OpticalObserver):
    def __init__(self,m,meta,spec,orientation):
        super().__init__(m,meta);self.spec=spec;self.orientation=orientation

    def __call__(self,tick,d,xy,yaw,view):
        xy,yaw=observed_pose(self.spec,tick,xy,yaw)
        report=super().__call__(tick,d,xy,yaw,view)
        if report is not None and self.orientation:
            # Same *already selected* RGB and unchanged gate, no extra render.
            raw=self.detector.detect(self.images[-1],"full")
            p=raw["pose"];t=np.asarray(p["tvec_cv_m"]);normal=cv2.Rodrigues(np.asarray(p["rotation_vector"],float))[0][:,2]
            if normal@t>0:normal=-normal
            c,s=math.cos(ANGLES[view]),math.sin(ANGLES[view])
            body=np.array([c*normal[2]+s*normal[0],s*normal[2]-c*normal[0]])
            c,s=math.cos(yaw),math.sin(yaw)
            world=np.array([c*body[0]-s*body[1],s*body[0]+c*body[1]])
            n=float(np.linalg.norm(world))
            if n>.5:
                report=dict(report,estimated_marker_normal_xy=(world/n).tolist(),
                    normal_horizontal_norm=n,normal_best_rms_px=float(p["reprojection_rms_px"]),
                    normal_second_rms_px=p["second_rms_px"])
                self.rows[-1]["report"]=report
        return report
def native(job):
    cache,seed,mode,out,group=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    m,points,boxes,meta,spec=ood_model(cache,seed,mode,group)
    # Alternate nominal and extreme lidar noise by matched group, balanced across scene types.
    domain=spec["domain"];noise,drop=DOMAINS[domain]
    session=NativeSession(m,policy_session(cache),seed+1290,noise,drop)
    if mode=="early":mission=Mission(points,True)
    elif mode=="frozen":mission=QualifiedVisibilityMission(points)
    elif mode=="candidate":
        from training_public.rescue_active_v191 import CandidateMission
        mission=CandidateMission(points)
    else:raise ValueError(mode)
    camera=ObservedOptical(m,meta,spec,mode=="candidate");guard_receipts=[];last_event=0;runtime_trace=[]
    def ctrl(tick,scan,xy,yaw,vel,observe):
        nonlocal last_event
        xy,yaw=observed_pose(spec,tick,xy,yaw)
        runtime_trace.append(dict(tick=tick,observed_xy=xy.tolist(),observed_yaw=yaw))
        cmd=mission.control(tick,scan,xy,yaw,vel,observe)
        for e in mission.events[last_event:]:session.log_transition(e,tick)
        last_event=len(mission.events)
        if cmd is not None and cmd[0]>0:
            tr=mission.tracker;b=map_block(tr.evidence,tr.boundary,tr.offsets);d=np.array([math.cos(yaw),math.sin(yaw)])
            length=v67.CONF["advance_check_m"]
            if tr.target is not None:length=min(length,max(.15,np.linalg.norm(tr.target-xy)))
            g=bool(v67.segment_clear(b,xy,xy+d*length));live=bool(v67.live_clear(scan,yaw,d,length))
            guard_receipts.append(dict(tick=tick,grid=g,live=live,length_m=float(length)))
        return cmd
    try:
        while session.advance(ctrl,timeout_s=CONF["total_s"],capture=camera):pass
    finally:camera.close()
    rec=session.receipt()
    # Evaluator only: physical actual station and verification/error, not returned to mission.
    arrivals=[]
    for a in rec["transitions"]:
        e=a["event"]
        if e["kind"]=="arrived":
            dist=float(np.linalg.norm(np.asarray(a["actual_xy"])-e["goal"]))
            arrivals.append(dict(station=e["station"],tick=e["tick"],actual_distance_m=dist,actual_xy=a["actual_xy"],qualified=dist<=CONF["physical_arrival_m"]))
    actual_stations={a["station"] for a in arrivals if a["qualified"]}
    report=mission.confirmed;err=None
    if report and meta["target_present"]:err=float(np.linalg.norm(np.asarray(report["position_xy_m"])-np.asarray(meta["true_face_world"])[:2]))
    actual_position_pair=False
    if report:
        a,b=report["evidence"];ea=next(x for x in rec["transitions"] if x["event"]["kind"]=="detection" and x["event"]["tick"]==a["tick"])
        eb=next(x for x in rec["transitions"] if x["event"]["kind"]=="detection" and x["event"]["tick"]==b["tick"])
        actual_position_pair=bool(a["station"] in actual_stations and b["station"] in actual_stations and np.linalg.norm(np.asarray(ea["actual_xy"])-eb["actual_xy"])>=CONF["verify_min_viewpoint_m"])
    safe=bool(rec["status"] not in UNSAFE and not rec["obstacle_contact"] and rec["numeric_valid"] and not any(rec["warnings"]) and not any(not x["grid"] or not x["live"] for x in guard_receipts))
    returned=bool(mission.returned and np.linalg.norm(rec["actual_final_xy"])<=CONF["physical_arrival_m"] and rec["final_speed_m_s"]<=CONF["stop_m_s"] and safe)
    report_ok=bool(report and meta["target_present"] and err is not None and err<=CONF["report_max_error_m"] and actual_position_pair and safe)
    row=dict(seed=seed,mode=mode,group=group,domain=domain,kind=meta["kind"],fixture=spec,meta=meta,waypoints=points.tolist(),obstacles=boxes.tolist(),
        **rec,mission_state=mission.state,report=report,report_error_m=err,actual_position_pair=actual_position_pair,
        report_correct=report_ok,returned=returned,strict_positive=bool(report_ok and returned),
        strict_negative=bool(not meta["target_present"] and not report and len(actual_stations)==len(points) and returned),
        actual_arrivals=arrivals,guard_receipts=guard_receipts,frames=camera.rows,rgb_renders=len(camera.rows),segmentation_renders=len(camera.rows),
        blocked_recoveries=sum(e["kind"]=="blocked_recovery" for e in mission.events),
        fixed_timeouts=sum(e["kind"]=="navigation_timeout" for e in mission.events),safe=safe,goal_switches=mission.goal_switches)
    # All selected real RGB frames and board segmentation masks; no unobserved views rendered.
    fn=out/f"mission_{group}_{seed}_{mode}.npz";np.savez_compressed(fn,roots=np.asarray(session.roots,dtype=np.float64),
        rgb=np.asarray(camera.images,dtype=np.uint8).reshape(-1,240,320,3),mask=np.asarray(camera.masks,dtype=bool).reshape(-1,240,320))
    row["archive"]=fn.name;row["archive_sha256"]=hashlib.sha256(fn.read_bytes()).hexdigest()
    row["control_trace"]=session.controls
    row["runtime_pose_trace"]=runtime_trace
    row["active_decisions"]=getattr(mission,"attempts",[])
    row["active_extra_station"]=getattr(mission,"extra_station",None)
    row["active_extra_scan_count"]=getattr(mission,"extra_scan_count",0)
    row["active_survey_abstained"]=any(e["kind"]=="active_survey_admission_failed" for e in mission.events)
    assert row["rgb_renders"]<=ACTIVE["max_observations"]
    # Save immediately so a later worker error cannot erase real completed receipts.
    save(out/f"partial_{group}_{seed}_{mode}.json.gz",row)
    print(seed,mode,meta["kind"],rec["status"],rec["native_steps"],"arr",[a["station"] for a in arrivals if a["qualified"]],
          "report",bool(report),err,"safe_return",returned,"recovery",row["blocked_recoveries"],"frames",len(camera.rows),flush=True)
    return row

def summarize(rows,base_mode,candidate_mode):
    q={"arms":{},"pairs":[]}
    for mode in (base_mode,candidate_mode):
        arm=[r for r in rows if r["mode"]==mode]
        pos=[r for r in arm if r["meta"]["target_present"]];neg=[r for r in arm if not r["meta"]["target_present"]]
        errors=[r["report_error_m"] for r in pos if r["report_error_m"] is not None]
        strict=lambda r:r["strict_positive"] or r["strict_negative"]
        q["arms"][mode]=dict(n=len(arm),positive=len(pos),negative=len(neg),strict_positive=sum(r["strict_positive"] for r in pos),
            strict_negative=sum(r["strict_negative"] for r in neg),strict_all=sum(strict(r) for r in arm),correct_report=sum(r["report_correct"] for r in pos),
            any_positive_report=sum(r["report"] is not None for r in pos),false_report=sum(r["report"] is not None for r in neg),returned=sum(r["returned"] for r in arm),
            unsafe=sum(not r["safe"] for r in arm),numeric_valid=sum(r["numeric_valid"] and not any(r["warnings"]) for r in arm),
            actual_steps=sum(r["native_steps"] for r in arm),rgb=sum(r["rgb_renders"] for r in arm),segmentation=sum(r["segmentation_renders"] for r in arm),
            report_error_median_m=float(np.median(errors)) if errors else None,report_error_p95_m=float(np.percentile(errors,95)) if errors else None,
            guard_violations=sum(not x["grid"] or not x["live"] for r in arm for x in r["guard_receipts"]),
            by_kind={k:dict(n=sum(r["kind"]==k for r in arm),strict=sum(r["kind"]==k and strict(r) for r in arm),
                 reports=sum(r["kind"]==k and r["report_correct"] for r in arm)) for k in sorted(set(r["kind"] for r in arm))})
    for b in (r for r in rows if r["mode"]==base_mode):
        a=next(r for r in rows if r["seed"]==b["seed"] and r["group"]==b["group"] and r["mode"]==candidate_mode)
        q["pairs"].append(dict(seed=b["seed"],group=b["group"],kind=b["kind"],drift=b["fixture"]["synthetic_odom_drift"],
            base_strict=b["strict_positive"] or b["strict_negative"],candidate_strict=a["strict_positive"] or a["strict_negative"],
            base_report=b["report_correct"],candidate_report=a["report_correct"],base_safe=b["safe"],candidate_safe=a["safe"],
            base_return=b["returned"],candidate_return=a["returned"],base_time=b["duration_s"],candidate_time=a["duration_s"],
            base_images=b["rgb_renders"],candidate_images=a["rgb_renders"],candidate_active_decisions=len(a["active_decisions"]),candidate_extra=a["active_extra_station"]))
    q["strict_gain"]=sum(p["candidate_strict"] and not p["base_strict"] for p in q["pairs"])
    q["strict_loss"]=sum(p["base_strict"] and not p["candidate_strict"] for p in q["pairs"])
    q["return_gain"]=sum(p["candidate_return"] and not p["base_return"] for p in q["pairs"])
    q["return_loss"]=sum(p["base_return"] and not p["candidate_return"] for p in q["pairs"])
    q["new_unsafe"]=sum(p["base_safe"] and not p["candidate_safe"] for p in q["pairs"])
    return q

def locks():
    root=Path(__file__).resolve().parent
    return dict(source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
        ("rescue_fixture_ood_v190.py","rescue_mission_ood_v190.py","rescue_active_qualified_v186.py","rescue_active_v185.py","rescue_task_v182.py","rescue_session_v181.py")},
        diagnosis=list(OOD_DIAG),test_reserved=list(OOD_TEST),nominal_reserved=list(NOMINAL_TEST),strata=list(STRATA),
        mission_config=CONF,frozen_active_config=ACTIVE,frozen_gate_sha256=GATE_SHA,
        modes=["early","frozen"],cases=[case(s,"ood_diagnosis") for s in OOD_DIAG])

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3);a=p.parse_args();cache=ensure_assets(a.cache);a.out.mkdir(exist_ok=True,parents=True)
    expected=json.loads(json.dumps(locks()));fn=a.out/"lock.json"
    if fn.exists():
        if json.loads(fn.read_text())!=expected:raise ValueError("v190 frozen diagnosis mismatch")
    else:fn.write_text(json.dumps(expected,indent=2)+"\n")
    group="ood_diagnosis";jobs=[(str(cache.resolve()),s,m,str(a.out.resolve()),group) for s in OOD_DIAG for m in ("early","frozen")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    save(a.out/"diagnosis_rows.json.gz",rows);q=summarize(rows,"early","frozen")
    (a.out/"diagnosis_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for r in rows:(a.out/f"partial_{r['group']}_{r['seed']}_{r['mode']}.json.gz").unlink()
    print(json.dumps(q,indent=2),flush=True)

if __name__=="__main__":main()
