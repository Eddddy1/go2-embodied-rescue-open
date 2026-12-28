# SPDX-License-Identifier: Apache-2.0
"""Native paired discovery/partial-observation qualification, v197-198."""
import argparse,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2,numpy as np,torch
from training_public import nav_v01 as old,nav_motion_v67 as v67
from training_public.nav_censor_v82 import DOMAINS
from training_public.nav_frontier_diagnose_v175 import map_block,save,read
from training_public.rescue_session_v181 import NativeSession
from training_public.rescue_task_v182 import CONF,GATE,GATE_SHA,estimate_world
from training_public.rescue_mission_v183 import UNSAFE
from training_public.rescue_active_v185 import ACTIVE
from training_public.rescue_active_v191 import CandidateMission as BudgetMission
from training_public.rescue_discovery_v197 import DiscoveryMission,DISCOVERY
from training_public.rescue_fixture_discovery_v196 import case,ood_model,observed_pose,OOD_DEV,OOD_HOLDOUT,NOMINAL_HOLDOUT
from training_public.rescue_mission_ood_v190 import ObservedOptical,summarize
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session

class FeedbackOptical(ObservedOptical):
    """Report stays original; separate RGB-only weak proposal never enters report list."""
    def __call__(self,tick,d,xy,yaw,view):
        report=super().__call__(tick,d,xy,yaw,view)
        xy,yaw=observed_pose(self.spec,tick,xy,yaw)
        raw=self.detector.detect(self.images[-1],"full");p=raw["pose"];weak=None
        if report is None and p is not None and raw["detected_ids"].count(7)==1:
            t=np.asarray(p["tvec_cv_m"],float);dist=float(np.linalg.norm(t));side=float(p["min_side_px"]);rms=float(p["reprojection_rms_px"])
            border=float(p["border_margin_px"]);sigma=.12+dist*max(.8,rms)/max(side,1.)
            if (np.isfinite(t).all() and t[2]>0 and .3<=dist<=DISCOVERY["weak_max_range_m"] and side>=DISCOVERY["weak_min_side_px"]
                and rms<=DISCOVERY["weak_max_rms_px"] and border>=DISCOVERY["weak_min_border_px"] and sigma<=DISCOVERY["weak_max_uncertainty_m"]):
                center=estimate_world({"camera_cv_xyz_m":t.tolist()},xy,yaw,view)
                weak=dict(center=center,uncertainty_m=sigma,source_xy=xy.tolist(),source_tick=tick,
                     source_image_sha=self.rows[-1]["rgb_sha"],nav_only=True,min_side_px=side,reprojection_rms_px=rms,range_m=dist)
        self.last_feedback=dict(tick=tick,view=view,estimated_xy=xy.tolist(),estimated_yaw=yaw,
             accepted=bool(report),image_sha=self.rows[-1]["rgb_sha"],raw_ids=raw["detected_ids"],weak=weak)
        return report
def native(job):
    cache,seed,mode,out,group=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    m,points,boxes,meta,spec=ood_model(cache,seed,mode,group)
    # Alternate nominal and extreme lidar noise by matched group, balanced across scene types.
    domain=spec["domain"];noise,drop=DOMAINS[domain]
    session=NativeSession(m,policy_session(cache),seed+1290,noise,drop)
    if mode=="baseline":mission=BudgetMission(points)
    elif mode=="discovery":mission=DiscoveryMission(points)
    else:raise ValueError(mode)
    camera=FeedbackOptical(m,meta,spec,True) if mode=="discovery" else ObservedOptical(m,meta,spec,True);guard_receipts=[];last_event=0;runtime_trace=[]
    def ctrl(tick,scan,xy,yaw,vel,observe):
        nonlocal last_event
        xy,yaw=observed_pose(spec,tick,xy,yaw)
        runtime_trace.append(dict(tick=tick,observed_xy=xy.tolist(),observed_yaw=yaw))
        if mode=="discovery" and observe is not None:
            original=observe
            def observed(view):
                report=original(view)
                mission.record_feedback(camera.last_feedback|{"station":mission.station})
                return report
            observe=observed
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
        strict_negative=bool(not meta["target_present"] and not report and set(range(len(points))).issubset(actual_stations) and returned),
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
    row["optical_feedback"]=getattr(mission,"feedback",[])
    row["active_survey_abstained"]=any(e["kind"]=="active_survey_admission_failed" for e in mission.events)
    assert row["rgb_renders"]<=ACTIVE["max_observations"]
    # Save immediately so a later worker error cannot erase real completed receipts.
    save(out/f"partial_{group}_{seed}_{mode}.json.gz",row)
    print(seed,mode,meta["kind"],rec["status"],rec["native_steps"],"arr",[a["station"] for a in arrivals if a["qualified"]],
          "report",bool(report),err,"safe_return",returned,"recovery",row["blocked_recoveries"],"frames",len(camera.rows),flush=True)
    return row

def summary_rows(rows,base="baseline",candidate="discovery"):
    q=summarize(rows,base,candidate)
    for p in q["pairs"]:
        r=next(r for r in rows if r["seed"]==p["seed"] and r["group"]==p["group"] and r["mode"]==candidate)
        e=[x["event"] for x in r["transitions"]]
        p["sweep_captures"]=sum(x["kind"]=="discovery_sweep_capture" for x in e)
        p["weak_proposals"]=sum(f["weak"] is not None for f in r["optical_feedback"])
        p["discovery_decisions"]=sum(x["kind"]=="discovery_decision" for x in e)
        p["recovery_decisions"]=sum(x["kind"]=="recovery_decision" for x in e)
        p["actual_first_accepted"]=any(f["report"] is not None for f in r["frames"])
    return q

def locks(reference,diagnosis):
    root=Path(__file__).resolve().parent
    files=("rescue_discovery_audit_v196.py","rescue_discovery_v197.py","rescue_fixture_discovery_v196.py","rescue_mission_discovery_v198.py",
           "rescue_mission_ood_v190.py","rescue_active_v191.py","rescue_active_v185.py","rescue_task_v182.py")
    return dict(source_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files},
        reference_sha256=hashlib.sha256((reference/"test_rows.json.gz").read_bytes()).hexdigest(),
        diagnostic_sha256=hashlib.sha256((diagnosis/"summary.json").read_bytes()).hexdigest(),
        development=list(OOD_DEV),ood_holdout=list(OOD_HOLDOUT),nominal_holdout=list(NOMINAL_HOLDOUT),
        holdout_cases=[case(s,g) for g,seeds in (("ood_holdout",OOD_HOLDOUT),("nominal_holdout",NOMINAL_HOLDOUT)) for s in seeds],
        discovery=DISCOVERY,mission_config=CONF,gate_sha=GATE_SHA,comparator="v192 budget candidate",
        scope="new observed-only discovery never reports weak pose; original three actual stations required for strict negative")

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True);p.add_argument("--diagnosis",type=Path,required=True)
    p.add_argument("--split",choices=("development","test"),required=True);p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();cache=ensure_assets(a.cache);a.out.mkdir(exist_ok=True,parents=True)
    lock=a.out/"lock.json";expected=json.loads(json.dumps(locks(a.reference,a.diagnosis)))
    if lock.exists():
        if json.loads(lock.read_text())!=expected:raise ValueError("candidate lock mismatch")
    elif a.split=="development":lock.write_text(json.dumps(expected,indent=2)+"\n")
    else:raise FileNotFoundError("development lock required")
    jobs=[(str(cache.resolve()),s,"discovery",str(a.out.resolve()),"ood_test") for s in OOD_DEV] if a.split=="development" else [
        (str(cache.resolve()),s,m,str(a.out.resolve()),g) for g,seeds in (("ood_holdout",OOD_HOLDOUT),("nominal_holdout",NOMINAL_HOLDOUT))
        for s in seeds for m in ("baseline","discovery")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    save(a.out/f"{a.split}_rows.json.gz",rows)
    ref=[r|{"mode":"baseline"} for r in read(a.reference/"test_rows.json.gz") if r["mode"]=="candidate" and r["group"]=="ood_test"] if a.split=="development" else []
    q=summary_rows(ref+rows) if a.split=="development" else {g:summary_rows([r for r in rows if r["group"]==g]) for g in ("ood_holdout","nominal_holdout")}
    q["primary_new_attempts"]=len(rows);q["reused_development_baselines"]=len(ref)
    (a.out/f"{a.split}_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for r in rows:(a.out/f"partial_{r['group']}_{r['seed']}_{r['mode']}.json.gz").unlink()
    print(json.dumps(q,indent=2),flush=True)
if __name__=="__main__":main()
