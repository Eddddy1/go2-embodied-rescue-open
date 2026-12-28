# SPDX-License-Identifier: Apache-2.0
"""Separate locked candidate B: 8 revised development attempts, 32 new test attempts."""
import argparse,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import cv2
from training_public import nav_v01 as old,nav_motion_v67 as v67
from training_public.nav_censor_v82 import DOMAINS
from training_public.nav_frontier_diagnose_v175 import map_block,save,read
from training_public.rescue_session_v181 import NativeSession
from training_public.rescue_task_v182 import Mission,make_model,OpticalObserver,CONF,GATE_SHA
from training_public.rescue_mission_v183 import UNSAFE
from training_public.rescue_mission_v186 import DEV,TEST,MODES,summarize
from training_public.rescue_active_v185 import ACTIVE
from training_public.rescue_active_qualified_v186 import QualifiedVisibilityMission
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session

def native(job):
    cache,seed,mode,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    m,points,boxes,meta=make_model(cache,seed,"qualified_"+mode)
    # Alternate nominal and extreme lidar noise by matched group, balanced across scene types.
    domain="nominal" if (seed//4)%2==0 else "extreme";noise,drop=DOMAINS[domain]
    session=NativeSession(m,policy_session(cache),seed+1290,noise,drop);mission=Mission(points,True) if mode=="baseline" else QualifiedVisibilityMission(points)
    camera=OpticalObserver(m,meta);guard_receipts=[];last_event=0
    def ctrl(tick,scan,xy,yaw,vel,observe):
        nonlocal last_event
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
    row=dict(seed=seed,mode=mode,domain=domain,kind=meta["kind"],meta=meta,waypoints=points.tolist(),obstacles=boxes.tolist(),
        **rec,mission_state=mission.state,report=report,report_error_m=err,actual_position_pair=actual_position_pair,
        report_correct=report_ok,returned=returned,strict_positive=bool(report_ok and returned),
        strict_negative=bool(not meta["target_present"] and not report and len(actual_stations)==len(points) and returned),
        actual_arrivals=arrivals,guard_receipts=guard_receipts,frames=camera.rows,rgb_renders=len(camera.rows),segmentation_renders=len(camera.rows),
        blocked_recoveries=sum(e["kind"]=="blocked_recovery" for e in mission.events),
        fixed_timeouts=sum(e["kind"]=="navigation_timeout" for e in mission.events),safe=safe,goal_switches=mission.goal_switches)
    # All selected real RGB frames and board segmentation masks; no unobserved views rendered.
    fn=out/f"mission_{seed}_{mode}.npz";np.savez_compressed(fn,roots=np.asarray(session.roots,dtype=np.float64),
        rgb=np.asarray(camera.images,dtype=np.uint8).reshape(-1,240,320,3),mask=np.asarray(camera.masks,dtype=bool).reshape(-1,240,320))
    row["archive"]=fn.name;row["archive_sha256"]=hashlib.sha256(fn.read_bytes()).hexdigest()
    row["control_trace"]=session.controls
    row["active_decisions"]=getattr(mission,"attempts",[])
    row["active_extra_station"]=getattr(mission,"extra_station",None)
    row["active_extra_scan_count"]=getattr(mission,"extra_scan_count",0)
    row["active_survey_abstained"]=any(e["kind"]=="active_survey_admission_failed" for e in mission.events)
    assert row["rgb_renders"]<=ACTIVE["max_observations"]
    # Save immediately so a later worker error cannot erase real completed receipts.
    save(out/f"partial_{seed}_{mode}.json.gz",row)
    print(seed,mode,meta["kind"],rec["status"],rec["native_steps"],"arr",[a["station"] for a in arrivals if a["qualified"]],
          "report",bool(report),err,"safe_return",returned,"recovery",row["blocked_recoveries"],"frames",len(camera.rows),flush=True)
    return row

def locks(reference):
    root=Path(__file__).resolve().parent
    return dict(source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
                ("rescue_active_v185.py","rescue_mission_v186.py","rescue_active_qualified_v186.py","rescue_mission_qualified_v186.py","rescue_task_v182.py","rescue_session_v181.py")},
        candidate_a_lock_sha256=hashlib.sha256((reference/"lock.json").read_bytes()).hexdigest(),
        candidate_a_dev_sha256=hashlib.sha256((reference/"development_rows.json.gz").read_bytes()).hexdigest(),
        revised_development=list(DEV),independent_test=list(TEST),active_config=ACTIVE,mission_config=CONF,frozen_gate_sha256=GATE_SHA,
        admission="all original station arrivals by estimated watcher before active view; no actual truth",
        baseline="v183 early blocked recovery",development_reference="reuse A physically measured baseline; only B candidate rerun",
        scope="native simulation; no true pose/marker geometry in mission runtime")

def summarize_qualified(rows):
    q=summarize(rows)
    q["survey_admission_abstentions"]=sum(r.get("active_survey_abstained",False) for r in rows if r["mode"]=="active")
    for p in q["pairs"]:
        a=next(r for r in rows if r["seed"]==p["seed"] and r["mode"]=="active")
        p["survey_admission_abstained"]=a.get("active_survey_abstained",False)
    return q

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True);p.add_argument("--split",choices=("development","test"),required=True)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();cache=ensure_assets(a.cache);a.out.mkdir(exist_ok=True,parents=True)
    lock=a.out/"lock.json";expected=json.loads(json.dumps(locks(a.reference)))
    if lock.exists():
        if json.loads(lock.read_text())!=expected:raise ValueError("frozen qualified candidate lock mismatch")
    elif a.split=="development":
        lock.write_text(json.dumps(expected,indent=2)+"\n")
    else:
        raise FileNotFoundError("development lock must precede held-out test")
    seeds=DEV if a.split=="development" else TEST
    modes=("active",) if a.split=="development" else MODES
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(native,[(str(cache.resolve()),s,m,str(a.out.resolve())) for s in seeds for m in modes]))
    save(a.out/f"{a.split}_rows.json.gz",rows)
    original=[r for r in read(a.reference/"development_rows.json.gz") if r["mode"]=="baseline"] if a.split=="development" else []
    q=summarize_qualified(original+rows);q["primary_new_attempts"]=len(rows);q["reused_a_development_baselines"]=len(original)
    (a.out/f"{a.split}_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for r in rows:(a.out/f"partial_{r['seed']}_{r['mode']}.json.gz").unlink()
    print(json.dumps(q,indent=2),flush=True)
if __name__=="__main__":main()
