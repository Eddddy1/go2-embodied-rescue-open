# SPDX-License-Identifier: Apache-2.0
"""Native task-level rescue benchmark: fixed sequence vs observed-block recovery.
Fresh development and independent cohorts; same physical/time/image limits.
"""
import argparse,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import cv2
from training_public import nav_v01 as old,nav_v03 as v3,nav_memory_v64 as v64,nav_motion_v67 as v67
from training_public.nav_censor_v82 import CensorTracker,DOMAINS
from training_public.nav_frontier_diagnose_v175 import map_block,save,read
from training_public.rescue_marker_motion_v166 import Trace
from training_public.rescue_session_v181 import NativeSession
from training_public.rescue_task_v182 import Mission,make_model,OpticalObserver,CONF,KINDS,GATE,GATE_SHA,verified_pair
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session
PARITY=tuple(range(18100,18104));DEV=tuple(range(18200,18208));TEST=tuple(range(18300,18316))
UNSAFE=("FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS","NUMERIC_INVALID")
def parity(job):
    cache,seed=job;cache=Path(cache);torch.set_num_threads(1)
    boxes,goal=v64.family(seed);m=v3.model_scene(cache,f"session_parity_{seed}",np.c_[boxes,np.zeros(len(boxes))],goal)
    ppo=policy_session(cache);robot=seed+1290;noise,drop=DOMAINS["nominal"]
    tracer=Trace();tracker=CensorTracker("censor");receipt={}
    def legacy(scan,xy,yaw,g,proposal):
        a=tracker(scan,xy,yaw,g,proposal);tracer.put("command",a);return a
    base=old.rollout(m,ppo,None,f"parity_{seed}",robot,"heuristic",goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,
        timeout_s=6.,range_noise_m=noise,range_dropout=drop,navigation_override=legacy,physics_receipt=receipt,
        range_observer=tracer.ranges,pose_audit_observer=tracer.pose,dynamics_audit_observer=tracer.dynamics)
    same=CensorTracker("censor");session=NativeSession(m,ppo,robot,noise,drop)
    def ctrl(tick,scan,xy,yaw,vel,observe):return same(scan,xy,yaw,goal,np.zeros(3))
    while session.advance(ctrl,goal_check=goal,timeout_s=6.):pass
    result=session.receipt()
    exact=tracer.result()==result["trace"] and receipt["native_steps"]==result["native_steps"] and base["status"]==result["status"]
    print("parity",seed,exact,receipt["native_steps"],result["native_steps"],flush=True)
    return dict(seed=seed,legacy=base,legacy_physics=receipt,legacy_trace=tracer.result(),persistent=result,exact=exact)

def native(job):
    cache,seed,mode,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    m,points,boxes,meta=make_model(cache,seed,mode)
    # Alternate nominal and extreme lidar noise by matched group, balanced across scene types.
    domain="nominal" if (seed//4)%2==0 else "extreme";noise,drop=DOMAINS[domain]
    session=NativeSession(m,policy_session(cache),seed+1290,noise,drop);mission=Mission(points,mode=="adaptive")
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
    # Save immediately so a later worker error cannot erase real completed receipts.
    save(out/f"partial_{seed}_{mode}.json.gz",row)
    print(seed,mode,meta["kind"],rec["status"],rec["native_steps"],"arr",[a["station"] for a in arrivals if a["qualified"]],
          "report",bool(report),err,"safe_return",returned,"recovery",row["blocked_recoveries"],"frames",len(camera.rows),flush=True)
    return row

def summary(rows):
    q={}
    for mode in ("fixed","adaptive"):
        arm=[r for r in rows if r["mode"]==mode];pos=[r for r in arm if r["meta"]["target_present"]];neg=[r for r in arm if not r["meta"]["target_present"]]
        errors=[r["report_error_m"] for r in pos if r["report_error_m"] is not None]
        q[mode]=dict(n=len(arm),positive=len(pos),negative=len(neg),actual_steps=sum(r["native_steps"] for r in arm),
          numeric_valid=sum(r["numeric_valid"] and not any(r["warnings"]) for r in arm),unsafe=sum(not r["safe"] for r in arm),
          returned=sum(r["returned"] for r in arm),report_present=sum(r["report"] is not None for r in pos),
          correct_report=sum(r["report_correct"] for r in pos),strict_positive=sum(r["strict_positive"] for r in pos),strict_negative=sum(r["strict_negative"] for r in neg),
          false_report=sum(r["report"] is not None for r in neg),rgb=sum(r["rgb_renders"] for r in arm),segmentation=sum(r["segmentation_renders"] for r in arm),
          report_error_median_m=float(np.median(errors)) if errors else None,report_error_p95_m=float(np.percentile(errors,95)) if errors else None,
          guard_violations=sum(not x["grid"] or not x["live"] for r in arm for x in r["guard_receipts"]),
          first_station_block_recoveries=sum(r["blocked_recoveries"]>0 for r in arm if r["kind"]=="blocked"),
          by_kind={k:dict(n=sum(r["kind"]==k for r in arm),correct=sum(r["kind"]==k and r["report_correct"] for r in arm),
                            strict=sum(r["kind"]==k and (r["strict_positive"] or r["strict_negative"]) for r in arm)) for k in KINDS})
    pairs=[]
    for b in (r for r in rows if r["mode"]=="fixed"):
        a=next(r for r in rows if r["seed"]==b["seed"] and r["mode"]=="adaptive")
        pairs.append(dict(seed=b["seed"],kind=b["kind"],base_correct=b["report_correct"],adaptive_correct=a["report_correct"],
          base_strict=b["strict_positive"] or b["strict_negative"],adaptive_strict=a["strict_positive"] or a["strict_negative"],
          base_safe=b["safe"],adaptive_safe=a["safe"],base_return=b["returned"],adaptive_return=a["returned"],base_time=b["duration_s"],adaptive_time=a["duration_s"]))
    return dict(arms=q,pairs=pairs,strict_gain=sum(x["adaptive_strict"] and not x["base_strict"] for x in pairs),
       strict_loss=sum(x["base_strict"] and not x["adaptive_strict"] for x in pairs),
       correct_gain=sum(x["adaptive_correct"] and not x["base_correct"] for x in pairs),
       correct_loss=sum(x["base_correct"] and not x["adaptive_correct"] for x in pairs),
       new_unsafe=sum(x["base_safe"] and not x["adaptive_safe"] for x in pairs))
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--split",choices=("parity","development","test"),required=True);p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    cache=ensure_assets(a.cache);a.out.mkdir(exist_ok=True,parents=True)
    if a.split=="parity":
        with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(parity,[(str(cache.resolve()),s) for s in PARITY]))
        (a.out/"parity.json").write_text(json.dumps(rows,indent=2)+"\n")
        if not all(r["exact"] for r in rows):raise ValueError("persistent runtime does not match frozen original")
        return
    seeds=DEV if a.split=="development" else TEST
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,[(str(cache.resolve()),s,m,str(a.out.resolve())) for s in seeds for m in ("fixed","adaptive")]))
    save(a.out/f"{a.split}_rows.json.gz",rows);q=summary(rows);(a.out/f"{a.split}_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for r in rows:(a.out/f"partial_{r['seed']}_{r['mode']}.json.gz").unlink()
    print(json.dumps(q,indent=2))
if __name__=="__main__":main()
