# SPDX-License-Identifier: Apache-2.0
"""Independent candidate runner, same plant, same observer and same mission caps."""
import argparse,hashlib,json,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch,cv2
from training_public import nav_v01 as old,nav_motion_v67 as v67
from training_public.nav_censor_v82 import DOMAINS
from training_public.nav_frontier_diagnose_v175 import map_block,save,read
from training_public.rescue_session_v181 import NativeSession
from training_public.rescue_task_v182 import make_model,OpticalObserver,CONF
from training_public.rescue_mission_v183 import DEV,TEST,UNSAFE,summary
from training_public.rescue_active_align_v183 import RevisedMission
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session

def active_native(job):
    cache,seed,mode,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    m,points,boxes,meta=make_model(cache,seed,mode)
    # Alternate nominal and extreme lidar noise by matched group, balanced across scene types.
    domain="nominal" if (seed//4)%2==0 else "extreme";noise,drop=DOMAINS[domain]
    session=NativeSession(m,policy_session(cache),seed+1290,noise,drop);mission=RevisedMission(points,True)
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
    row["active_decisions"]=mission.attempts
    # Save immediately so a later worker error cannot erase real completed receipts.
    save(out/f"partial_{seed}_{mode}.json.gz",row)
    print(seed,mode,meta["kind"],rec["status"],rec["native_steps"],"arr",[a["station"] for a in arrivals if a["qualified"]],
          "report",bool(report),err,"safe_return",returned,"recovery",row["blocked_recoveries"],"frames",len(camera.rows),flush=True)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--split",choices=("development","test"),required=True);p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    cache=ensure_assets(a.cache);a.out.mkdir(parents=True,exist_ok=True);seeds=DEV if a.split=="development" else TEST
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(active_native,[(str(cache.resolve()),s,"adaptive",str(a.out.resolve())) for s in seeds]))
    save(a.out/f"{a.split}_rows.json.gz",rows)
    original=read(a.reference/f"{a.split}_rows.json.gz");q=summary([r for r in original if r["mode"]=="fixed"]+rows)
    q["scope"]="active candidate versus original fixed; fixed rows reused, not new simulations"
    comparison=[]
    for row in rows:
        prev=next(r for r in original if r["seed"]==row["seed"] and r["mode"]=="adaptive")
        comparison.append(dict(seed=row["seed"],kind=row["kind"],early_strict=prev["strict_positive"] or prev["strict_negative"],
             active_strict=row["strict_positive"] or row["strict_negative"],early_report=prev["report_correct"],active_report=row["report_correct"],
             selected=sum(d["selected"] is not None for d in row["active_decisions"]),safe=bool(row["safe"])))
    q["early_vs_active"]=comparison
    (a.out/f"{a.split}_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for r in rows:(a.out/f"partial_{r['seed']}_{r['mode']}.json.gz").unlink()
    print(json.dumps(q,indent=2))
if __name__=="__main__":main()
