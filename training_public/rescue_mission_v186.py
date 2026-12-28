# SPDX-License-Identifier: Apache-2.0
"""Independent mission experiment, v185 development -> v186 frozen test.
The original v183 early recovery is the baseline, not the weaker fixed sequence.
All primary rows are fresh normal-origin physical executions, same 65s/18 cap,
frozen original observation cadence, 2-view verifier, positive/absent rubric.
"""
import argparse,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import cv2
from training_public import nav_v01 as old, nav_motion_v67 as v67
from training_public.nav_censor_v82 import DOMAINS
from training_public.nav_frontier_diagnose_v175 import map_block,save,read
from training_public.rescue_session_v181 import NativeSession
from training_public.rescue_task_v182 import Mission,make_model,OpticalObserver,CONF,KINDS,GATE_SHA
from training_public.rescue_mission_v183 import UNSAFE,summary as reference_summary
from training_public.rescue_active_v185 import VisibilityMission, ACTIVE
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session

DEV=tuple(range(18500,18508))
TEST=tuple(range(18600,18616))
MODES=("baseline","active")
def native(job):
    cache,seed,mode,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1);cv2.setNumThreads(1)
    m,points,boxes,meta=make_model(cache,seed,mode)
    # Alternate nominal and extreme lidar noise by matched group, balanced across scene types.
    domain="nominal" if (seed//4)%2==0 else "extreme";noise,drop=DOMAINS[domain]
    session=NativeSession(m,policy_session(cache),seed+1290,noise,drop);mission=Mission(points,True) if mode=="baseline" else VisibilityMission(points)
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
    assert row["rgb_renders"]<=ACTIVE["max_observations"]
    # Save immediately so a later worker error cannot erase real completed receipts.
    save(out/f"partial_{seed}_{mode}.json.gz",row)
    print(seed,mode,meta["kind"],rec["status"],rec["native_steps"],"arr",[a["station"] for a in arrivals if a["qualified"]],
          "report",bool(report),err,"safe_return",returned,"recovery",row["blocked_recoveries"],"frames",len(camera.rows),flush=True)
    return row

def locks():
    root=Path(__file__).resolve().parent
    return dict(source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                for name in ("rescue_active_v185.py","rescue_mission_v186.py","rescue_task_v182.py","rescue_session_v181.py")},
        development=list(DEV),independent_test=list(TEST),active_config=ACTIVE,mission_config=CONF,
        frozen_gate_sha256=GATE_SHA,baseline="v183 early blocked recovery",scope="native simulation; no true pose/marker geometry in policy")

def summarize(rows):
    conv=[r|{"mode":"fixed" if r["mode"]=="baseline" else "adaptive"} for r in rows]
    raw=reference_summary(conv)
    q={"arms":{"baseline":raw["arms"]["fixed"],"active":raw["arms"]["adaptive"]},
        "strict_gain":raw["strict_gain"],"strict_loss":raw["strict_loss"],"correct_gain":raw["correct_gain"],
        "correct_loss":raw["correct_loss"],"new_unsafe":raw["new_unsafe"],"pairs":[]}
    for row in raw["pairs"]:
        b=next(r for r in rows if r["seed"]==row["seed"] and r["mode"]=="baseline")
        a=next(r for r in rows if r["seed"]==row["seed"] and r["mode"]=="active")
        selected=a["active_extra_station"] is not None
        actual_extra=bool(selected and any(x["station"]==a["active_extra_station"] and x["qualified"] for x in a["actual_arrivals"]))
        extra_reports=sum(x["event"]["kind"]=="active_capture" and x["event"]["accepted"] for x in a["transitions"])
        q["pairs"].append(row|dict(baseline_frames=b["rgb_renders"],active_frames=a["rgb_renders"],
              active_decision=bool(a["active_decisions"]),selected=selected,actual_extra_arrived=actual_extra,
              active_extra_scans=a["active_extra_scan_count"],active_extra_accepted=extra_reports,
              active_return=a["returned"],baseline_return=b["returned"],
              baseline_actual_arrivals=len(b["actual_arrivals"]),active_actual_arrivals=len(a["actual_arrivals"])))
    q.update(active_decisions=sum(r["active_decision"] for r in q["pairs"]),
           active_selected=sum(r["selected"] for r in q["pairs"]),
           actual_extra_arrivals=sum(r["actual_extra_arrived"] for r in q["pairs"]),
           active_extra_reports=sum(r["active_extra_accepted"] for r in q["pairs"]))
    return q

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=("development","test"),required=True)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();cache=ensure_assets(a.cache);a.out.mkdir(exist_ok=True,parents=True)
    lock=a.out/"lock.json"
    expected=locks()
    # Serialize tuples explicitly via JSON so round-trip comparison stable.
    expected=json.loads(json.dumps(expected))
    if lock.exists():
        if json.loads(lock.read_text())!=expected:raise ValueError("frozen candidate lock mismatch")
    elif a.split=="development":
        lock.write_text(json.dumps(expected,indent=2)+"\n")
    else:
        raise FileNotFoundError("a development candidate lock must precede test")
    seeds=DEV if a.split=="development" else TEST
    jobs=[(str(cache.resolve()),s,mode,str(a.out.resolve())) for s in seeds for mode in MODES]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    save(a.out/f"{a.split}_rows.json.gz",rows)
    q=summarize(rows);(a.out/f"{a.split}_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for r in rows:(a.out/f"partial_{r['seed']}_{r['mode']}.json.gz").unlink()
    print(json.dumps(q,indent=2),flush=True)
if __name__=="__main__":main()
