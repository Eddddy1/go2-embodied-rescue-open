# SPDX-License-Identifier: Apache-2.0
"""Independent bounded actual-pose replan diagnostic, same geometry and parameters."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_motion_model_v11 import load_model,yaw,wrap
from training_public.terrain_continuous_route_v12 import GuardProbe,CollisionStop,Stop,GOAL,execute,simplify,turn,brake,travel,case,stats,v9,v10
SEEDS=list(range(12820,12826))
def replanned(cache,path,predict,seed,p):
    e=GuardProbe(cache,"fixed" if seed%2==0 else "irregular",path);e.reset(seed=seed);e.substeps=0
    blocked=v10.blocked_map(.35,.235,.54,boxes=v9.BOXES);trace=[];events=[];status="TIMEOUT";segments=replans=0
    try:
        execute(e,[.15,0,0],trace,"WARMUP",30)
        while True:
            if blocked[v10.near(e.data.qpos[:2])]:raise Stop("OCCUPIED_START")
            points=simplify(e.data.qpos[:2].copy(),v10.route(e.data.qpos[:2],GOAL,blocked),blocked)
            if not points:raise Stop("NO_PATH")
            events.append({"event":"PLAN","replan":replans,"points":[q.tolist() for q in points]})
            last_heading=None;reason=None
            for i,target in enumerate(points):
                start=e.data.qpos[:2].copy();delta=target-start
                if np.linalg.norm(delta)<.06:continue
                heading=math.atan2(delta[1],delta[0])
                if not v10.clear(start,target,blocked):reason="LOST_CLEARANCE";break
                if abs(wrap(heading-yaw(e)))>p["turn_threshold"]:
                    if last_heading is not None and np.linalg.norm(e.data.qvel[:2])>.16:
                        if not brake(e,last_heading,trace):raise Stop("BRAKE_TIMEOUT")
                    if not turn(e,heading,predict,trace):raise Stop("TURN_TIMEOUT")
                start=e.data.qpos[:2].copy()
                if not v10.clear(start,target,blocked):reason="LOST_CLEARANCE";break
                delta=target-start
                if np.linalg.norm(delta)<.06:continue
                h=math.atan2(delta[1],delta[0]);next_h=h if i+1==len(points) else math.atan2(points[i+1][1]-target[1],points[i+1][0]-target[0]);stop=i+1==len(points) or abs(wrap(next_h-h))>p["turn_threshold"]
                if not travel(e,start,target,stop,p,trace):reason="WAYPOINT_MISS";break
                segments+=1;last_heading=h;events.append({"event":"WAYPOINT","target":target.tolist(),"xy":e.data.qpos[:2].tolist(),"stop":stop})
            if reason is None:
                status="SUCCESS" if np.linalg.norm(e.data.qpos[:2]-GOAL)<.22 else "FINAL_MISS";break
            if replans>=2:raise Stop(reason)
            # A true stop before recomputing from actual pose; no clearance shrink.
            if np.linalg.norm(e.data.qvel[:2])>.15 and not brake(e,yaw(e),trace):raise Stop("REPLAN_BRAKE_TIMEOUT")
            if blocked[v10.near(e.data.qpos[:2])]:raise Stop("OCCUPIED_START")
            replans+=1;events.append({"event":"REPLAN","reason":reason,"xy":e.data.qpos[:2].tolist(),"time_s":float(e.data.time)})
    except CollisionStop:status="CONTACT"
    except Stop as exc:status=str(exc)
    return {"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","status":status,"success":status=="SUCCESS","native_substeps":e.substeps,"sim_time_s":float(e.data.time),"segments":segments,"replans":replans,"final_xy":e.data.qpos[:2].tolist(),"obstacle_peak_force_N":e.peak_force,"events":events,"trace":trace}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache);a.output.mkdir(parents=True,exist_ok=False)
    prior=ROOT/"training_runs/terrain_continuous_route_v12/report.json"
    if prior.exists():c=json.loads(prior.read_text())["selected"]
    else:
        import gzip
        with gzip.open(ROOT/"evidence/terrain_continuous_route_v12.json.gz","rt") as f:c=json.load(f)["selected"]
    with np.load(ROOT/"models/terrain_motion_model_v11.npz",allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    predict=load_model(w);rep={"scope":"separate fresh matched actual-state replan diagnostic, no tuning, no clearance relaxation","seeds":SEEDS,"params":c,"arms":{}}
    for arm in ("v12","replan"):
        rows=[case(cache,path,predict,s,c) if arm=="v12" else replanned(cache,path,predict,s,c) for s in SEEDS]
        rep["arms"][arm]={"summary":stats(rows),"trials":rows};print(arm,stats(rows),flush=True)
        (a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":main()
