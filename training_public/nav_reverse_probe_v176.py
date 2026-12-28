# SPDX-License-Identifier: Apache-2.0
"""Native flat probe of frozen PPO signed longitudinal command.
Not a rescue route: fixed stimulus and separate time budget only for qualification.
"""
import argparse,gzip,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_v01 as old,nav_v03 as v3
from training_public.rescue_marker_motion_v166 import Trace
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets

SPEED=.40;MOVE_TICKS=30;TIMEOUT=4.5
SEEDS=tuple(range(17600,17608))
def native(job):
    cache,seed,sign=job;cache=Path(cache);torch.set_num_threads(1)
    model=v3.model_scene(cache,f"reverse_probe_{seed}_{sign}",np.empty((0,6)),np.array([3.8,0.]))
    policy=policy_session(cache);phys={};trace=Trace();p=[];d=[];n=0
    def cmd(scan,xy,yaw,goal,proposal):
        nonlocal n
        a=np.array([sign*SPEED if n<MOVE_TICKS else 0.,0.,0.]);n+=1;trace.put("command",a);return a
    def poses(tick,xy,yaw):trace.pose(tick,xy,yaw);p.append((tick,xy.tolist(),yaw))
    def dyn(tick,qpos,qvel,ctrl):
        trace.dynamics(tick,qpos,qvel,ctrl);q=np.asarray(qpos)
        d.append(dict(tick=tick,xy=q[:2].tolist(),z=float(q[2]),upright=float(1.-2.*(q[4]**2+q[5]**2)),speed=float(np.linalg.norm(qvel[:2]))))
    row=old.rollout(model,policy,None,f"reverse_probe_{seed}",seed,"heuristic",goal_override=np.array([3.8,0.]),start_offset_m=.10,initial_yaw_range=.25,
        timeout_s=TIMEOUT,navigation_override=cmd,physics_receipt=phys,pose_audit_observer=poses,dynamics_audit_observer=dyn)
    a=np.asarray(p[0][1]);yaw=p[0][2];forward=np.array([math.cos(yaw),math.sin(yaw)]);right=np.array([-forward[1],forward[0]])
    move=d[min(150,len(d)-1)];delta=np.asarray(move["xy"])-a;final=d[-1]
    row.update(seed=seed,sign=sign,physics=phys,trace=trace.result(),pose_samples=p,dynamics=d,
        signed_progress_m=float(sign*delta@forward),lateral_drift_m=float(delta@right),min_z_m=min(x["z"] for x in d),minimum_upright=min(x["upright"] for x in d),final_horizontal_speed_m_s=final["speed"])
    print(seed,sign,row["status"],phys["native_steps"],round(row["signed_progress_m"],3),round(row["minimum_upright"],3),round(row["final_horizontal_speed_m_s"],3),flush=True)
    return row
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=5);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,[(str(cache.resolve()),s,v) for s in SEEDS for v in (-1,1)]))
    q={}
    for sign in (-1,1):
        r=[x for x in rows if x["sign"]==sign]
        q[str(sign)]=dict(n=len(r),progress_min_m=min(x["signed_progress_m"] for x in r),progress_median_m=float(np.median([x["signed_progress_m"] for x in r])),
            lateral_max_m=max(abs(x["lateral_drift_m"]) for x in r),min_upright=min(x["minimum_upright"] for x in r),
            min_z_m=min(x["min_z_m"] for x in r),max_final_speed_m_s=max(x["final_horizontal_speed_m_s"] for x in r),
            actual_steps=sum(x["physics"]["native_steps"] for x in r),numeric_valid=sum(x["physics"]["numeric_valid"] and not any(x["physics"]["warnings"]) for x in r),
            qualified=sum(x["signed_progress_m"]>=.25 and x["minimum_upright"]>=.85 and x["min_z_m"]>=.19 and x["status"]=="TIMEOUT" and x["final_horizontal_speed_m_s"]<=.10 for x in r))
    (a.out/"reverse_probe_rows.json.gz").write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0));(a.out/"reverse_probe_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    print(json.dumps(q,indent=2))
if __name__=="__main__":main()
