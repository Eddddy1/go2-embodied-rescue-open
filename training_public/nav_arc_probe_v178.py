# SPDX-License-Identifier: Apache-2.0
"""Native flat qualification of simultaneous positive vx and yaw.
Fixed predeclared stimulus only; no rescue-route or hardware claim.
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

SEEDS=tuple(range(17800,17808));VX=.18;W=.8;MOVE_TICKS=30;TIMEOUT=4.5
LOCK={"seeds":list(SEEDS),"vx_m_s":VX,"yaw_rad_s":W,"move_s":3.,"stop_s":1.5,
      "minimum_signed_yaw_ratio":.90,"minimum_added_forward_m":.08,
      "minimum_upright":.85,"minimum_base_m":.19,"maximum_final_speed_m_s":.10,
      "required_paired_qualifications":8}
def yaw_from_q(q):
    w,x,y,z=q[3:7]
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def integrated_motion(samples, count=151):
    q=np.asarray([s["qpos"] for s in samples[:count]],dtype=float)
    yaw=np.unwrap([yaw_from_q(x) for x in q])
    mid=(yaw[1:]+yaw[:-1])/2
    delta=np.diff(q[:,:2],axis=0)
    forward=delta[:,0]*np.cos(mid)+delta[:,1]*np.sin(mid)
    lateral=-delta[:,0]*np.sin(mid)+delta[:,1]*np.cos(mid)
    return dict(yaw_rad=float(yaw[-1]-yaw[0]),forward_m=float(forward.sum()),
                lateral_m=float(lateral.sum()),absolute_lateral_m=float(np.abs(lateral).sum()),
                travel_m=float(np.linalg.norm(delta,axis=1).sum()))

def native(job):
    cache,seed,arc=job;cache=Path(cache);torch.set_num_threads(1)
    sign=1 if seed%2==0 else -1
    model=v3.model_scene(cache,f"arc_probe_{seed}_{arc}",np.empty((0,6)),np.array([3.8,0.]))
    policy=policy_session(cache);phys={};trace=Trace();samples=[];commands=[];n=0
    def cmd(scan,xy,yaw,goal,proposal):
        nonlocal n
        a=np.array([VX if arc else 0.,0.,sign*W]) if n<MOVE_TICKS else np.zeros(3)
        commands.append(a.tolist());n+=1;trace.put("command",a);return a
    def dyn(tick,qpos,qvel,ctrl):
        trace.dynamics(tick,qpos,qvel,ctrl)
        samples.append(dict(tick=tick,qpos=qpos.tolist(),qvel=qvel.tolist(),ctrl=ctrl.tolist()))
    row=old.rollout(model,policy,None,f"arc_probe_{seed}",seed,"heuristic",goal_override=np.array([3.8,0.]),start_offset_m=.10,initial_yaw_range=.25,
        timeout_s=TIMEOUT,navigation_override=cmd,physics_receipt=phys,dynamics_audit_observer=dyn)
    last=samples[-1];motion=integrated_motion(samples);stop=integrated_motion(samples,len(samples))
    row.update(seed=seed,arc=arc,sign=sign,physics=phys,trace=trace.result(),commands=commands,samples=samples,
               motion=motion,whole_motion=stop,
               min_z_m=min(s["qpos"][2] for s in samples),
               minimum_upright=min(1.-2.*(s["qpos"][4]**2+s["qpos"][5]**2) for s in samples),
               final_horizontal_speed_m_s=float(np.linalg.norm(last["qvel"][:2])),
               final_yaw_speed_rad_s=float(abs(last["qvel"][5])))
    print(seed,arc,row["status"],phys["native_steps"],round(motion["yaw_rad"],3),round(motion["forward_m"],3),flush=True)
    return row

def safe(r):
    return (r["status"]=="TIMEOUT" and r["physics"]["numeric_valid"] and not any(r["physics"]["warnings"])
            and len(r["samples"])>=224 and r["minimum_upright"]>=LOCK["minimum_upright"]
            and r["min_z_m"]>=LOCK["minimum_base_m"] and r["final_horizontal_speed_m_s"]<=LOCK["maximum_final_speed_m_s"])
def summarize(rows):
    pairs=[]
    for s in SEEDS:
        b=next(r for r in rows if r["seed"]==s and not r["arc"])
        a=next(r for r in rows if r["seed"]==s and r["arc"])
        base=b["sign"]*b["motion"]["yaw_rad"]; arc=a["sign"]*a["motion"]["yaw_rad"]
        gain=a["motion"]["forward_m"]-b["motion"]["forward_m"]
        ratio=arc/base if base>1e-6 else None
        qualification=bool(safe(b) and safe(a) and ratio is not None and ratio>=LOCK["minimum_signed_yaw_ratio"]
                           and gain>=LOCK["minimum_added_forward_m"])
        pairs.append(dict(seed=s,sign=a["sign"],yaw_base_rad=base,yaw_arc_rad=arc,yaw_ratio=ratio,
                         forward_base_m=b["motion"]["forward_m"],forward_arc_m=a["motion"]["forward_m"],added_forward_m=gain,
                         lateral_base_m=b["motion"]["absolute_lateral_m"],lateral_arc_m=a["motion"]["absolute_lateral_m"],
                         base_safe=bool(safe(b)),arc_safe=bool(safe(a)),qualified=qualification))
    return dict(lock=LOCK,paired=pairs,qualified=sum(p["qualified"] for p in pairs),
                eligible=sum(p["qualified"] for p in pairs)>=LOCK["required_paired_qualifications"],
                actual_steps=sum(r["physics"]["native_steps"] for r in rows),
                numeric_valid=sum(r["physics"]["numeric_valid"] and not any(r["physics"]["warnings"]) for r in rows),
                n=len(rows),
                minimum_upright=min(r["minimum_upright"] for r in rows),
                min_z_m=min(r["min_z_m"] for r in rows),
                max_final_speed_m_s=max(r["final_horizontal_speed_m_s"] for r in rows),
                max_final_yaw_rad_s=max(r["final_yaw_speed_rad_s"] for r in rows))
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=5);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    (a.out/"protocol.json").write_text(json.dumps(LOCK,indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,[(str(cache.resolve()),s,k) for s in SEEDS for k in (False,True)]))
    q=summarize(rows)
    (a.out/"arc_probe_rows.json.gz").write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
    (a.out/"arc_probe_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    print(json.dumps(q,indent=2))
if __name__=="__main__":main()
