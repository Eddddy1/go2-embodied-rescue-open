# SPDX-License-Identifier: Apache-2.0
"""Native diagnosis of grid-feasible U-shaped rescue navigation timeouts.
No truth is exposed to navigation. Physical goals and guards unchanged.
"""
import argparse,gzip,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from training_public import nav_v01 as old,nav_v03 as v3,nav_memory_v64 as v64,nav_clearance_v70 as v70,nav_motion_v67 as v67,nav_stall_v73 as v73
from training_public.nav_censor_v82 import CensorTracker,DOMAINS
from training_public.rescue_marker_motion_v166 import Trace
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets

DEV=tuple([17501+4*i for i in range(8)]+[17500,17504,17503,17502])
TEST=tuple([17701+4*i for i in range(8)]+[17700,17704,17703,17707,17702,17706,17708,17712])
def domain_for(seed):return "extreme" if (seed//4)%2 else "nominal"
def map_block(evidence,boundary,offsets):
    """Pure reconstruction of the original .55 m inflated map."""
    occ=evidence>=v64.CONF["hit_threshold"];b=np.array(boundary,copy=True,dtype=bool)
    ny,nx=b.shape;y,x=np.where(occ)
    for dy,dx in offsets:
        yy=y+dy;xx=x+dx;v=(yy>=0)&(yy<ny)&(xx>=0)&(xx<nx);b[yy[v],xx[v]]=True
    return b

class Audit:
    def __init__(self,tracker):
        self.t=tracker;self.trace=Trace();self.rows=[];self.maps=[];self.map_ticks=[];self.actual={}
        self.scans={};self.range_counts=Counter()
    def ranges(self,clean,noisy,drop,pos,yaw):
        self.trace.ranges(clean,noisy,drop,pos,yaw)
        self.scans[self.t.tick]=(np.array(clean,copy=True),np.array(noisy,copy=True),np.array(drop,copy=True))
        self.range_counts["frames"]+=1;self.range_counts["dropout"]+=int(np.sum(drop))
    def pose(self,tick,p,yaw):
        self.trace.pose(tick,p,yaw);self.actual[int(tick)]=(np.array(p,copy=True),float(yaw))
    def dynamics(self,tick,qpos,qvel,ctrl):
        self.trace.dynamics(tick,qpos,qvel,ctrl)
    def control(self,scan,pos,yaw,goal,proposal):
        cmd=self.t(scan,pos,yaw,goal,proposal);self.trace.put("command",cmd);tick=self.t.tick-1
        target=self.t.target
        reason=self.t.previous_reason
        b=map_block(self.t.evidence,self.t.boundary,self.t.offsets)
        start=old.cell(pos);valid=0<=start[0]<b.shape[0] and 0<=start[1]<b.shape[1]
        target_theta=None;target_dist=None;target_grid=None;target_live=None
        if target is not None:
            g=v73.target_geometry(b,scan,pos,yaw,target)
            if g:target_theta=g["theta"];target_grid=g["grid"];target_live=g["live"];target_dist=float(np.linalg.norm(target-pos))
        actual=self.actual.get(tick);effgoal=np.asarray(getattr(self.t,"effective_goal",goal))
        nearest=v70.live_distance(scan,yaw,np.array([1.,0.]),0.)
        row=dict(tick=tick,odom_xy=pos.tolist(),odom_yaw=yaw,actual_xy=None if actual is None else actual[0].tolist(),
            actual_yaw=None if actual is None else actual[1],cmd=cmd.tolist(),reason=reason,
            target=None if target is None else target.tolist(),target_theta=target_theta,target_dist_m=target_dist,target_grid=target_grid,target_live=target_live,
            original_goal_dist_m=float(np.linalg.norm(goal-pos)),effective_goal=effgoal.tolist(),path_cells=len(self.t.path),
            known_free=int(np.sum(self.t.evidence<0)),occupied=int(np.sum(self.t.evidence>=v64.CONF["hit_threshold"])),
            unknown=int(np.sum(self.t.evidence==0)),start_blocked=bool(not valid or b[start]),turn_safe=v73.turn_clear(b,scan,pos,yaw),
            nearest_measured_m=nearest,active_recovery=bool(getattr(self.t,"recovery_active",False)))
        # Pure audit for actual command; no obstacle-truth inputs.
        if cmd[0]>0:
            direction=np.array([math.cos(yaw),math.sin(yaw)])
            length=v67.CONF["advance_check_m"]
            if target is not None:length=min(length,max(.15,np.linalg.norm(target-pos)))
            row["forward_grid"]=v67.segment_clear(b,pos,pos+direction*length)
            row["forward_live"]=v67.live_clear(scan,yaw,direction,length)
        self.rows.append(row)
        # Keep exact online map and original range receipt at fixed 1 s intervals and first changed failure reason.
        if tick%10==0 or (tick>0 and reason!=self.rows[-2]["reason"] and reason in ("blocked","no_path","no_target")):
            clean,noisy,drop=self.scans[tick];assert np.array_equal(scan,noisy)
            row.update(map_index=len(self.maps),path=[[int(y),int(x)] for y,x in self.t.path])
            self.maps.append((self.t.evidence.copy(),clean,noisy,drop));self.map_ticks.append(tick)
        return cmd

def offline_receipt(boxes,goal,rows):
    # Offline only: exact known boxes, actual physical pose and actual goal.
    if not rows:return {}
    initial=rows[0]["actual_xy"];final=rows[-1]["actual_xy"]
    a=v70.offline_path(boxes,goal,np.asarray(initial),v70.CONF["hard_radius_m"]) if initial is not None else None
    z=v70.offline_path(boxes,goal,np.asarray(final),v70.CONF["hard_radius_m"]) if final is not None else None
    dist=[np.linalg.norm(np.asarray(r["actual_xy"])-goal) for r in rows if r["actual_xy"] is not None]
    odom=[np.linalg.norm(np.asarray(r["actual_xy"])-np.asarray(r["odom_xy"])) for r in rows if r["actual_xy"] is not None]
    last=rows[-50:]
    return dict(oracle_start_path_m=a,oracle_last_path_m=z,min_actual_goal_dist_m=float(min(dist)),last_actual_goal_dist_m=float(dist[-1]),
        max_odom_xy_error_m=float(max(odom)),last_odom_xy_error_m=float(odom[-1]),last50_reasons=dict(Counter(r["reason"] for r in last)),
        all_reasons=dict(Counter(r["reason"] for r in rows)),last50_displacement_m=float(np.linalg.norm(np.asarray(last[-1]["odom_xy"])-np.asarray(last[0]["odom_xy"]))),
        blocked_start_ticks=sum(r["start_blocked"] for r in rows),forward_guard_violations=sum((not r.get("forward_grid",True) or not r.get("forward_live",True)) for r in rows),
        zero_cmd_ticks=sum(np.linalg.norm(r["cmd"])<1e-9 for r in rows),last50_safe_turn_ticks=sum(r["turn_safe"] for r in last))

def native(job):
    cache,seed,split,mode,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1)
    rs=seed+1290;boxes,goal=v64.family(seed);model=v3.model_scene(cache,f"v175_{seed}_{mode}",np.c_[boxes,np.zeros(len(boxes))],goal)
    policy=policy_session(cache)
    if mode=="baseline":tracker=CensorTracker("censor")
    else:
        from training_public.nav_heading_cost_v176 import HeadingCostTracker
        tracker=HeadingCostTracker()
    audit=Audit(tracker);physical={};domain=domain_for(seed);noise,drop=DOMAINS[domain]
    row=old.rollout(model,policy,None,f"frontier_{seed}",rs,"heuristic",goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,
        timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=audit.control,physics_receipt=physical,
        range_observer=audit.ranges,pose_audit_observer=audit.pose,dynamics_audit_observer=audit.dynamics)
    row.update(layout_seed=seed,robot_seed=rs,mode=mode,domain=domain,scene_family=("compact","U","stagger","L")[seed%4],
        goal=goal.tolist(),obstacles=boxes.tolist(),physics=physical,trace=audit.trace.result(),rows=audit.rows,range_counts=dict(audit.range_counts),
        diagnosis=offline_receipt(boxes,goal,audit.rows),interventions=dict(tracker.interventions),executed=dict(tracker.executed),audit=dict(tracker.audit),
        speed_counts=dict(tracker.speed_counts),plans=tracker.plans,no_path=tracker.no_path,
        recovery_events=getattr(tracker,"recovery_events",[]),heading_plans=getattr(tracker,"heading_plans",[]))
    if audit.maps:
        ev,cr,nr,dp=zip(*audit.maps);path=out/f"map_{seed}_{mode}.npz"
        np.savez_compressed(path,ticks=audit.map_ticks,evidence=np.asarray(ev,dtype=np.int16),clean=cr,noisy=nr,drop=dp,boundary=tracker.boundary,offsets=tracker.offsets)
        row["map_archive"]=path.name
    save(out/f"part_{seed}_{mode}.json.gz",row)
    print(split,seed,mode,row["status"],physical["native_steps"],row["diagnosis"]["last50_reasons"],row["diagnosis"]["last50_displacement_m"],flush=True)
    return row

def json_scalar(obj):
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,np.ndarray):return obj.tolist()
    raise TypeError(type(obj).__name__)
def save(path,rows):path.write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"),allow_nan=False,default=json_scalar)+"\n").encode(),mtime=0))
def read(path):return json.loads(gzip.open(path,"rt").read())
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--split",choices=("diagnostic","development","test"),required=True);p.add_argument("--workers",type=int,default=5);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    seeds=TEST if a.split=="test" else DEV
    modes=("baseline",) if a.split=="diagnostic" else ("baseline","candidate") if a.split=="test" else ("candidate",)
    jobs=[(str(cache.resolve()),seed,a.split,mode,str(a.out.resolve())) for seed in seeds for mode in modes]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    save(a.out/f"{a.split}_rows.json.gz",rows)
    for r in rows:(a.out/f"part_{r['layout_seed']}_{r['mode']}.json.gz").unlink()
    print("finished",a.split,len(rows),sum(r["physics"]["native_steps"] for r in rows),flush=True)
if __name__=="__main__":main()
