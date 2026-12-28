# SPDX-License-Identifier: Apache-2.0
"""Guarded experimental simultaneous turning/translation on native rescue layouts.

Only current estimated pose, range and the original inflated online map are
available to the candidate. This sector check is not a swept-body certificate.
"""
import argparse,hashlib,json,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_v01 as old,nav_v03 as v3,nav_memory_v64 as v64
from training_public import nav_motion_v67 as v67,nav_clearance_v70 as v70,nav_stall_v73 as v73
from training_public.nav_censor_v82 import CensorTracker,DOMAINS
from training_public.nav_frontier_diagnose_v175 import Audit,map_block,offline_receipt,domain_for,save
from training_public.nav_arc_probe_v178 import VX
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets

DEV=(17901,17905,17909,17913,17917,17900,17903,17902)
TEST=(18001,18005,18009,18013,18017,18021,18025,18029,18000,18004,18003,18002)
CONF=dict(min_heading_rad=.30,max_heading_rad=.70,goal_min_m=.65,sector_n=5,arc_vx_m_s=VX,
          required_progress_u_pairs=2,required_progress_m=.15)
UNSAFE=("FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS")
def gate(b,scan,pos,yaw,target,goal,cmd,reason):
    if reason!="turn" or target is None or cmd[0]!=0 or cmd[1]!=0 or abs(cmd[2])!=v67.CONF["turn_rad_s"]:
        return {"decision":"not_pure_turn"}
    d=target-pos;dist=float(np.linalg.norm(d));theta=float(old.wrap(math.atan2(d[1],d[0])-yaw))
    rec=dict(theta=theta,target_dist_m=dist)
    if not(CONF["min_heading_rad"]<=abs(theta)<=CONF["max_heading_rad"]) or theta*cmd[2]<=0:
        return dict(rec,decision="heading")
    if np.linalg.norm(goal-pos)<=CONF["goal_min_m"]:
        return dict(rec,decision="goal_near")
    if not v73.turn_clear(b,scan,pos,yaw):
        return dict(rec,decision="turn_guard")
    length=min(v67.CONF["advance_check_m"],max(.15,dist))
    sector=[]
    for a in np.linspace(yaw,yaw+theta,CONF["sector_n"]):
        direction=np.array([math.cos(a),math.sin(a)])
        g=bool(v67.segment_clear(b,pos,pos+direction*length))
        live=bool(v67.live_clear(scan,yaw,direction,length))
        nearest=v70.live_distance(scan,yaw,direction,length)
        sector.append(dict(angle=float(a),grid=g,live=live,nearest_m=nearest))
    ok=all(x["grid"] and x["live"] and x["nearest_m"] is not None and x["nearest_m"]>=v67.CONF["minimum_clearance_m"] for x in sector)
    return dict(rec,length_m=length,sector=sector,decision="eligible" if ok else "sector_guard")
class ArcTracker(CensorTracker):
    def __init__(self):
        super().__init__("censor");self.arc_counts=Counter();self.arc_events=[];self.arc_event=None
    def __call__(self,scan,pos,yaw,goal,proposal):
        cmd=super().__call__(scan,pos,yaw,goal,proposal);self.arc_event=None
        if self.previous_reason!="turn":
            return cmd
        b=map_block(self.evidence,self.boundary,self.offsets)
        if b.shape!=self.evidence.shape:raise ValueError("invalid map")
        r=gate(b,scan,pos,yaw,self.target,goal,cmd,self.previous_reason);self.arc_counts[r["decision"]]+=1
        if r["decision"]!="eligible":return cmd
        # Preserve original yaw, leave the original path and all existing commands untouched otherwise.
        result=cmd.copy();result[0]=VX
        self.arc_event=dict(tick=self.tick-1,original_cmd=cmd.tolist(),executed_cmd=result.tolist(),
                            estimated_xy=pos.tolist(),estimated_yaw=yaw,target=self.target.tolist(),goal=goal.tolist(),
                            scan=scan.tolist(),shape=list(b.shape),blocked_hex=np.packbits(b.reshape(-1)).tobytes().hex(),**r)
        self.arc_events.append(self.arc_event)
        self.previous_vx=float(result[0])
        return result

class ArcAudit(Audit):
    def __init__(self,tracker):
        super().__init__(tracker);self.root=[]
    def dynamics(self,tick,qpos,qvel,ctrl):
        super().dynamics(tick,qpos,qvel,ctrl)
        self.root.append([int(tick),*qpos[:7].tolist(),*qvel[:6].tolist()])
    def control(self,scan,pos,yaw,goal,proposal):
        cmd=super().control(scan,pos,yaw,goal,proposal)
        event=getattr(self.t,"arc_event",None)
        if event is not None:self.rows[-1]["arc_executed"]=True
        return cmd

def native(job):
    cache,seed,split,mode,out=job;cache=Path(cache);out=Path(out);torch.set_num_threads(1)
    rs=seed+1290;boxes,goal=v64.family(seed);model=v3.model_scene(cache,f"v179_{seed}_{mode}",np.c_[boxes,np.zeros(len(boxes))],goal)
    policy=policy_session(cache);tracker=CensorTracker("censor") if mode=="baseline" else ArcTracker()
    audit=ArcAudit(tracker);phys={};domain=domain_for(seed);noise,drop=DOMAINS[domain]
    row=old.rollout(model,policy,None,f"arc_route_{seed}",rs,"heuristic",goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,
        timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=audit.control,physics_receipt=phys,
        range_observer=audit.ranges,pose_audit_observer=audit.pose,dynamics_audit_observer=audit.dynamics)
    row.update(layout_seed=seed,robot_seed=rs,mode=mode,domain=domain,scene_family=("compact","U","stagger","L")[seed%4],
               goal=goal.tolist(),obstacles=boxes.tolist(),physics=phys,trace=audit.trace.result(),rows=audit.rows,
               diagnosis=offline_receipt(boxes,goal,audit.rows),arc_counts=dict(getattr(tracker,"arc_counts",{})),
               arc_events=getattr(tracker,"arc_events",[]),range_counts=dict(audit.range_counts))
    path=out/f"root_{seed}_{mode}.npz";np.savez_compressed(path,root=np.asarray(audit.root,dtype=np.float64))
    row["root_archive"]=path.name;row["root_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    print(split,seed,mode,row["status"],phys["native_steps"],row["goal_error_m"],len(row["arc_events"]),flush=True)
    return row

def summarize(rows,seeds,split):
    pairs=[]
    for s in seeds:
        b=next(r for r in rows if r["layout_seed"]==s and r["mode"]=="baseline")
        a=next(r for r in rows if r["layout_seed"]==s and r["mode"]=="arc")
        pairs.append(dict(seed=s,family=a["scene_family"],base_status=b["status"],arc_status=a["status"],
                          base_goal_error_m=b["goal_error_m"],arc_goal_error_m=a["goal_error_m"],
                          goal_gain_m=b["goal_error_m"]-a["goal_error_m"],base_reached=b["success"],arc_reached=a["success"],
                          base_unsafe=b["status"] in UNSAFE,arc_unsafe=a["status"] in UNSAFE,
                          interventions=len(a["arc_events"]),guard_violations=a["diagnosis"]["forward_guard_violations"]))
    gains=sum(p["arc_reached"] and not p["base_reached"] for p in pairs);loss=sum(p["base_reached"] and not p["arc_reached"] for p in pairs)
    valid=sum(r["physics"]["numeric_valid"] and not any(r["physics"]["warnings"]) for r in rows)
    u=[x for x in pairs if x["family"]=="U"]
    changed=sum(p["goal_gain_m"]>=CONF["required_progress_m"] for p in u)
    # Development admission requires meaningful U progress or an additional physical goal,
    # with no missing old goals/new risks. Independent promotion additionally requires net goals.
    unsafe=sum(p["arc_unsafe"] and not p["base_unsafe"] for p in pairs)
    guard=sum(p["guard_violations"] for p in pairs)
    qualify=valid==len(rows) and unsafe==0 and not any(p["arc_unsafe"] for p in pairs) and loss==0 and guard==0 and (gains>0 or (split=="development" and changed>=CONF["required_progress_u_pairs"]))
    return dict(split=split,seeds=list(seeds),pairs=pairs,gained_goals=gains,lost_goals=loss,
                base_goals=sum(p["base_reached"] for p in pairs),arc_goals=sum(p["arc_reached"] for p in pairs),
                new_unsafe=unsafe,numeric_valid=valid,attempts=len(rows),native_steps=sum(r["physics"]["native_steps"] for r in rows),
                interventions=sum(p["interventions"] for p in pairs),guard_violations=guard,u_progress_gains=changed,
                u_median_goal_gain_m=float(np.median([p["goal_gain_m"] for p in u])),eligible=bool(qualify))
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--split",choices=("development","test"),required=True);p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache);seeds=DEV if a.split=="development" else TEST
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,[(str(cache.resolve()),s,a.split,m,str(a.out.resolve())) for s in seeds for m in ("baseline","arc")]))
    save(a.out/f"{a.split}_rows.json.gz",rows)
    q=summarize(rows,seeds,a.split);(a.out/f"{a.split}_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    print(json.dumps(q,indent=2))
if __name__=="__main__":main()
