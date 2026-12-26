# SPDX-License-Identifier: Apache-2.0
"""Continuous finite-target known-map route with frozen qualified turn adapter."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_motion_model_v11 import advance,choose,load_model,rot,yaw,wrap,target_cmd
from training_public.terrain_turn_route_v11 import RouteProbe,CollisionStop,trial as old_trial,stats
from training_public import terrain_obstacle_route_v09 as v9
from training_public import terrain_obstacle_route_v10 as v10
CONFIG=Path(__file__).with_name("terrain_continuous_route_v12.json")
GOAL=np.array([3.65,0.])
class Stop(Exception):pass
class GuardProbe(RouteProbe):
    def advance(self):
        super().advance()
        d=self.data
        if abs(d.qpos[1])>.8 or not(-.5<d.qpos[0]<4.9):raise Stop("EXIT")
        if self.t>15 and (d.xmat[self.base,8]<.55 or d.qpos[2]<.19):raise Stop("FALL")
        if self.substeps>=17000:raise Stop("TIMEOUT")

def simplify(start,path,blocked):
    if not path:return []
    # Maximal line-of-sight segments; waypoint list does not require stops at
    # each 5 cm lattice node.
    out=[];p=np.asarray(start);i=0
    while i<len(path):
        j=i
        for k in range(i,len(path)):
            if not v10.clear(p,path[k],blocked):break
            j=k
        if np.linalg.norm(path[j]-p)<.03 and j+1<len(path):j+=1
        q=np.asarray(path[j])
        if not v10.clear(p,q,blocked):return []
        if np.linalg.norm(q-p)>=.03:out.append(q);p=q
        i=j+1
    return out
def world_guard(e,cmd):
    # Integrate measured lateral velocity over .25 s to keep commands inward.
    # This is a command constraint, not a guaranteed swept-volume bound.
    psi=yaw(e);v=rot(psi)@np.asarray(cmd[:2]);projected=float(e.data.qpos[1]+.25*e.data.qvel[1])
    v[1]=np.clip(v[1],(-.58-projected)/.45,(.58-projected)/.45);v[1]=np.clip(v[1],-.30,.30)
    return np.r_[np.clip(rot(psi).T@v,[-.20,-.35],[.72,.35]),cmd[2]]
def execute(e,cmd,trace,phase,n=10):
    _,rows=advance(e,cmd,n)
    trace.extend([[float(e.data.time)-(len(rows)-1-i)*.02,*r,phase] for i,r in enumerate(rows)])
    return rows
def turn(e,heading,predict,trace):
    origin=e.data.qpos[:2].copy();good=0
    for _ in range(14):
        wanted=target_cmd("turn",e,origin,heading,heading)
        cmd=world_guard(e,choose(e,wanted,predict,"predictive"))
        rows=execute(e,cmd,trace,"TURN")
        for r in rows:
            err=abs(wrap(heading-r[2]));drift=np.linalg.norm(np.asarray(r[:2])-origin)
            good=good+1 if err<.15 and drift<.26 and r[3]<.16 and r[4]>.91 else 0
        if good>=15:return True
    return False
def brake(e,heading,trace):
    origin=e.data.qpos[:2].copy();stable=0
    for _ in range(9):
        cmd=target_cmd("brake",e,origin,heading,heading)
        rows=execute(e,cmd,trace,"BRAKE")
        for r in rows:
            good=r[3]<.15 and abs(wrap(heading-r[2]))<.23 and np.linalg.norm(np.asarray(r[:2])-origin)<.30 and r[4]>.91
            stable=stable+1 if good else 0
        if stable>=15:return True
    return False
def travel(e,start,target,stop,p,trace):
    d=target-start;length=float(np.linalg.norm(d))
    if length<.03:return True
    f=d/length;n=np.array([-f[1],f[0]]);heading=math.atan2(f[1],f[0]);best=-np.inf;stalled=0
    for _ in range(35):
        delta=e.data.qpos[:2]-start;along=float(delta@f);cross=float(delta@n);remain=length-along;speed=float(e.data.qvel[:2]@f)
        # Braking distance includes measured forward momentum + small goal margin.
        trigger=p["brake_base"]+max(0.,speed)*p["brake_time"]
        if stop and remain<=trigger and abs(cross)<p["cross_tol"]:return brake(e,heading,trace) and np.linalg.norm(e.data.qpos[:2]-target)<.26
        if not stop and remain<.10 and abs(cross)<p["cross_tol"]:return True
        if along>best+.015:best=along;stalled=0
        else:stalled+=1
        if stalled>=10:return False
        psi=yaw(e);err=wrap(heading-psi)
        # Keep useful gait velocity until braking; avoid low-speed dead zone.
        velocity=np.clip(p["speed"]*(1.-min(.6,abs(err))),.32,p["speed"])
        world=f*velocity+n*np.clip(-1.8*cross-.20*float(e.data.qvel[:2]@n),-.22,.22)
        cmd=np.r_[rot(psi).T@world,np.clip(2.*err,-.65,.65)]
        execute(e,world_guard(e,cmd),trace,"WALK")
    return False
def case(cache,path,predict,seed,p):
    e=GuardProbe(cache,"fixed" if seed%2==0 else "irregular",path);e.reset(seed=seed);e.substeps=0
    blocked=v10.blocked_map(.35,.235,.54,boxes=v9.BOXES)
    trace=[];events=[];status="TIMEOUT";segments=0;last_heading=None
    try:
        execute(e,[.15,0,0],trace,"WARMUP",30)
        points=simplify(e.data.qpos[:2].copy(),v10.route(e.data.qpos[:2],GOAL,blocked),blocked)
        if not points:raise Stop("NO_PATH")
        events.append({"event":"PLAN","points":[x.tolist() for x in points]})
        for i,target in enumerate(points):
            start=e.data.qpos[:2].copy();delta=target-start;dist=float(np.linalg.norm(delta))
            if dist<.06:continue
            heading=math.atan2(delta[1],delta[0])
            # Recheck actual line from previous braking pose. Do not drive across
            # known blocked cells to rescue missed point.
            if not v10.clear(start,target,blocked):raise Stop("LOST_CLEARANCE")
            if abs(wrap(heading-yaw(e)))>p["turn_threshold"]:
                if last_heading is not None and np.linalg.norm(e.data.qvel[:2])>.16:
                    if not brake(e,last_heading,trace):raise Stop("BRAKE_TIMEOUT")
                if not turn(e,heading,predict,trace):raise Stop("TURN_TIMEOUT")
            start=e.data.qpos[:2].copy()
            if not v10.clear(start,target,blocked):raise Stop("LOST_CLEARANCE")
            # Heading after actual turn remains controlled during the straight.
            delta=target-start
            if np.linalg.norm(delta)<.06:continue
            actual_heading=math.atan2(delta[1],delta[0]);next_heading=actual_heading if i+1==len(points) else math.atan2(points[i+1][1]-target[1],points[i+1][0]-target[0])
            stop=i+1==len(points) or abs(wrap(next_heading-actual_heading))>p["turn_threshold"]
            if not travel(e,start,target,stop,p,trace):raise Stop("WAYPOINT_MISS")
            segments+=1;last_heading=actual_heading;events.append({"event":"WAYPOINT","target":target.tolist(),"xy":e.data.qpos[:2].tolist(),"stop":stop})
        status="SUCCESS" if np.linalg.norm(e.data.qpos[:2]-GOAL)<.22 else "FINAL_MISS"
    except CollisionStop:status="CONTACT"
    except Stop as ex:status=str(ex)
    return {"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","status":status,"success":status=="SUCCESS","native_substeps":e.substeps,"sim_time_s":float(e.data.time),"segments":segments,"final_xy":e.data.qpos[:2].tolist(),"obstacle_peak_force_N":e.peak_force,"events":events,"trace":trace}
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--cache",type=Path,default=ROOT/".asset_cache");q.add_argument("--reference-cache",type=Path,required=True);q.add_argument("--output",type=Path,required=True)
    a=q.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache);d=json.loads(CONFIG.read_text());a.output.mkdir(parents=True,exist_ok=False)
    with np.load(ROOT/"models/terrain_motion_model_v11.npz",allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    predict=load_model(w);rep={"scope":"native v12 finite geometric route, original boxes/no push, fixed learned turn adapter, ideal pose; no default change","config":d,"dev":[]}
    def save(): (a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
    for p in d["candidates"]:
        rows=[case(cache,path,predict,s,p) for s in d["development"]];rep["dev"].append({"params":p,"summary":stats(rows),"trials":rows});print("dev",p,stats(rows),flush=True);save()
    selected=max(rep["dev"],key=lambda r:(r["summary"]["success"],-r["summary"]["contacts"],-r["summary"]["exits"],-r["summary"]["falls"],sum(t["final_xy"][0] for t in r["trials"])))["params"];rep["selected"]=selected
    for split in ("validation","test"):
        rep[split]={}
        for arm in ("v11","v12"):
            rows=[old_trial((cache,path,s,"turn_only",w,True)) if arm=="v11" else case(cache,path,predict,s,selected) for s in d[split]]
            rep[split][arm]={"summary":stats(rows),"trials":rows};print(split,arm,stats(rows),flush=True);save()
        a1,b1=rep[split]["v12"]["trials"],rep[split]["v11"]["trials"]
        rep[split+"_gate"]=stats(a1)["success"]>stats(b1)["success"] and all(stats([r for r in a1 if r["terrain"]==m])[k]<=stats([r for r in b1 if r["terrain"]==m])[k] for m in ("fixed","irregular") for k in ("contacts","falls","exits"))
        save()
if __name__=="__main__":main()
