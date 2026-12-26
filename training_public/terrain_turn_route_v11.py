# SPDX-License-Identifier: Apache-2.0
"""Compose frozen turn-only command adapter with unchanged straight/zero-gait stops.
Independent sequential skill check, then diagnostic original obstacle route only if
the learned sequence qualifies. Known map and ideal pose; no perturbation.
"""
import argparse,json,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch,mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_envelope_v10 import Probe,digest
from training_public.terrain_motion_model_v11 import advance,create,choose,load_model,rot,yaw,wrap,target_cmd,H
from training_public import terrain_residual as residual
from training_public import terrain_obstacle_route_v09 as v9
from training_public import terrain_obstacle_route_v10 as v10

SEQUENCE=list(range(12600,12612)); ROUTE=list(range(12700,12708))
class CollisionStop(Exception):pass
class RouteProbe(Probe):
    def __init__(self,cache,mode,path):
        old=residual.make_model;residual.make_model=v9.tall_model
        try:super().__init__(cache,mode,path)
        finally:residual.make_model=old
        self.obs_ids={mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,f"route_tall_{i}") for i in range(len(v9.BOXES))}
        if -1 in self.obs_ids:raise ValueError("missing original obstacle")
        self.contact=False;self.peak_force=0.
    def advance(self):
        m,d=self.model,self.data;ob=self.reference_observation();raw=self.reference_action(ob)
        self.reference_last=raw.astype(np.float32).copy();mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped.copy()
        target=np.clip(DEFAULT+RC["action_scale_rad"]*mapped,self.lo_lim,self.hi_lim)
        for _ in range(DECIMATION):
            vel=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*vel
            effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
            lo=np.clip(-effort*(1+vel/limit),-effort,0.);hi=np.clip(effort*(1-vel/limit),0.,effort)
            d.ctrl[self.aids]=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d);self.substeps+=1
            for i,c in enumerate(d.contact[:d.ncon]):
                a,b=int(c.geom1),int(c.geom2)
                if (a in self.obs_ids)^(b in self.obs_ids):
                    other=b if a in self.obs_ids else a
                    if int(m.geom_bodyid[other])!=0:
                        f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);self.peak_force=max(self.peak_force,float(f[0]))
                        if f[0]>1.:self.contact=True;raise CollisionStop()
        self.t+=1

def segment(e,kind,heading,distance,predict,arm,bound,trace):
    origin=e.data.qpos[:2].copy();start=e.substeps;stable=0;peak=0.;minup=1.;status="TIMEOUT";commands=[]
    for k in range({"turn":14,"straight":18,"brake":9}[kind]):
        p=rot(heading).T@(e.data.qpos[:2]-origin);psi=yaw(e);err=wrap(heading-psi)
        if kind=="straight":
            world=rot(heading)@np.array([np.clip(1.5*(distance-p[0]),-.2,.64),np.clip(-1.6*p[1],-.24,.24)])
            wanted=np.clip(np.r_[rot(psi).T@world,np.clip(1.9*err,-.8,.8)],[-.25,-.35,-.85],[.72,.35,.85])
        else:wanted=target_cmd(kind,e,origin,heading,heading)
        cmd=choose(e,wanted,predict,"predictive" if kind=="turn" and arm=="turn_only" else "baseline")
        commands.append(cmd.tolist())
        try:_,rows=advance(e,cmd)
        except CollisionStop:status="CONTACT";break
        for ir,row in enumerate(rows):
            trace.append([float(e.data.time)-(len(rows)-1-ir)*.02,*row,kind])
            local=rot(heading).T@(np.asarray(row[:2])-origin);angle=abs(wrap(heading-row[2]));peak=max(peak,float(np.linalg.norm(local)));minup=min(minup,row[4])
            if kind=="straight":good=abs(local[0]-distance)<.14 and abs(local[1])<.16 and angle<.23 and row[3]<.16
            elif kind=="turn":good=angle<.15 and peak<.26 and row[3]<.16
            else:good=angle<.23 and peak<.30 and row[3]<.15
            stable=stable+1 if good and row[4]>.91 else 0
        if minup<.55:status="FALL";break
        if any(abs(r[1])>bound or r[0]<-.5 or r[0]>4.9 for r in rows):status="EXIT";break
        if stable>=15:status="SUCCESS";break
        if peak>1.8:status="EXCESS_TRAVEL";break
    return {"primitive":kind,"status":status,"native_substeps":e.substeps-start,"peak_travel_m":peak,
       "yaw_error_rad":abs(wrap(heading-yaw(e))),"final_xy":e.data.qpos[:2].tolist(),"final_speed_mps":float(np.linalg.norm(e.data.qvel[:2])),"commands":commands}
def trial(item):
    cache,path,seed,arm,weights,obstacles=item;torch.set_num_threads(1);predict=load_model(weights)
    mode="fixed" if seed%2==0 else "irregular"
    if obstacles:
        e=RouteProbe(cache,mode,path);e.reset(seed=seed);e.substeps=0
    else:e=create(cache,path,seed)
    trace=[];events=[];bound=.8 if obstacles else 1.2;status="TIMEOUT"
    try:advance(e,[.15,0,0],30)
    except CollisionStop:status="CONTACT"
    if not obstacles:
        heading=yaw(e)+(.55 if seed%2==0 else -.55)
        for kind in ("turn","straight","brake"):
            q=segment(e,kind,heading,.55,predict,arm,bound,trace);events.append(q);status=q["status"]
            if status!="SUCCESS":break
    else:
        blocked=v10.blocked_map(.35,.235,.54,boxes=v9.BOXES);goal=np.array([3.65,0.])
        for i in range(16):
            if getattr(e,"contact",False):status="CONTACT";break
            p=e.data.qpos[:2].copy()
            if np.linalg.norm(goal-p)<.20:status="SUCCESS";break
            route=v10.route(p,goal,blocked)
            if not route:status="NO_PATH";break
            target=route[min(1,len(route)-1)]
            for q in route[1:]:
                if np.linalg.norm(q-p)>.65 or not v10.clear(p,q,blocked):break
                target=q
            delta=target-p;dist=float(np.linalg.norm(delta))
            if dist<.08:status="STALL";break
            heading=math.atan2(delta[1],delta[0])
            q=segment(e,"turn",heading,0,predict,arm,bound,trace);events.append({"target":target.tolist(),**q})
            if q["status"]!="SUCCESS":status=q["status"];break
            p=e.data.qpos[:2].copy();delta=target-p;dist=float(np.linalg.norm(delta))
            if dist<.08:continue
            # Heading stays at the pre-turn goal. Use actual projected distance
            # rather than teleporting to the path point.
            along=float(delta@np.array([math.cos(heading),math.sin(heading)]))
            if along<.08:status="STALL";break
            q=segment(e,"straight",heading,min(.60,along),predict,arm,bound,trace);events.append({"target":target.tolist(),**q})
            if q["status"]!="SUCCESS":status=q["status"];break
            q=segment(e,"brake",heading,0,predict,arm,bound,trace);events.append(q)
            if q["status"]!="SUCCESS":status=q["status"];break
        else:status="TIMEOUT"
        if status=="TIMEOUT" and np.linalg.norm(goal-e.data.qpos[:2])<.20:status="SUCCESS"
    return {"seed":seed,"terrain":mode,"arm":arm,"obstacles":obstacles,"status":status,"success":status=="SUCCESS",
        "native_substeps":e.substeps,"sim_time_s":float(e.data.time),"final_xy":e.data.qpos[:2].tolist(),
        "obstacle_peak_force_N":getattr(e,"peak_force",0.),"events":events,"trace":trace}
def stats(rows):return {"n":len(rows),"success":sum(x["success"] for x in rows),"falls":sum(x["status"]=="FALL" for x in rows),
    "exits":sum(x["status"]=="EXIT" for x in rows),"contacts":sum(x["status"]=="CONTACT" for x in rows),
    "statuses":{k:sum(r["status"]==k for r in rows) for k in sorted({r["status"] for r in rows})}}
def run(cache,ref,source,gate_source,out,workers):
    assert json.loads((gate_source/"report.json").read_text())["isolated_turn_gate"],"isolated turn gate did not pass"
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    with np.load(source/"motion_model.npz",allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    report={"scope":"fresh unchanged geometry no-push diagnostic, sequential gate before obstacle test, ideal odometry known map; not hardware or promoted safety","sequence_seeds":SEQUENCE,"route_seeds":ROUTE,"sequence":{}}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for arm in ("baseline","turn_only"):
            rows=list(pool.map(trial,[(cache,path,s,arm,w,False) for s in SEQUENCE]))
            report["sequence"][arm]={"summary":stats(rows),"trials":rows};print("sequence",arm,stats(rows),flush=True)
        b=report["sequence"]["baseline"]["summary"];c=report["sequence"]["turn_only"]["summary"]
        report["sequence_gate"]=c["success"]>=6 and c["falls"]<=b["falls"] and c["exits"]<=b["exits"]
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        if report["sequence_gate"]:
            report["route"]={}
            for arm in ("baseline","turn_only"):
                rows=list(pool.map(trial,[(cache,path,s,arm,w,True) for s in ROUTE]))
                report["route"][arm]={"summary":stats(rows),"trials":rows};print("route",arm,stats(rows),flush=True)
                (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        report["promotion"]=False
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--source",type=Path,required=True);p.add_argument("--gate-source",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=2);a=p.parse_args();run(a.cache,a.reference_cache,a.source,a.gate_source,a.output,a.workers)
