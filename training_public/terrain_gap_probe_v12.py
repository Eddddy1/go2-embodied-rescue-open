# SPDX-License-Identifier: Apache-2.0
"""Isolated native gap-traversal feasibility probe in original v09 scene.

Initial pose placed at the entrance of one gap, not an end-to-end route replay.
No resets or pose assignments after the trial begins. Exact tall colliders and
world body-axis corridor clearance, checked at each 2 ms substep.
"""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_turn_route_v11 import RouteProbe,CollisionStop
from training_public.terrain_motion_model_v11 import yaw,rot,wrap
from training_public import terrain_obstacle_route_v09 as v9

SEEDS=list(range(13800,13804))
class ClearanceStop(Exception):pass
class GapProbe(RouteProbe):
    def advance(self):
        m,d=self.model,self.data
        ob=self.reference_observation();raw=self.reference_action(ob)
        self.reference_last=raw.astype(np.float32).copy();mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped.copy()
        target=np.clip(DEFAULT+RC["action_scale_rad"]*mapped,self.lo_lim,self.hi_lim)
        for _ in range(DECIMATION):
            v=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*v
            effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
            lo=np.clip(-effort*(1+v/limit),-effort,0.);hi=np.clip(effort*(1-v/limit),0.,effort)
            d.ctrl[self.aids]=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d);self.substeps+=1;mujoco.mj_kinematics(m,d)
            # conservative transformed body collision AABB, includes feet
            lb,ub=self.envelope.bounds(d);edge=max(abs(lb[1]),abs(ub[1]));self.max_edge=max(self.max_edge,float(edge))
            for i,c in enumerate(d.contact[:d.ncon]):
                a,b=int(c.geom1),int(c.geom2)
                if (a in self.obs_ids)^(b in self.obs_ids):
                    q=b if a in self.obs_ids else a
                    if m.geom_bodyid[q]!=0:
                        force=np.zeros(6);mujoco.mj_contactForce(m,d,i,force);self.peak_force=max(self.peak_force,float(force[0]))
                        if force[0]>1.:raise CollisionStop
            if edge>.8:raise ClearanceStop
        self.t+=1

def trial(item):
    cache,path,seed,obstacle,side=item;torch.set_num_threads(1)
    e=GapProbe(cache,"fixed" if seed%2==0 else "irregular",path);e.reset(seed=seed);e.substeps=0
    d=e.data;m=e.model;cx,cy,hx,hy,hz=v9.BOXES[obstacle]
    gap_edge=cy+side*hy;outer=side*.8;center=(gap_edge+outer)/2
    # Explicit initial condition, not route progress. Entire pose is set before first native step.
    d.qpos[:3]=[cx-hx-.57,center,.34];d.qpos[3:7]=[1.,0.,0.,0.];d.qpos[e.qa]=DEFAULT;d.qvel[:]=0
    d.ctrl[:]=0;d.xfrc_applied[:]=0;mujoco.mj_forward(m,d)
    e.reference_last[:]=0;e.last[:]=0;e.max_edge=0.;e.peak_force=0.;e.cmd=np.zeros(3)
    start=d.qpos[:2].copy();target_x=cx+hx+.42;status="TIMEOUT";maxx=float(start[0]);trace=[];stable=0;passed=False
    for j in range(260):
        psi=yaw(e);err=wrap(-psi);delta=center-d.qpos[1]
        if d.qpos[0]>=target_x:passed=True
        if passed:world=np.zeros(2)
        else:world=np.array([.42,np.clip(2.3*delta,-.14,.14)])
        local=rot(psi).T@world;e.cmd=np.r_[local,np.clip(2*err,-.6,.6)]
        try:e.advance()
        except CollisionStop:status="CONTACT";break
        except ClearanceStop:status="BODY_CLEARANCE_EXIT";break
        up=float(d.xmat[e.base,8]);maxx=max(maxx,float(d.qpos[0]))
        trace.append([float(d.time),*d.qpos[:2].tolist(),up,psi,float(np.linalg.norm(d.qvel[:2])),e.max_edge])
        if up<.55 or d.qpos[2]<.19:status="FALL";break
        stable=stable+1 if passed and np.linalg.norm(d.qvel[:2])<.12 and abs(psi)<.2 and up>.92 else 0
        if stable>=15:status="SUCCESS";break
    return {"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","obstacle":obstacle,"side":side,
      "gap_width_m":abs(outer-gap_edge),"initial_xy":start.tolist(),"goal_x_m":target_x,"final_xy":d.qpos[:2].tolist(),
      "max_x_m":maxx,"native_substeps":e.substeps,"peak_body_edge_m":e.max_edge,"peak_obstacle_force_N":e.peak_force,
      "passed_front_and_rear_x":passed,"status":status,"success":status=="SUCCESS","trace":trace}
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(trial,[(cache,path,s,k,side) for k in (0,1) for side in (-1,1) for s in SEEDS]))
    def f(a):return {"n":len(a),"success":sum(r["success"] for r in a),"passed_x":sum(r["passed_front_and_rear_x"] for r in a),
        "statuses":{k:sum(r["status"]==k for r in a) for k in sorted({r["status"] for r in a})}}
    rep={"scope":"isolated gap entry initialization, no whole route claim; original tall box geometry and ideal odometry; strict body AABB corridor .8m and force contact per native substep",
        "seeds":SEEDS,"trials":rows,"summary":{**{"all":f(rows)},**{f"{k}_{side}":f([r for r in rows if r["obstacle"]==k and r["side"]==side]) for k in (0,1) for side in (-1,1)}}}
    print(rep["summary"],flush=True);(out/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=2);a=p.parse_args();run(a.cache,a.reference_cache,a.output,a.workers)
