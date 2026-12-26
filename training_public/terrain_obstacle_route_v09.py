# SPDX-License-Identifier: Apache-2.0
"""v0.9 bounded native obstacle-aware recovery route experiment (simulation only).

Known-map and measured horizontal-ray occupancy are distinct arms. Both use ideal
MuJoCo odometry and the prior terrain gait and v06 recovery network. This file is
an experimental entry point; it does not alter any default.
"""
import argparse
import heapq
import json
import math
from pathlib import Path
import numpy as np
import torch
import mujoco
from benchmark.fetch_assets import ROOT, ensure_assets
from benchmark import physics_benchmark as pb
from training_public import terrain_residual as residual
from training_public.rough_reference_v04 import fetch_reference, C as RC
from training_public.terrain_getup_student_v06 import load as load_student
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_route_replan_v08 import ReplanRoute, CONFIG as RP_CONFIG, BASE_CONFIG

# Public generated obstacles: center x,y and half-extents x,y,z in meters.
BOXES=((1.35,.04,.12,.18,.23),(2.70,-.04,.12,.18,.23))
GS=.1
XS=np.arange(-.4,4.81,GS)
YS=np.arange(-.7,.71,GS)
MARGIN=.30
SPLITS={
    "development":{"fixed":[9101,9102],"irregular":[9111,9112]},
    "validation":{"fixed":[9201,9202],"irregular":[9211,9212]},
    "test":{"fixed":[9301,9302,9303],"irregular":[9311,9312,9313]},
}
ARMS=("v08_local","known_map","range_map")
PUSH=(20.,35.,10)
OBSTACLE_FORCE_THRESHOLD=1.

def tall_model(scene,cache):
    # Reuse the original physical Go2 and rubble model; add two collision boxes.
    root=Path(cache)/"go2"
    xml=pb.scene_xml(scene)
    geoms="".join(f'<geom name="route_tall_{i}" type="box" pos="{x} {y} {hz}" size="{hx} {hy} {hz}" rgba=".72 .32 .20 1" friction=".9 .01 .001"/>' for i,(x,y,hx,hy,hz) in enumerate(BOXES))
    if "</worldbody>" not in xml:raise ValueError("scene XML contract")
    xml=xml.replace("</worldbody>",geoms+"</worldbody>")
    path=root/"rescue_rubble_obstacles_v09.xml"
    path.write_text(xml)
    return mujoco.MjModel.from_xml_path(str(path))

def nearest(p):
    return (int(np.argmin(abs(XS-p[0]))),int(np.argmin(abs(YS-p[1]))))

def pos(k):return np.array([XS[k[0]],YS[k[1]]])

def mask_known():
    x,y=np.meshgrid(XS,YS,indexing="ij");a=np.zeros(x.shape,bool)
    for cx,cy,hx,hy,_ in BOXES:a|=(abs(x-cx)<=hx+MARGIN)&(abs(y-cy)<=hy+MARGIN)
    return a

def mask_hits(hits):
    x,y=np.meshgrid(XS,YS,indexing="ij");a=np.zeros(x.shape,bool)
    for px,py in hits:a|=(abs(x-px)<=MARGIN)&(abs(y-py)<=MARGIN)
    return a

def astar(start,goal,blocked):
    a,b=nearest(start),nearest(goal)
    free=np.argwhere(~blocked)
    if not len(free):return []
    if blocked[b]:
        b=tuple(free[np.argmin(np.sum((free-np.array(b))**2,axis=1))])
    q=[(0.,0.,a)];cost={a:0.};prev={}
    while q:
        _,g,k=heapq.heappop(q)
        if g!=cost[k]:continue
        if k==b:
            path=[k]
            while k in prev:k=prev[k];path.append(k)
            return [pos(x) for x in reversed(path)]
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            j=(k[0]+dx,k[1]+dy)
            if not(0<=j[0]<len(XS) and 0<=j[1]<len(YS)) or blocked[j]:continue
            # Permit an initial occupied start to leave, but not diagonal corner cutting.
            if dx and dy and (blocked[k[0]+dx,k[1]] or blocked[k[0],k[1]+dy]):continue
            ng=g+math.hypot(dx,dy)
            if ng<cost.get(j,np.inf):
                cost[j]=ng;prev[j]=k
                h=math.hypot(j[0]-b[0],j[1]-b[1]);heapq.heappush(q,(ng+h,ng,j))
    return []

def clear_segment(p,q,blocked):
    for a in np.linspace(p,q,max(2,int(np.linalg.norm(q-p)/.04)+1))[1:]:
        if blocked[nearest(a)]:return False
    return True

class ObstRoute(ReplanRoute):
    def __init__(self,cache,mode,path,c,params,arm):
        self.arm=arm;self.local_anchor=None;self.local_target=None;self.hits=set();self.plans=0;self.no_plan=False
        # TerrainEnv imports make_model directly. Restrict replacement to this
        # single-threaded constructor only, restore immediately.
        old=residual.make_model;residual.make_model=tall_model
        try:super().__init__(cache,mode,path,c,params)
        finally:residual.make_model=old
        self.obstacle_ids={mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,f"route_tall_{i}") for i in range(len(BOXES))}
        if -1 in self.obstacle_ids or len(self.obstacle_ids)!=len(BOXES):raise RuntimeError("missing obstacle collider")
        # Group4 is exclusively the two tall obstacles for horizontal scan.
        self.model.geom_group[self.model.geom_group==4]=2
        self.model.geom_group[list(self.obstacle_ids)]=4
        self.scan_group=np.array([0,0,0,0,1,0],np.uint8)
        self.obstacle_peak=0.;self.contact_substeps=0;self.contact=False;self.contact_time=None
    def reset(self,*,seed=None,options=None):
        self.local_anchor=None;self.local_target=None;self.hits=set();self.plans=0;self.no_plan=False
        self.obstacle_peak=0.;self.contact_substeps=0;self.contact=False;self.contact_time=None
        return super().reset(seed=seed,options=options)
    def line(self):
        if self.local_anchor is None or self.local_target is None:return super().line()
        delta=self.local_target-self.local_anchor
        n=float(np.linalg.norm(delta))
        if n<1e-6:return super().line()
        f=delta/n;return self.local_target,f,np.array([-f[1],f[0]]),self.local_anchor
    def scan(self):
        # Ideal horizontal range scanner sees only physical tall obstacle surfaces.
        # Pose is simulator ground truth; no map coordinates queried by range arm.
        d=self.data;origin=d.qpos[:3].copy();origin[2]=.24
        for a in np.linspace(-math.pi,math.pi,48,endpoint=False):
            direction=np.array([math.cos(a),math.sin(a),0.])
            gid=np.array([-1],np.int32)
            dist=mujoco.mj_ray(self.model,d,origin,direction,self.scan_group,True,-1,gid)
            if 0<=dist<=2.:
                xy=origin[:2]+dist*direction[:2]
                self.hits.add(tuple(np.round(xy/GS)*GS))
    def plan(self):
        if self.arm=="v08_local":return
        if self.wp>=len(self.waypoints):return
        if self.arm=="range_map":
            self.scan();blocked=mask_hits(self.hits)
        else:blocked=mask_known()
        p=self.data.qpos[:2].copy();goal=self.waypoints[self.wp]
        path=astar(p,goal,blocked)
        self.plans+=1
        if not path:
            self.no_plan=True;return
        self.no_plan=False;target=path[min(1,len(path)-1)]
        # Forward lookahead limited to .55m, only along clear swept grid cells.
        for q in path[1:]:
            if np.linalg.norm(q-p)>.55 or not clear_segment(p,q,blocked):break
            target=q
        if np.linalg.norm(target-p)<.08 and clear_segment(p,goal,blocked):target=goal
        self.local_anchor=p;self.local_target=target.copy()
        self.integral=0.;self.last_integral=-1
    def proprio(self):
        o,R,v=super().proprio()
        if getattr(self,"no_plan",False):o[6:9]=0.
        return o,R,v
    def nav_step(self,wrench):
        if self.arm!="v08_local" and (self.local_target is None or self.t%10==0):self.plan()
        super().nav_step(wrench)
    def reanchor(self,retry=False):
        self.local_anchor=None;self.local_target=None
        super().reanchor(retry)
        if self.arm!="v08_local":self.plan()
    def advance_waypoints(self):
        result=super().advance_waypoints()
        if result:self.local_anchor=None;self.local_target=None
        return result
    def motor(self,target,kp,kd,terrain_envelope=False,wrench=None):
        # Hard stop at first physical contact >1N, checked at every 500Hz substep.
        m,d=self.model,self.data
        for _ in range(pb.DECIMATION):
            d.xfrc_applied[self.base]=0. if wrench is None else wrench
            vel=d.qvel[self.va];tau=kp*(target-d.qpos[self.qa])-kd*vel
            if terrain_envelope:
                effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
                lo=np.clip(-effort*(1+vel/limit),-effort,0.);hi=np.clip(effort*(1-vel/limit),0.,effort)
                tau=np.clip(tau,lo,hi)
            d.ctrl[self.aids]=np.clip(tau,m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d)
            peak=0.
            for i,contact in enumerate(d.contact[:d.ncon]):
                a,b=int(contact.geom1),int(contact.geom2)
                if (a in self.obstacle_ids)^(b in self.obstacle_ids):
                    other=b if a in self.obstacle_ids else a
                    if int(m.geom_bodyid[other])!=0:
                        force=np.zeros(6);mujoco.mj_contactForce(m,d,i,force);peak=max(peak,float(force[0]))
            self.obstacle_peak=max(self.obstacle_peak,peak)
            if peak>OBSTACLE_FORCE_THRESHOLD:
                self.contact_substeps+=1;self.contact=True;self.contact_time=float(d.time);break
        d.xfrc_applied[self.base]=0.;self.t+=1

def trial(cache,path,actor,c,params,mode,seed,arm):
    e=ObstRoute(cache,mode,path,c,params,arm);e.reset(seed=seed);d=e.data
    state="NAV";status="TIMEOUT";events=[];push_updates=0;triggered=False
    falls=recovered=attempts=stable=settle=rec_steps=fall_detect=stall=0
    prev=np.zeros(12,np.float32);origin=None;max_x=float(d.qpos[0]);peak_shift=0.
    sign=1 if seed%2==0 else -1;wrench=np.array([0.,sign*PUSH[0],0.,sign*PUSH[1],0.,0.])
    def event(kind,**extra):
        events.append({"event":kind,"step":e.t,"sim_time_s":float(d.time),"x":float(d.qpos[0]),"y":float(d.qpos[1]),"upright":float(d.xmat[e.base,8]),**extra})
    for _ in range(c["max_steps"]):
        if state=="NAV":
            if not triggered and d.qpos[0]>=c["push_trigger_x_m"]:
                triggered=True;event("PUSH_START",wrench_world=wrench.tolist())
            active=triggered and push_updates<PUSH[2]
            e.nav_step(wrench if active else None)
            if active:push_updates+=1
            if e.contact:status="OBSTACLE_CONTACT";event(status);break
            up=float(d.xmat[e.base,8]);fell=e.nav_age>15 and (up<.55 or d.qpos[2]<.19)
            fall_detect=fall_detect+1 if fell else 0
            if fall_detect>=3 and not (triggered and push_updates<PUSH[2]):
                falls+=1;event("FALL")
                if attempts>=c["max_recovery_attempts"]:status="RETRY_LIMIT";break
                attempts+=1;state="SETTLE";origin=d.qpos[:2].copy();settle=stable=rec_steps=0;prev[:]=0
                event("RECOVERY_START",attempt=attempts)
            elif fall_detect==0:
                while e.wp<len(e.waypoints) and e.advance_waypoints():event("WAYPOINT",index=e.wp)
                if e.wp==len(e.waypoints):status="SUCCESS";break
                if d.qpos[0]>max_x+.015:max_x=float(d.qpos[0]);stall=0
                else:stall+=1
                if stall>=250:status="STALL";break
        elif state=="SETTLE":
            e.motor(np.clip(CURLED,e.lo,e.hi),25.,.5);settle+=1
            if e.contact:status="OBSTACLE_CONTACT";event(status);break
            if settle>=c["settle_steps"]:state="RECOVER";event("STUDENT_START")
        else:
            obs=e.recovery_obs(prev)
            with torch.no_grad():a=actor(torch.from_numpy(obs)[None])[0].numpy()
            prev=np.clip(a,-10,10).astype(np.float32)
            e.motor(np.clip(CURLED+.25*prev,e.lo,e.hi),30.,.8);rec_steps+=1
            if e.contact:status="OBSTACLE_CONTACT";event(status);break
            good,stance=e.stance(origin);stable=stable+1 if good else 0
            peak_shift=max(peak_shift,stance["shift"])
            if stable>=c["stable_steps"]:
                recovered+=1;event("RECOVERED",**stance)
                q=d.qpos.copy();v=d.qvel.copy();t=d.time
                e.reference_last=np.zeros(12,np.float32);e.last=np.zeros(12);e.blend_start=d.qpos[e.qa].copy()
                e.nav_age=0;e.integral=0.;e.last_integral=-1;state="NAV";fall_detect=stall=0;max_x=float(d.qpos[0])
                e.reanchor()
                assert np.array_equal(q,d.qpos) and np.array_equal(v,d.qvel) and d.time==t
                event("HANDOFF_REPLAN",waypoint=e.wp,continuity=True)
            elif rec_steps>=c["recover_steps"] or stance["shift"]>=1.5:
                status="RECOVERY_FAILED";event(status);break
        if not np.isfinite(d.qpos).all() or abs(d.qpos[1])>c["corridor_half_width_m"] or d.qpos[0]<-.5 or d.qpos[0]>=5.:
            status="OUT_OF_CORRIDOR";event(status);break
    return {"terrain":mode,"seed":seed,"arm":arm,"status":status,"success":status=="SUCCESS","falls":falls,"recovered":recovered,"attempts":attempts,"waypoints":e.wp,"total_waypoints":len(e.waypoints),"elapsed_s":float(d.time),"push_control_updates":push_updates,"peak_recovery_shift_m":peak_shift,"obstacle_peak_force_N":e.obstacle_peak,"contact_substeps_above_threshold":e.contact_substeps,"contact_time_s":e.contact_time,"plans":e.plans,"range_hit_cells":len(e.hits),"final_xy":d.qpos[:2].tolist(),"events":events}

def stats(rows):
    return {"n":len(rows),"success":sum(r["success"] for r in rows),"falls":sum(r["falls"] for r in rows),"recovered":sum(r["recovered"] for r in rows),"obstacle_contacts":sum(r["status"]=="OBSTACLE_CONTACT" for r in rows),"exits":sum(r["status"]=="OUT_OF_CORRIDOR" for r in rows),"statuses":{s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache)
    actor=load_student(ROOT/"models/terrain_getup_student_v06.npz")
    c=json.loads(BASE_CONFIG.read_text());c.update(waypoints=[[.60,0.],[2.0,0.],[3.65,0.]],max_steps=1700)
    params=json.loads(RP_CONFIG.read_text())["candidates"][1]
    a.output.mkdir(parents=True,exist_ok=False)
    report={"scope":"preliminary native sim; tall colliders; known map vs horizontal range-only occupancy with ideal odometry; no sensor-only or hardware claim; no promotion","boxes":BOXES,"margin_m":MARGIN,"config":c,"replan":params,"splits":SPLITS,"push":PUSH,"results":{}}
    for split,seeds in SPLITS.items():
        result={};report["results"][split]=result
        for arm in ARMS:
            rows=[trial(cache,path,actor,c,params,m,s,arm) for m in ("fixed","irregular") for s in seeds[m]]
            result[arm]={"summary":stats(rows),"trials":rows}
            print(json.dumps({"split":split,"arm":arm,**stats(rows)},separators=(",",":")),flush=True)
            (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()
