# SPDX-License-Identifier: Apache-2.0
"""Native motion primitive calibration and bounded finite route; simulation only."""
import argparse,json,math
from pathlib import Path
import numpy as np
import mujoco
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark import physics_benchmark as pb
from training_public import terrain_residual as residual
from training_public.rough_reference_v04 import ReferenceTerrain,fetch_reference,C as RC
from training_public.terrain_distill_v04 import C as PRIOR
from training_public.terrain_contact_v04 import ContactProbe
from training_public import terrain_obstacle_route_v09 as v9
from training_public import terrain_obstacle_route_v10 as v10
from training_public.terrain_getup_student_v06 import load as load_student
CONFIG=Path(__file__).with_name("terrain_primitives_v11.json")

def wrap(a):return math.atan2(math.sin(a),math.cos(a))
class Primitive(ReferenceTerrain):
    def __init__(self,cache,mode,path,obstacles=False):
        self.cmd=np.zeros(3);self.obstacles=obstacles
        old=residual.make_model
        if obstacles:residual.make_model=v9.tall_model
        try:super().__init__(cache,mode,path,PRIOR["joint_order"])
        finally:residual.make_model=old
        self.probe=ContactProbe(self)
        self.obstacle_ids={mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,f"route_tall_{i}") for i in range(len(v9.BOXES))} if obstacles else set()
        self.contact=False;self.peak=0.;self.goal_target=None
    def reset(self,*,seed=None,options=None):
        self.cmd=np.zeros(3);self.contact=False;self.peak=0.
        o,i=super().reset(seed=seed,options=options);self.goal_target=self.data.qpos[self.qa].copy();return o,i
    def proprio(self):
        o,R,v=super().proprio();o[6:9]=self.cmd;return o,R,v
    def yaw(self):
        R=self.data.xmat[self.base].reshape(3,3);return math.atan2(R[1,0],R[0,0])
    def motor(self,target,reference=True):
        m,d=self.model,self.data
        for _ in range(pb.DECIMATION):
            v=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*v
            if reference:
                effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
                tau=np.clip(tau,np.clip(-effort*(1+v/limit),-effort,0.),np.clip(effort*(1-v/limit),0.,effort))
            d.ctrl[self.aids]=np.clip(tau,m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1]);mujoco.mj_step(m,d)
            for i,c in enumerate(d.contact[:d.ncon]):
                a,b=int(c.geom1),int(c.geom2)
                if (a in self.obstacle_ids)^(b in self.obstacle_ids):
                    other=b if a in self.obstacle_ids else a
                    if int(m.geom_bodyid[other])!=0:
                        f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);self.peak=max(self.peak,float(f[0]))
                        if f[0]>1:self.contact=True
            if self.contact:break
        self.t+=1;self.goal_target=target.copy()
    def gait(self,cmd):
        self.cmd=np.asarray(cmd,float);o=self.reference_observation();raw=self.reference_action(o)
        self.reference_last=raw.astype(np.float32);mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped
        self.motor(pb.DEFAULT+RC["action_scale_rad"]*mapped)
    def status(self,bound):
        if self.contact:return "CONTACT"
        if self.t>15 and (self.data.qpos[2]<.19 or self.data.xmat[self.base,8]<.55):return "FALL"
        if abs(self.data.qpos[1])>bound or self.data.qpos[0]<-.5 or self.data.qpos[0]>4.9:return "EXIT"
        return None
    def stable(self):
        load,_,_,_=self.probe.sample();d=self.data
        return d.xmat[self.base,8]>.92 and np.linalg.norm(d.qvel[:3])<.15 and np.linalg.norm(d.qvel[3:6])<.45 and np.sum(load>1)>=3
    def turn(self,heading,p,bound):
        x0=self.data.qpos[:2].copy();start=self.t;good=0;status="TURN_TIMEOUT"
        for k in range(180):
            err=wrap(heading-self.yaw())
            if abs(err)<.13 and abs(self.data.qvel[5])<.6:good+=1
            else:good=0
            if good>=8:status="SUCCESS";break
            cmd=[p["turn_vx"],0.,np.clip(2.2*err,-p["yaw_max"],p["yaw_max"])]
            self.gait(np.asarray(cmd)*min(1.,(k+1)/12.))
            fail=self.status(bound)
            if fail:status=fail;break
        drift=float(np.linalg.norm(self.data.qpos[:2]-x0))
        if status=="SUCCESS" and drift>.30:status="TURN_DRIFT"
        return {"status":status,"steps":self.t-start,"yaw_error_rad":abs(wrap(heading-self.yaw())),"drift_m":drift}
    def straight(self,heading,distance,p,bound):
        start=self.t;x0=self.data.qpos[:2].copy();f=np.array([math.cos(heading),math.sin(heading)]);n=np.array([-f[1],f[0]]);status="STRAIGHT_TIMEOUT"
        for k in range(220):
            delta=self.data.qpos[:2]-x0;along=float(delta@f);cross=float(delta@n)
            if along>=distance:status="SUCCESS";break
            world=f*p["speed"]+n*np.clip(-1.6*cross,-.18,.18);yaw=self.yaw();c,s=math.cos(yaw),math.sin(yaw)
            cmd=np.array([c*world[0]+s*world[1],-s*world[0]+c*world[1],np.clip(2.0*wrap(heading-yaw),-.65,.65)])
            self.gait(cmd*min(1.,(k+1)/15.))
            fail=self.status(bound)
            if fail:status=fail;break
        delta=self.data.qpos[:2]-x0;along=float(delta@f);cross=float(delta@n)
        if status=="SUCCESS" and (abs(cross)>.20 or abs(wrap(heading-self.yaw()))>.30):status="STRAIGHT_TRACKING"
        return {"status":status,"steps":self.t-start,"forward_m":along,"cross_m":cross,"yaw_error_rad":abs(wrap(heading-self.yaw()))}
    def brake(self,p,bound,mode):
        x0=self.data.qpos[:2].copy();start=self.t;initial=self.goal_target.copy();good=0;status="BRAKE_TIMEOUT"
        for k in range(100):
            if mode=="zero_gait":self.gait(np.zeros(3))
            else:
                r=min(1.,(k+1)/p["brake_ramp"]);self.motor((1-r)*initial+r*pb.DEFAULT,False)
            good=good+1 if self.stable() else 0
            fail=self.status(bound)
            if fail:status=fail;break
            if good>=25:status="SUCCESS";break
        drift=float(np.linalg.norm(self.data.qpos[:2]-x0))
        if status=="SUCCESS" and drift>.22:status="BRAKE_DRIFT"
        return {"status":status,"steps":self.t-start,"drift_m":drift,"stable_updates":good}

def primitive_trial(cache,path,mode,seed,p,brake):
    e=Primitive(cache,mode,path);e.reset(seed=seed);sign=1 if seed%2==0 else -1;heading=e.yaw()+sign*.55
    turn=e.turn(heading,p,1.2);straight=None;stop=None
    if turn["status"]=="SUCCESS":straight=e.straight(heading,.55,p,1.2)
    if straight and straight["status"]=="SUCCESS":stop=e.brake(p,1.2,brake)
    return {"seed":seed,"terrain":mode,"brake":brake,"success":bool(stop and stop["status"]=="SUCCESS"),"turn":turn,"straight":straight,"stop":stop,"elapsed_s":float(e.data.time)}
def primitive_summary(rows):
    return {"n":len(rows),"turn":sum(r["turn"]["status"]=="SUCCESS" for r in rows),"straight":sum(r["straight"] is not None and r["straight"]["status"]=="SUCCESS" for r in rows),"sequence":sum(r["success"] for r in rows),"fall_exit":sum(any(x and x["status"] in ("FALL","EXIT") for x in (r["turn"],r["straight"],r["stop"])) for r in rows)}
def primitives(cache,path,seeds,p,brake):
    return [primitive_trial(cache,path,m,s,p,brake) for m in ("fixed","irregular") for s in seeds[m]]
def route_case(cache,path,mode,seed,p):
    e=Primitive(cache,mode,path,True);e.reset(seed=seed);events=[]
    a=v10.blocked_map(.35,.235,.54,boxes=v9.BOXES)
    planned=v10.route(e.data.qpos[:2],np.array([3.65,0.]),a)
    if not planned:return {"terrain":mode,"seed":seed,"status":"NO_PATH","success":False,"events":events}
    status="TIMEOUT";index=0
    # Replan from actual state after each finite motion; follow farthest visible point
    # up to .65m. No artificial position or yaw correction.
    for k in range(16):
        current=e.data.qpos[:2].copy();goal=np.array([3.65,0.])
        if np.linalg.norm(goal-current)<.20:status="SUCCESS";break
        planned=v10.route(current,goal,a)
        if not planned:status="NO_PATH";break
        target=planned[min(1,len(planned)-1)]
        for q in planned[1:]:
            if np.linalg.norm(q-current)>.65 or not v10.clear(current,q,a):break
            target=q
        delta=target-current;dist=float(np.linalg.norm(delta))
        if dist<.08:status="STALL";break
        heading=math.atan2(delta[1],delta[0])
        turn=e.turn(heading,p,.8);events.append({"primitive":"turn","target":target.tolist(),**turn})
        if turn["status"]!="SUCCESS":status=turn["status"];break
        current=e.data.qpos[:2].copy();delta=target-current;dist=float(np.linalg.norm(delta))
        if dist<.08:continue
        heading=math.atan2(delta[1],delta[0])
        straight=e.straight(heading,min(.60,dist),p,.8);events.append({"primitive":"straight","target":target.tolist(),**straight})
        if straight["status"]!="SUCCESS":status=straight["status"];break
        stop=e.brake(p,.8,"stand");events.append({"primitive":"brake",**stop});index+=1
        if stop["status"]!="SUCCESS":status=stop["status"];break
        if e.t>=1700:status="TIMEOUT";break
    if status=="TIMEOUT" and np.linalg.norm(e.data.qpos[:2]-np.array([3.65,0.]))<.20:status="SUCCESS"
    return {"terrain":mode,"seed":seed,"status":status,"success":status=="SUCCESS","segments":index,"elapsed_s":float(e.data.time),"obstacle_peak_force_N":e.peak,"final_xy":e.data.qpos[:2].tolist(),"events":events}
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--cache",type=Path,default=ROOT/".asset_cache");q.add_argument("--reference-cache",type=Path,required=True);q.add_argument("--output",type=Path,required=True)
    a=q.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache);c=json.loads(CONFIG.read_text());a.output.mkdir(parents=True,exist_ok=False)
    rep={"scope":"native simulation motion primitives, physical continuity, original obstacle layout if route attempted; no hardware/default claim","config":c,"development":[]}
    def save():(a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
    for p in c["candidates"]:
        rows=primitives(cache,path,c["development"],p,"stand");rec={"params":p,"summary":primitive_summary(rows),"trials":rows};rep["development"].append(rec);print("dev",p,rec["summary"],flush=True);save()
    selected=max(rep["development"],key=lambda x:(x["summary"]["sequence"],-x["summary"]["fall_exit"],x["summary"]["straight"],x["summary"]["turn"]))["params"];rep["selected"]=selected
    for split in ("validation","test"):
        rep[split]={}
        for brake in ("zero_gait","stand"):
            rows=primitives(cache,path,c[split],selected,brake);rep[split][brake]={"summary":primitive_summary(rows),"trials":rows};print(split,brake,primitive_summary(rows),flush=True);save()
    # Both independent sets must achieve at least half completed sequences,
    # no fall/exit in the stand arm, else report primitive gate failure.
    rep["primitive_gate"]=all(rep[s]["stand"]["summary"]["sequence"]>=rep[s]["stand"]["summary"]["n"]*.5 and rep[s]["stand"]["summary"]["fall_exit"]==0 for s in ("validation","test"))
    if rep["primitive_gate"]:
        actor=load_student(ROOT/"models/terrain_getup_student_v06.npz");base=json.loads(v9.BASE_CONFIG.read_text());base.update(waypoints=[[.60,0.],[2.,0.],[3.65,0.]],max_steps=1700)
        params=json.loads(v9.RP_CONFIG.read_text())["candidates"][1];tuning=json.loads((ROOT/"evidence/terrain_obstacle_route_v10.json").read_text())["selected"]
        old=v9.PUSH;v9.PUSH=(0.,0.,0);rep["route"]={}
        try:
            for arm in ("v09_known_map","v10_known_map","primitive"):
                rows=[route_case(cache,path,m,s,selected) if arm=="primitive" else v10.case(cache,path,actor,base,params,m,s,arm,tuning) for m in ("fixed","irregular") for s in c["route_test"][m]]
                rep["route"][arm]=rows;print("route",arm,sum(x["success"] for x in rows),len(rows),flush=True);save()
        finally:v9.PUSH=old
    save()
if __name__=="__main__":main()
