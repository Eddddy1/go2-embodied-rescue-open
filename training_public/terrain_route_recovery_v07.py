# SPDX-License-Identifier: Apache-2.0
"""Continuous generated route: native gait, physical perturbation, student recovery, gait."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import mujoco
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,STEP
from training_public.rough_reference_v04 import ReferenceTerrain,fetch_reference,C as RC
from training_public.terrain_distill_v04 import C as PRIOR
from training_public.terrain_getup_student_v06 import load as load_student
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_contact_v04 import ContactProbe
from training_public.terrain_v02 import RAY_GROUP,RAY_DOWN

CONFIG=Path(__file__).with_name("terrain_route_recovery_v07.json")
class Route(ReferenceTerrain):
    def __init__(self,cache,mode,path,c):
        self.c=c;self.waypoints=np.asarray(c["waypoints"],float);self.wp=0;self.nav_age=0;self.integral=0.;self.last_integral=-1
        super().__init__(cache,mode,path,PRIOR["joint_order"])
        with np.load(ROOT/"models/terrain_guidance_v05.npz",allow_pickle=False) as z:self.params=z["params"].copy()
        self.probe=ContactProbe(self);self.lo,self.hi=self.model.jnt_range[[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in __import__("benchmark.physics_benchmark",fromlist=["NAMES"]).NAMES]].T
        self.hit=np.array([-1],np.int32)
    def reset(self,*,seed=None,options=None):
        self.wp=0;self.nav_age=0;self.integral=0.;self.last_integral=-1
        o,i=super().reset(seed=seed,options=options)
        self.blend_start=self.data.qpos[self.qa].copy();self.mode_steps=0
        return o,i
    def line(self):
        target=self.waypoints[min(self.wp,len(self.waypoints)-1)]
        start=np.array([0.,0.]) if self.wp==0 else self.waypoints[self.wp-1]
        forward=(target-start)/np.linalg.norm(target-start);normal=np.array([-forward[1],forward[0]])
        return target,forward,normal,start
    def proprio(self):
        o,R,v=super().proprio()
        if not hasattr(self,"params"):return o,R,v
        d=self.data;target,f,n,start=self.line();cross=float((d.qpos[:2]-start)@n);vy=float(d.qvel[:2]@n)
        if self.last_integral!=self.t:self.integral=float(np.clip(self.integral+.02*cross,-.6,.6));self.last_integral=self.t
        k,damp,ki,ky,lim,slow,couple=self.params
        lateral=float(np.clip(-k*cross-damp*vy-ki*self.integral,-lim,lim))
        speed=self.speed*(1-slow*np.clip(abs(cross)/.65,0,1))
        forward_world=f*speed+n*lateral
        yaw=math.atan2(R[1,0],R[0,0]);des=math.atan2(f[1],f[0])+couple*math.atan2(lateral,max(.1,speed))
        err=math.atan2(math.sin(des-yaw),math.cos(des-yaw))
        c,s=math.cos(yaw),math.sin(yaw);vx,vy=forward_world
        o[6:9]=np.clip([c*vx+s*vy,-s*vx+c*vy,ky*err],[0.,-.4,-.8],[.95,.4,.8])*min(1.,self.nav_age/25.)
        return o,R,v
    def motor(self,target,kp,kd,terrain_envelope=False,wrench=None):
        m,d=self.model,self.data
        for _ in range(DECIMATION):
            if wrench is not None:d.xfrc_applied[self.base]=wrench
            else:d.xfrc_applied[self.base]=0.
            vel=d.qvel[self.va];tau=kp*(target-d.qpos[self.qa])-kd*vel
            if terrain_envelope:
                effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
                lo=np.clip(-effort*(1+vel/limit),-effort,0.);hi=np.clip(effort*(1-vel/limit),0.,effort);tau=np.clip(tau,lo,hi)
            d.ctrl[self.aids]=np.clip(tau,m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d)
        d.xfrc_applied[self.base]=0.;self.t+=1
    def nav_step(self,wrench):
        o=self.reference_observation();raw=self.reference_action(o)
        self.reference_last=raw.astype(np.float32).copy();mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped
        desired=np.clip(DEFAULT+RC["action_scale_rad"]*mapped,self.lo,self.hi)
        mix=min(1.,(self.nav_age+1)/self.c["handoff_blend_steps"])
        target=(1-mix)*self.blend_start+mix*desired
        self.motor(target,25.,.5,True,wrench);self.nav_age+=1
    def recovery_obs(self,prev):
        d=self.data;R=d.xmat[self.base].reshape(3,3);vel=np.zeros(6)
        # Preserve the released BC student's original observation contract.
        mujoco.mj_objectVelocity(self.model,d,mujoco.mjtObj.mjOBJ_BODY,self.base,vel,1)
        return np.clip(np.r_[vel[:3]*.25,R.T@np.array([0.,0.,-1.]),np.zeros(3),d.qpos[self.qa]-CURLED,d.qvel[self.va]*.05,prev],-100,100).astype(np.float32)
    def stance(self,origin):
        d=self.data;load,slip,nonfoot,_=self.probe.sample();p=d.qpos[:3].copy();p[2]+=2.
        dist=mujoco.mj_ray(self.model,d,p,RAY_DOWN,RAY_GROUP,True,-1,self.hit)
        height=float(d.qpos[2]-(p[2]-dist)) if dist>=0 else -1.
        up=float(d.xmat[self.base,8]);speed=float(np.linalg.norm(d.qvel[:3]));omega=float(np.linalg.norm(d.qvel[3:6]));shift=float(np.linalg.norm(d.qpos[:2]-origin))
        return up>.94 and .24<height<.43 and speed<.18 and omega<.4 and np.sum(load>1)>2 and shift<.65,{"up":up,"height":height,"speed":speed,"omega":omega,"loaded_feet":int(np.sum(load>1)),"shift":shift}
    def advance_waypoints(self):
        target,f,n,start=self.line();delta=self.data.qpos[:2]-target
        if delta@f>=-self.c["waypoint_tolerance_m"] and abs(delta@n)<self.c["waypoint_cross_tolerance_m"]:
            self.wp+=1;self.integral=0.;self.last_integral=-1;return True
        return False
def trial(cache,path,actor,c,mode,seed,recovery,push,trace=False,frame_cb=None):
    e=Route(cache,mode,path,c);e.reset(seed=seed);d=e.data
    state="NAV";status="TIMEOUT";events=[];rows=[];push_steps=0;triggered=False;falls=0;recovered=0;attempts=0;stable=0;settle=0;rec_steps=0;prev=np.zeros(12,np.float32);origin=None
    sign=1 if seed%2==0 else -1;wrench=np.array([0.,sign*push[0],0.,sign*push[1],0.,0.])
    nonfoot_updates=0;nonfoot_peak=0.;minup=1.;fall_detect=0;nav_stall=0;max_x=float(d.qpos[0]);recovery_receipts=[]
    def event(kind,**extra):events.append({"event":kind,"step":int(e.t),"sim_time_s":float(d.time),"x":float(d.qpos[0]),"y":float(d.qpos[1]),"upright":float(d.xmat[e.base,8]),**extra})
    for _ in range(c["max_steps"]):
        if state=="NAV":
            if push is not None and not triggered and (push[0] or push[1]) and d.qpos[0]>=c["push_trigger_x_m"]:
                triggered=True;event("PUSH_START",wrench_world=wrench.tolist(),planned_updates=int(push[2]))
            active=triggered and push_steps<int(push[2])
            e.nav_step(wrench if active else None)
            if active:
                push_steps+=1
                if push_steps==int(push[2]):event("PUSH_END",applied_updates=push_steps)
            up=float(d.xmat[e.base,8]);fell=e.nav_age>15 and (up<.55 or d.qpos[2]<.19)
            fall_detect=fall_detect+1 if fell else 0
            if fall_detect>=3 and not (triggered and push_steps<int(push[2])):
                falls+=1;event("FALL",nav_age=e.nav_age)
                if not recovery:status="FALL";break
                if attempts>=c["max_recovery_attempts"]:status="RETRY_LIMIT";break
                attempts+=1;state="SETTLE";origin=d.qpos[:2].copy();settle=0;stable=0;rec_steps=0;prev[:]=0
                event("RECOVERY_START",attempt=attempts,qpos=d.qpos.tolist(),qvel=d.qvel.tolist())
            elif fall_detect==0:
                while e.wp<len(e.waypoints) and e.advance_waypoints():event("WAYPOINT",index=e.wp)
                if e.wp==len(e.waypoints):status="SUCCESS";break
                if d.qpos[0]>max_x+.015:max_x=float(d.qpos[0]);nav_stall=0
                else:nav_stall+=1
                if nav_stall>=250:status="STALL";break
        elif state=="SETTLE":
            e.motor(np.clip(CURLED,e.lo,e.hi),25.,.5);settle+=1
            if settle>=c["settle_steps"]:state="RECOVER";event("STUDENT_START")
        else:
            obs=e.recovery_obs(prev)
            with torch.no_grad():a=actor(torch.from_numpy(obs)[None])[0].numpy()
            prev=np.clip(a,-10,10).astype(np.float32);e.motor(np.clip(CURLED+.25*prev,e.lo,e.hi),30.,.8);rec_steps+=1
            good,stance=e.stance(origin);stable=stable+1 if good else 0
            if stable>=c["stable_steps"]:
                recovered+=1;event("RECOVERED",attempt=attempts,stable_steps=stable,**stance)
                recovery_receipts.append({"attempt":attempts,"success":True,"updates":rec_steps,**stance})
                # Only controller histories reset; qpos, qvel, MjData and sim time are preserved.
                qp=d.qpos.copy();qv=d.qvel.copy();time=d.time
                e.reference_last=np.zeros(12,np.float32);e.last=np.zeros(12);e.blend_start=d.qpos[e.qa].copy();e.nav_age=0;e.integral=0.;e.last_integral=-1
                state="NAV";fall_detect=0;nav_stall=0;max_x=float(d.qpos[0])
                assert np.array_equal(qp,d.qpos) and np.array_equal(qv,d.qvel) and d.time==time
                event("HANDOFF",qpos=qp.tolist(),qvel=qv.tolist(),continuity=True)
            elif rec_steps>=c["recover_steps"] or stance["shift"]>=1.5:
                recovery_receipts.append({"attempt":attempts,"success":False,"updates":rec_steps,**stance})
                status="RECOVERY_FAILED";event(status);break
        load,slip,snag,_=e.probe.sample();nonfoot_updates+=snag>5.;nonfoot_peak=max(nonfoot_peak,snag);minup=min(minup,float(d.xmat[e.base,8]))
        if frame_cb is not None and e.t%2==0:frame_cb(e,state)
        if trace:rows.append({"step":e.t,"time_s":float(d.time),"state":state,"x":float(d.qpos[0]),"y":float(d.qpos[1]),"z":float(d.qpos[2]),"up":float(d.xmat[e.base,8]),"nonfoot_N":snag,"loaded_feet":int(np.sum(load>1)),"waypoint":e.wp})
        if not np.isfinite(d.qpos).all() or abs(d.qpos[1])>c["corridor_half_width_m"] or d.qpos[0]<-.5 or d.qpos[0]>=5.:
            status="OUT_OF_CORRIDOR";event(status);break
    return {"seed":seed,"terrain":mode,"recovery_enabled":recovery,"status":status,"success":status=="SUCCESS","waypoints_reached":e.wp,"total_waypoints":len(e.waypoints),"falls":falls,"recovered_falls":recovered,"attempts":attempts,"mode_switches":sum(x["event"] in ("RECOVERY_START","STUDENT_START","HANDOFF") for x in events),"push_updates":push_steps,"push_wrench":wrench.tolist(),"push_duration_s":push_steps*STEP,"elapsed_s":float(d.time),"final_xy":d.qpos[:2].tolist(),"min_upright":minup,"nonfoot_contact_updates":nonfoot_updates,"peak_nonfoot_force_N":nonfoot_peak,"events":events,"recovery_receipts":recovery_receipts,"trace":rows}
def summary(rows):
    return {"trials":len(rows),"success":sum(r["success"] for r in rows),"falls":sum(r["falls"] for r in rows),"recovered_falls":sum(r["recovered_falls"] for r in rows),"waypoints":sum(r["waypoints_reached"] for r in rows),"statuses":{s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})}}
def run(cache,path,actor,c,out):
    out.mkdir(parents=True,exist_ok=False);cal=[]
    for i,push in enumerate(c["development_push_candidates"]):
        rows=[trial(cache,path,actor,c,m,s,False,push) for m in ("fixed","irregular") for s in c["development_seeds"][m]]
        cal.append({"candidate":i,"push":push,"rows":rows,"summary":summary(rows)})
    # Development-only: choose weakest candidate producing a fall in at least half the cases, no exits before fall.
    eligible=[r for r in cal if r["summary"]["falls"]>=len(r["rows"])/2 and r["summary"]["statuses"].get("OUT_OF_CORRIDOR",0)==0]
    chosen=(eligible or sorted(cal,key=lambda r:(-r["summary"]["falls"],r["summary"]["statuses"].get("OUT_OF_CORRIDOR",0))) )[0]
    report={"scope":"continuous simulated waypoint navigation and physical wrench perturbation; ideal simulator odometry and measured range rays; no physical reset at recovery handoff","config":c,"development":cal,"selected_push":chosen["push"],"arms":{}}
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("selected",chosen["push"],chosen["summary"],flush=True)
    for arm,recovery,push in [("natural",False,[0,0,0]),("no_recovery",False,chosen["push"]),("recovery",True,chosen["push"])]:
        rows=[trial(cache,path,actor,c,m,s,recovery,push,True) for m in ("fixed","irregular") for s in c["test_seeds"][m]]
        report["arms"][arm]={"summary":summary(rows),"trials":rows};print(arm,summary(rows),flush=True)
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    # Save all trace rows separately and compact the report.
    with (out/"traces.csv").open("w") as f:
        fields=["arm","terrain","seed","step","time_s","state","x","y","z","up","nonfoot_N","loaded_feet","waypoint"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for arm,rec in report["arms"].items():
            for r in rec["trials"]:
                w.writerows({"arm":arm,"terrain":r["terrain"],"seed":r["seed"],**x} for x in r.pop("trace"))
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);run(ensure_assets(a.cache),fetch_reference(a.reference_cache),load_student(ROOT/"models/terrain_getup_student_v06.npz"),json.loads(CONFIG.read_text()),a.output)
