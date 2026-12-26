# SPDX-License-Identifier: Apache-2.0
"""Native support-triggered inertial braking after dynamic falls, simulation only."""
import argparse,json,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch,mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,policy_session,DEFAULT,DECIMATION,STEP
from training_public import terrain_dynamic_fall_v07 as d7
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_peak_recovery_v09 import states,summary,gate
from training_public.terrain_dynamic_recenter_v08 import trial as recenter_trial
from training_public.terrain_peak_phase_v10 import PeakRig,REC
C={"train":list(range(110700,110710)),"validation":list(range(110740,110748)),"test":list(range(110760,110772)),"workers":3,"horizon":220,"peak_cap":.65}
# World-space measured velocity -> capture point, then bounded foot Jacobian
# correction around a blended prior/standing target. Alternative native gait
# negative-velocity commands. All fixed grid candidates declared pre-search.
GRID=[]
for up in (.25,.55,.80):
    for kv in (.16,.32):
        for blend in (.45,.85):
            GRID.append(dict(mode="jacobian",upright=up,kv=kv,kp=.06,blend=blend,cap=.13,max_delta=.45,duration=24,initial_gate=.35))
for up in (.55,.8):
    for kv in (1.,2.):
        GRID.append(dict(mode="gait",upright=up,kv=kv,kp=.4,blend=.8,cap=.60,max_delta=.45,duration=24,initial_gate=.35))
P=G=MODELS=ROWS=None
class BrakeRig(PeakRig):
    def start_peak(self):
        super().start_peak();self.first_upright=None;self.upright_pos=None;self.upright_shift=None
        self.upright_speed=None;self.after_upright_peak=0.;self.after_upright_relative=0.;self.cross_s=None
        self.max_speed=0.
    def advance(self,target,kp=25.,kd=.5,wrench=None):
        self.d.xfrc_applied[:]=0.
        for _ in range(DECIMATION):
            tau=kp*(target-self.d.qpos[self.qa])-kd*self.d.qvel[self.va]
            self.d.ctrl[self.ai]=np.clip(tau,self.m.actuator_ctrlrange[self.ai,0],self.m.actuator_ctrlrange[self.ai,1])
            mujoco.mj_step(self.m,self.d);self.physics_steps+=1
            shift=float(np.linalg.norm(self.d.qpos[:2]-self.origin));self.peak=max(self.peak,shift)
            speed=float(np.linalg.norm(self.d.qvel[:2]));self.max_speed=max(self.max_speed,speed)
            t=self.physics_steps*self.m.opt.timestep
            if self.cross_s is None and shift>.65:self.cross_s=float(t)
            if self.first_upright is None and self.d.xmat[self.base,8]>.94:
                self.first_upright=float(t);self.upright_pos=self.d.qpos[:2].copy();self.upright_shift=shift;self.upright_speed=speed
            if self.upright_pos is not None:
                self.after_upright_peak=max(self.after_upright_peak,shift)
                self.after_upright_relative=max(self.after_upright_relative,float(np.linalg.norm(self.d.qpos[:2]-self.upright_pos)))
    def chrono(self):
        return {"max_displacement_m":self.peak,"physics_steps":self.physics_steps,"first_upright_s":self.first_upright,"first_upright_shift_m":self.upright_shift,
          "first_upright_speed_mps":self.upright_speed,"first_peak_crossing_s":self.cross_s,"max_speed_mps":self.max_speed,
          "after_upright_peak_m":self.after_upright_peak if self.upright_pos is not None else None,
          "after_upright_relative_m":self.after_upright_relative if self.upright_pos is not None else None,
          "after_upright_extra_outward_m":max(0.,self.after_upright_peak-self.upright_shift) if self.upright_pos is not None else None}
def prior_action(o):
    with torch.no_grad():return np.clip(P(torch.from_numpy(o)[None])[0].numpy(),-10,10).astype(np.float32)
def capture_target(rig,param,prior_target):
    """Foot target ahead of measured horizontal COM velocity and excursion.
    Native Jacobian uses current joint geometry only; no scene-map/label input.
    Stance contact creates reaction through bounded PD; no fictitious force."""
    d=rig.d;m=rig.m;disp=d.qpos[:2]-rig.origin
    v=d.qvel[:2];desired=param["kv"]*v+param["kp"]*disp
    norm=np.linalg.norm(desired)
    if norm>param["cap"]:desired*=param["cap"]/norm
    delta=np.zeros(12)
    for leg,name in enumerate(("FL","FR","RL","RR")):
        gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name)
        if gid<0:raise RuntimeError("foot geom absent")
        jacp=np.zeros((3,m.nv));jacr=np.zeros((3,m.nv));mujoco.mj_jacGeom(m,d,jacp,jacr,gid)
        idx=slice(3*leg,3*leg+3);J=jacp[:,rig.va[idx]]
        dq=J.T@np.linalg.solve(J@J.T+.025*np.eye(3),np.r_[desired,0.])
        delta[idx]=np.clip(dq,-param["max_delta"],param["max_delta"])
    b=param["blend"];return np.clip((1-b)*prior_target+b*DEFAULT+delta,rig.lo,rig.hi)
def rollout(m,state,param=None,arm="candidate",capture_sink=None):
    rig=BrakeRig(m);rig.restore(state);rig.start_peak();d=rig.d
    if arm=="v08":
        q=recenter_trial(m,state,P,G,REC,live_rig=rig)
        return {**q,**rig.chrono(),"terminal_success":q["success"],"peak_success":bool(q["success"] and rig.peak<=.65)}
    prev=np.zeros(12,np.float32);gprev=np.zeros(12,np.float32);stable=best=0;events=[];active=0
    start=None;ended=False;finish_t=None;finish_pose=None;begin_pose=None;trace=[]
    initial=rig.observe(prev);eligible=param is not None and initial[5]>param["initial_gate"]
    for t in range(220):
        q0=rig.stance(rig.origin);vel=d.qvel[:2];disp=d.qpos[:2]-rig.origin
        speed=float(np.linalg.norm(vel));outward=float(disp@vel/max(.001,np.linalg.norm(disp)))
        raw=(DEFAULT-CURLED)/.25 if arm=="direct" else prior_action(rig.observe(prev))
        target=np.clip(CURLED+.25*raw,rig.lo,rig.hi);kp=30.;kd=.8
        if eligible and start is None and t<75 and q0["upright"]>param["upright"] and q0["feet"]>=2 and speed>.18 and outward>.08:
            start=t;begin_pose=d.qpos[rig.qa].copy();
            if capture_sink is not None:capture_sink.append({"step":t,"state":rig.capture(),"origin":rig.origin.copy(),"previous_action":prev.copy()})
            events.append({"event":"brake_start","step":t,"shift":q0["displacement_m"],"speed":speed,"upright":q0["upright"],"feet":q0["feet"]})
        if start is not None and not ended:
            if t-start>=param["duration"] or (t-start>=6 and speed<.13) or (t-start>=5 and q0["upright"]<.1):
                ended=True;events.append({"event":"brake_end","step":t,"shift":q0["displacement_m"],"speed":speed,"upright":q0["upright"],"feet":q0["feet"]})
                if q0["upright"]>.80 and q0["feet"]>=2:finish_t=t;finish_pose=d.qpos[rig.qa].copy()
            else:
                active+=1
                if param["mode"]=="jacobian":target=capture_target(rig,param,target)
                else:
                    R=d.xmat[rig.base].reshape(3,3);world=-param["kv"]*vel-param["kp"]*disp;norm=np.linalg.norm(world)
                    if norm>param["cap"]:world*=param["cap"]/norm
                    cmd=R.T@np.r_[world,0.]
                    gprev=G.run(None,{G.get_inputs()[0].name:rig.observe(gprev,walk=True,cmd=np.r_[cmd[:2],0.])[None]})[0].reshape(-1).astype(np.float32)
                    target=np.clip(DEFAULT+.25*gprev,rig.lo,rig.hi);kp=25.;kd=.5
                mix=min(1.,(t-start+1)/3.);target=(1-mix)*begin_pose+mix*target
        if finish_t is not None:
            if q0["upright"]<.55:finish_t=None
            else:
                mix=min(1.,(t-finish_t+1)/8.);target=np.clip((1-mix)*finish_pose+mix*DEFAULT,rig.lo,rig.hi);kp=30.;kd=.8
        # Source history uses the actual applied joint target in source convention.
        prev=np.clip(raw if (start is None or (ended and finish_t is None)) else (target-CURLED)/.25,-10,10).astype(np.float32)
        rig.advance(target,kp,kd);q=rig.stance(rig.origin);stable=stable+1 if q["stable"] else 0;best=max(best,stable)
        trace.append([q["upright"],q["height_m"],q["displacement_m"],rig.peak,q["feet"],q["stable"]])
        if not np.isfinite(d.qpos).all() or q["displacement_m"]>1.5:break
    terminal=bool(t+1==220 and stable*STEP>=1 and q["displacement_m"]<.65)
    return {**q,**rig.chrono(),"steps":t+1,"active_controls":active,"brake_events":events,"terminal_success":terminal,"peak_success":bool(terminal and rig.peak<=.65),"final_stable_s":stable*STEP,"max_stable_s":best*STEP,"trace_sha256":d7.digest(np.asarray(trace))}
def init(cache,rows):
    global P,G,MODELS,ROWS
    torch.set_num_threads(1);P=load(ROOT/"models/terrain_getup_student_v06.npz");G=policy_session(cache)
    MODELS={t:make_model(t,cache) for t in ("open","rubble")};ROWS=rows
def evaluate(rows,param=None,arm="candidate"):
    out=[]
    for row,state in rows:
        if row["status"]!="DYNAMIC_FALL":out.append({**row,"eligible":False,"peak_success":False,"terminal_success":False});continue
        out.append({**row,"eligible":True,**rollout(MODELS[row["terrain"]],state,param,arm)})
    return {"summary":summary(out),"trials":out}
def worker(param):return evaluate(ROWS,param)
def score(r,b):
    s=r["summary"];base=b["summary"]
    regress=sum(max(0,base[k]["peak_success"]-s[k]["peak_success"]) for k in ("left","right","flat","strip"))
    return (-regress,s["all"]["peak_success"],-s["all"]["peak_breaches"],-s["all"]["mean_peak_m"],s["all"]["terminal_success"])
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);ap.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=ap.parse_args()
    cache=ensure_assets(a.cache);a.output.mkdir(parents=True,exist_ok=False);data=a.output/"data"
    for k in ("train","validation","test"):d7.C["v11_"+k]=C[k]
    d7.generate(cache,data,("v11_train",));rows,man=states(data,"v11_train")
    init(cache,rows);base=evaluate(rows,arm="v06");print("train base",base["summary"],flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=C["workers"],mp_context=multiprocessing.get_context("spawn"),initializer=init,initargs=(cache,rows)) as pool:
        for param,r in zip(GRID,pool.map(worker,GRID)):
            results.append({"param":param,"result":r});print("train",param,r["summary"],flush=True)
    chosen=max(results,key=lambda q:score(q["result"],base));param=chosen["param"]
    (a.output/"terrain_contact_brake_v11.json").write_text(json.dumps(param,indent=2)+"\n")
    report={"scope":"native actual walking falls, measured support and velocity brake; physics-substep peak and early contact chronology; no external wrench during recovery","config":C,"grid":GRID,"training_manifest":man,"train_base":base,"search":results,"selected_param":param,
      "actual_control_steps":sum(x.get("steps",0) for r in results for x in r["result"]["trials"]),"actual_physics_steps":sum(x.get("physics_steps",0) for r in results for x in r["result"]["trials"]),"selected":"v06","gates":{}}
    for split in ("validation","test"):
        group="v11_"+split;d7.generate(cache,data,(group,));cases,man=states(data,group)
        arms={k:evaluate(cases,param if k=="candidate" else None,k) for k in ("direct","v06","v08","candidate")}
        ok=gate(arms["candidate"],arms["v06"]) and gate(arms["candidate"],arms["v08"])
        report[split]={"manifest":man,"arms":arms};report["gates"][split]=bool(ok)
        if split=="test" and all(report["gates"].values()):report["selected"]="candidate"
        (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        print(split,{k:v["summary"] for k,v in arms.items()},"gate",ok,flush=True)
if __name__=="__main__":main()
