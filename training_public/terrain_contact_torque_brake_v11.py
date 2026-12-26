# SPDX-License-Identifier: Apache-2.0
"""Separate actuator-only contact force feedback braking; no fictitious external force."""
import argparse,json,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch,mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,DEFAULT,DECIMATION,STEP
from training_public import terrain_dynamic_fall_v07 as d7
from training_public import terrain_contact_brake_v11 as b
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_peak_recovery_v09 import states,summary,gate
C={"validation":list(range(111040,111048)),"test":list(range(111060,111072)),"workers":3}
GRID=[]
for up in (-.15,.25,.55):
    for kv in (50.,100.,170.):
        for contact_min in (1,2):
            GRID.append(dict(upright=up,kv=kv,kp=16.,cap_N=150.,cap_tau=10.,duration=22,min_contacts=contact_min,initial_gate=.35))
class TorqueRig(b.BrakeRig):
    def loaded(self):
        feet=set()
        for i,c in enumerate(self.d.contact[:self.d.ncon]):
            g,h=int(c.geom1),int(c.geom2)
            if g in self.feet and int(self.m.geom_bodyid[h])==0:f=g
            elif h in self.feet and int(self.m.geom_bodyid[g])==0:f=h
            else:continue
            force=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,i,force)
            if force[0]>1.:feet.add(f)
        return feet
    def force_tau(self,param):
        loaded=self.loaded();tau=np.zeros(12)
        if len(loaded)<param["min_contacts"]:return tau
        # Desired COM reaction opposes velocity/excursion. Command foot
        # force in opposite direction through motor torque J^T F; ground
        # contact provides any realized reaction, no external wrench.
        f=param["kv"]*self.d.qvel[:2]+param["kp"]*(self.d.qpos[:2]-self.origin)
        norm=np.linalg.norm(f)
        if norm>param["cap_N"]:f*=param["cap_N"]/norm
        f=np.r_[f/len(loaded),0.]
        for leg,name in enumerate(("FL","FR","RL","RR")):
            gid=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_GEOM,name)
            if gid not in loaded:continue
            j=np.zeros((3,self.m.nv));rot=np.zeros((3,self.m.nv));mujoco.mj_jacGeom(self.m,self.d,j,rot,gid)
            idx=slice(3*leg,3*leg+3);tau[idx]=j[:,self.va[idx]].T@f
        return np.clip(tau,-param["cap_tau"],param["cap_tau"])
    def advance_torque(self,target,param):
        self.d.xfrc_applied[:]=0.;active=0
        for _ in range(DECIMATION):
            extra=self.force_tau(param);active+=int(np.any(extra))
            tau=30.*(target-self.d.qpos[self.qa])-.8*self.d.qvel[self.va]+extra
            self.d.ctrl[self.ai]=np.clip(tau,self.m.actuator_ctrlrange[self.ai,0],self.m.actuator_ctrlrange[self.ai,1])
            mujoco.mj_step(self.m,self.d);self.physics_steps+=1
            shift=float(np.linalg.norm(self.d.qpos[:2]-self.origin));self.peak=max(self.peak,shift)
            speed=float(np.linalg.norm(self.d.qvel[:2]));self.max_speed=max(self.max_speed,speed);t=self.physics_steps*self.m.opt.timestep
            if self.cross_s is None and shift>.65:self.cross_s=float(t)
            if self.first_upright is None and self.d.xmat[self.base,8]>.94:
                self.first_upright=float(t);self.upright_pos=self.d.qpos[:2].copy();self.upright_shift=shift;self.upright_speed=speed
            if self.upright_pos is not None:
                self.after_upright_peak=max(self.after_upright_peak,shift)
                self.after_upright_relative=max(self.after_upright_relative,float(np.linalg.norm(self.d.qpos[:2]-self.upright_pos)))
        return active
def rollout(m,state,param,capture_sink=None):
    rig=TorqueRig(m);rig.restore(state);rig.start_peak();d=rig.d;prev=np.zeros(12,np.float32)
    active=active_phys=stable=best=0;start=None;ended=False;trace=[];events=[];finish_t=None;finish_pose=None
    eligible=rig.observe(prev)[5]>param["initial_gate"]
    for t in range(220):
        q0=rig.stance(rig.origin);v=d.qvel[:2];disp=d.qpos[:2]-rig.origin;speed=float(np.linalg.norm(v))
        outward=float(disp@v/max(.001,np.linalg.norm(disp)))
        raw=b.prior_action(rig.observe(prev));target=np.clip(CURLED+.25*raw,rig.lo,rig.hi)
        if eligible and start is None and t<75 and q0["upright"]>param["upright"] and q0["feet"]>=param["min_contacts"] and speed>.18 and outward>.05:
            start=t;
            if capture_sink is not None:capture_sink.append({"step":t,"state":rig.capture(),"origin":rig.origin.copy(),"previous_action":prev.copy()})
            events.append({"event":"torque_brake_start","step":t,"speed":speed,"shift":q0["displacement_m"],"upright":q0["upright"],"feet":q0["feet"]})
        braking=start is not None and not ended
        if braking and (t-start>=param["duration"] or (t-start>=6 and speed<.12)):
            ended=True;braking=False;events.append({"event":"torque_brake_end","step":t,"speed":speed,"shift":q0["displacement_m"],"upright":q0["upright"],"feet":q0["feet"]})
            if q0["upright"]>.85 and q0["feet"]>=2:finish_t=t;finish_pose=d.qpos[rig.qa].copy()
        if finish_t is not None:
            if q0["upright"]<.55:finish_t=None
            else:
                mix=min(1.,(t-finish_t+1)/8);target=np.clip((1-mix)*finish_pose+mix*DEFAULT,rig.lo,rig.hi)
        prev=np.clip(raw if finish_t is None else (target-CURLED)/.25,-10,10).astype(np.float32)
        if braking:active+=1;active_phys+=rig.advance_torque(target,param)
        else:rig.advance(target,30.,.8)
        q=rig.stance(rig.origin);stable=stable+1 if q["stable"] else 0;best=max(best,stable)
        trace.append([q["upright"],q["height_m"],q["displacement_m"],rig.peak,q["feet"],q["stable"]])
        if not np.isfinite(d.qpos).all() or q["displacement_m"]>1.5:break
    terminal=bool(t+1==220 and stable*STEP>=1 and q["displacement_m"]<.65)
    return {**q,**rig.chrono(),"steps":t+1,"active_controls":active,"nonzero_torque_physics_steps":active_phys,"brake_events":events,"terminal_success":terminal,"peak_success":bool(terminal and rig.peak<=.65),"final_stable_s":stable*STEP,"max_stable_s":best*STEP,"trace_sha256":d7.digest(np.asarray(trace))}
def evaluate(rows,param):
    out=[]
    for row,state in rows:
        if row["status"]!="DYNAMIC_FALL":out.append({**row,"eligible":False,"peak_success":False,"terminal_success":False});continue
        out.append({**row,"eligible":True,**rollout(b.MODELS[row["terrain"]],state,param)})
    return {"summary":summary(out),"trials":out}
def worker(param):return evaluate(b.ROWS,param)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--train-data",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=ap.parse_args()
    cache=ensure_assets(a.cache);a.output.mkdir(parents=True,exist_ok=False);data=a.output/"data"
    rows,man=states(a.train_data,"v11_train");b.init(cache,rows);base=b.evaluate(rows,arm="v06");results=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context("spawn"),initializer=b.init,initargs=(cache,rows)) as pool:
        for param,r in zip(GRID,pool.map(worker,GRID)):
            results.append({"param":param,"result":r});print("train",param,r["summary"],flush=True)
    chosen=max(results,key=lambda q:b.score(q["result"],base));param=chosen["param"]
    (a.output/"terrain_contact_torque_brake_v11.json").write_text(json.dumps(param,indent=2)+"\n")
    report={"scope":"separate actuator-only contact Jacobian transpose velocity feedback at native physics substeps; actual contacts; no external wrench","config":C,"grid":GRID,"training_manifest":man,"train_base":base,"search":results,"selected_param":param,"actual_control_steps":sum(x.get("steps",0) for r in results for x in r["result"]["trials"]),"actual_physics_steps":sum(x.get("physics_steps",0) for r in results for x in r["result"]["trials"]),"selected":"v06","gates":{}}
    for split in ("validation","test"):
        group="v11_torque_"+split;d7.C[group]=C[split];d7.generate(cache,data,(group,));cases,man=states(data,group)
        arms={k:b.evaluate(cases,None,k) for k in ("direct","v06","v08")};arms["candidate"]=evaluate(cases,param)
        ok=gate(arms["candidate"],arms["v06"]) and gate(arms["candidate"],arms["v08"])
        report[split]={"manifest":man,"arms":arms};report["gates"][split]=bool(ok)
        if split=="test" and all(report["gates"].values()):report["selected"]="candidate"
        (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n");print(split,{k:v["summary"] for k,v in arms.items()},"gate",ok,flush=True)
if __name__=="__main__":main()
