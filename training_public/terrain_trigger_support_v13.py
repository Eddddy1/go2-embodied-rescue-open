# SPDX-License-Identifier: Apache-2.0
"""Learned intervention at measured dynamic fall trigger, before passive settle."""
import argparse,json,gzip,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch,mujoco
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,STEP,DECIMATION
from training_public import terrain_dynamic_fall_v07 as d7
from training_public import terrain_contact_brake_v11 as b
from training_public import terrain_learned_contact_brake_v12 as v12
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_peak_recovery_v09 import summary,gate
C={"seed":130981,"train":list(range(130700,130706)),"validation":list(range(130940,130948)),"test":list(range(130960,130972)),"early_controls":7,"horizon":227,"epochs":150,"workers":2}
A=["delayed_passive","prior_immediate","stand_PD","prepare_feet","prepare_brake","prior_brake"]
DIM=56
class Rig(v12.Rig):
    def start_peak(self):
        super().start_peak();self.active_substeps=0;self.force_sum=0.;self.first_load_s=None;self.first_active_s=None;self.contact_peak=0.
    def measured_force(self):
        total=0.
        for i,c in enumerate(self.d.contact[:self.d.ncon]):
            g,h=int(c.geom1),int(c.geom2)
            if (g in self.feet and int(self.m.geom_bodyid[h])==0) or (h in self.feet and int(self.m.geom_bodyid[g])==0):
                f=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,i,f);total+=max(0.,float(f[0]))
        return total
    def prepare(self,prior):
        # Foot-down preparation from measured world-frame geometry and velocity.
        # No ground truth future state or externally applied force.
        vel=self.d.qvel[:2];delta=.12*vel
        n=np.linalg.norm(delta)
        if n>.12:delta*=.12/n
        dq=np.zeros(12)
        for i,name in enumerate(("FL","FR","RL","RR")):
            gid=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_GEOM,name)
            jp=np.zeros((3,self.m.nv));jr=np.zeros((3,self.m.nv));mujoco.mj_jacGeom(self.m,self.d,jp,jr,gid)
            ix=slice(3*i,3*i+3);J=jp[:,self.va[ix]]
            xyz=np.r_[delta,-.12]
            dq[ix]=np.clip(J.T@np.linalg.solve(J@J.T+.02*np.eye(3),xyz),-.45,.45)
        return np.clip(.5*prior+.5*DEFAULT+dq,self.lo,self.hi)
    def step_native(self,target,mode,early):
        self.d.xfrc_applied[:]=0.
        for _ in range(DECIMATION):
            if mode=="delayed_passive":self.d.ctrl[:]=0.
            else:
                extra=self.force_tau(dict(kv=170.,kp=16.,cap_N=150.,cap_tau=10.,preload=60.,min_contacts=1)) if mode.endswith("brake") else np.zeros(12)
                tau=30.*(target-self.d.qpos[self.qa])-.8*self.d.qvel[self.va]+extra
                self.d.ctrl[self.ai]=np.clip(tau,self.m.actuator_ctrlrange[self.ai,0],self.m.actuator_ctrlrange[self.ai,1])
            if early and np.any(self.d.ctrl):
                self.active_substeps+=1
                if self.first_active_s is None:self.first_active_s=self.physics_steps*self.m.opt.timestep
            mujoco.mj_step(self.m,self.d);self.physics_steps+=1
            shift=float(np.linalg.norm(self.d.qpos[:2]-self.origin));self.peak=max(self.peak,shift)
            speed=float(np.linalg.norm(self.d.qvel[:2]));self.max_speed=max(self.max_speed,speed);tm=self.physics_steps*self.m.opt.timestep
            if self.cross_s is None and shift>.65:self.cross_s=tm
            if self.first_upright is None and self.d.xmat[self.base,8]>.94:
                self.first_upright=tm;self.upright_pos=self.d.qpos[:2].copy();self.upright_shift=shift;self.upright_speed=speed
            if self.upright_pos is not None:
                self.after_upright_peak=max(self.after_upright_peak,shift);self.after_upright_relative=max(self.after_upright_relative,float(np.linalg.norm(self.d.qpos[:2]-self.upright_pos)))
            if early:
                force=self.measured_force();self.force_sum+=force*self.m.opt.timestep;self.contact_peak=max(self.contact_peak,force)
                if force>1 and self.first_load_s is None:self.first_load_s=tm
def feature(r):
    d=r.d;R=d.xmat[r.base].reshape(3,3);vel=np.zeros(6);mujoco.mj_objectVelocity(r.m,d,mujoco.mjtObj.mjOBJ_BODY,r.base,vel,1)
    feet=[]
    for name in ("FL","FR","RL","RR"):
        gid=mujoco.mj_name2id(r.m,mujoco.mjtObj.mjOBJ_GEOM,name);feet.extend([float(d.geom_xpos[gid,2]-d.qpos[2]),float(gid in r.loaded())])
    return np.r_[r.observe(np.zeros(12,np.float32)),vel[3:],feet].astype(np.float32)
def rollout(m,trigger,settled,action):
    r=Rig(m);r.restore(trigger);r.start_peak();prev=np.zeros(12,np.float32);d=r.d;stable=best=0;trace=[];post=None;postpeak=0.;early_hash=None
    for tick in range(C["horizon"]):
        early=tick<C["early_controls"];mode=A[action] if early else "prior_immediate"
        raw=b.prior_action(r.observe(prev));target=np.clip(CURLED+.25*raw,r.lo,r.hi)
        if mode=="stand_PD":target=DEFAULT.copy()
        elif mode.startswith("prepare"):target=r.prepare(target)
        if mode=="delayed_passive":prev[:]=0
        else:prev=np.clip((target-CURLED)/.25,-10,10).astype(np.float32)
        r.step_native(target,mode,early)
        if tick==C["early_controls"]-1:
            early_hash=d7.digest(r.capture());post=d.qpos[:2].copy()
            if action==0:assert np.array_equal(r.capture(),settled),"original passive vector mismatch"
        if post is not None:postpeak=max(postpeak,float(np.linalg.norm(d.qpos[:2]-post)))
        q=r.stance(r.origin);stable=stable+1 if q["stable"] else 0;best=max(best,stable)
        trace.append([q["upright"],q["displacement_m"],r.peak,q["feet"],q["stable"]])
        if not np.isfinite(d.qpos).all() or q["displacement_m"]>1.5:break
    terminal=bool(tick+1==C["horizon"] and stable*STEP>=1. and q["displacement_m"]<.65)
    return {**q,**r.chrono(),"steps":tick+1,"terminal_success":terminal,"peak_success":bool(terminal and r.peak<=.65),"final_stable_s":stable*STEP,"max_stable_s":best*STEP,"early_action":A[action],"early_active_substeps":r.active_substeps,"early_first_active_s":r.first_active_s,"early_foot_normal_impulse_Ns":r.force_sum,"early_foot_peak_normal_N":r.contact_peak,"early_first_loaded_s":r.first_load_s,"early_state_sha256":early_hash,"after_early_end_peak_20ms_m":postpeak,"trace_sha256":d7.digest(np.asarray(trace))}
def rows(path):
    man=json.loads((path/"manifest.json").read_text());out=[]
    with np.load(path/"states.npz",allow_pickle=False) as z:
        for i,row in enumerate(man["rows"]):
            s=z[f"state_{i}"];t=z[f"trigger_{i}"];assert d7.digest(s)==row["state_sha256"] and d7.digest(t)==row["state_at_trigger_sha256"]
            out.append((row,t,s))
    return out,man
def choice_key(q):
    return (q["peak_success"],q["terminal_success"],-q["max_displacement_m"],q["upright"])
def train_case(item):
    row,t,s=item
    if row["status"]!="DYNAMIC_FALL":return {"row":row,"eligible":False}
    m=b.MODELS[row["terrain"]];r=Rig(m);r.restore(t);x=feature(r)
    qs=[rollout(m,t,s,i) for i in range(len(A))];y=max(range(len(A)),key=lambda i:choice_key(qs[i]))
    return {"row":row,"eligible":True,"x":x.tolist(),"y":y,"branches":qs}
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer("mean",torch.zeros(DIM));self.register_buffer("std",torch.ones(DIM));self.m=nn.Sequential(nn.Linear(DIM,32),nn.Tanh(),nn.Linear(32,len(A)))
    def forward(self,x):return self.m((x-self.mean)/self.std)
def save(model,path):
    np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
def load(path):
    n=Net();sd=n.state_dict()
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)==set(sd)
        for k in sd:
            a=z[k];assert a.dtype==np.float32 and a.shape==tuple(sd[k].shape) and np.isfinite(a).all() and (k!="std" or np.all(a>0));sd[k]=torch.tensor(a)
    n.load_state_dict(sd);return n.eval()
def eval_cases(cases,model,arm):
    out=[]
    for row,t,s in cases:
        if row["status"]!="DYNAMIC_FALL":out.append({**row,"eligible":False,"peak_success":False,"terminal_success":False});continue
        m=b.MODELS[row["terrain"]]
        if arm=="old_v06_postsettle":q=b.rollout(m,s,arm="v06")
        else:
            if arm=="learned":
                r=Rig(m);r.restore(t)
                with torch.no_grad():a=int(model(torch.from_numpy(feature(r))[None]).argmax())
            else:a=A.index(arm)
            q=rollout(m,t,s,a)
        out.append({**row,"eligible":True,**q})
    return {"summary":summary(out),"trials":out}
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate","train","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache)
    for k in ("train","validation","test"):d7.C["v13_"+k]=C[k]
    if a.mode=="generate":d7.generate(cache,a.data,("v13_train","v13_validation","v13_test"));return
    if a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=False);torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"])
        groups=[ROOT/"evidence/dynamic_fall_v11_data/v11_train",ROOT/"evidence/dynamic_fall_v12_data/v12_train",a.data/"v13_train"]
        training=[];man=[]
        for path in groups:
            x,m=rows(path);training+=x;man.append(m)
        with ProcessPoolExecutor(max_workers=C["workers"],mp_context=multiprocessing.get_context("spawn"),initializer=b.init,initargs=(cache,[])) as pool:
            trials=[]
            for r in pool.map(train_case,training):
                trials.append(r);print("train",r["row"]["seed"],r.get("y"),flush=True)
        valid=[r for r in trials if r["eligible"]];x=np.asarray([r["x"] for r in valid],np.float32);y=np.asarray([r["y"] for r in valid],np.int64)
        model=Net();model.mean.copy_(torch.tensor(x).mean(0));model.std.copy_(torch.tensor(x).std(0).clamp_min(.05));opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005);curve=[]
        for e in range(C["epochs"]):
            losses=[]
            for ix in np.array_split(rng.permutation(len(y)),3):
                loss=nn.functional.cross_entropy(model(torch.tensor(x[ix])),torch.tensor(y[ix]));opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
            curve.append(float(np.mean(losses)))
        save(model,a.output/"model.npz");np.savez_compressed(a.output/"labels.npz",observations=x,actions=y)
        report={"config":C,"actions":A,"training_manifests":man,"branches":trials,"labels":len(y),"class_counts":np.bincount(y,minlength=len(A)).tolist(),"branch_controls":sum(q["steps"] for r in valid for q in r["branches"]),"branch_substeps":sum(q["physics_steps"] for r in valid for q in r["branches"]),"updates":450,"loss":curve,"label_obs_hash":d7.digest(x),"label_action_hash":d7.digest(y)}
        (a.output/"training.json").write_text(json.dumps(report,indent=2)+"\n")
    b.init(cache,[])
    model=load(a.output/"model.npz")
    split="validation" if a.mode=="train" else "test"
    cases,man=rows(a.data/("v13_"+split))
    arms={k:eval_cases(cases,model,k) for k in ("delayed_passive","prior_immediate","learned","old_v06_postsettle")}
    passed=gate(arms["learned"],arms["delayed_passive"])
    report={"scope":"trigger-origin 4.54s matched intervention, original delayed passive 140ms exact state replay. old_v06_postsettle separate 4.4s different origin; no cross-protocol comparison gate","config":C,"actions":A,"manifest":man,"arms":arms,"gate":passed}
    (a.output/(split+".json")).write_text(json.dumps(report,indent=2)+"\n");print(split,passed,{k:v["summary"] for k,v in arms.items()},flush=True)
if __name__=="__main__":main()
