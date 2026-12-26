# SPDX-License-Identifier: Apache-2.0
"""Native short-horizon contact-brake teacher and learned gain/action selector."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,DEFAULT,STEP
from training_public import terrain_dynamic_fall_v07 as d7
from training_public import terrain_contact_brake_v11 as b
from training_public import terrain_contact_torque_brake_v11 as t
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_peak_recovery_v09 import states,summary,gate
C={"seed":120901,"train":list(range(120700,120710)),"dagger":list(range(120800,120808)),"validation":list(range(120940,120948)),"test":list(range(120960,120972)),"block":4,"duration":22,"epochs":100,"dagger_epochs":60,"batch":64}
ACTIONS=[dict(kv=kv,kp=kp,cap_N=force,cap_tau=tau,preload=preload,min_contacts=1) for kv,kp,force,tau,preload in [(0,0,0,0,0),(100,16,150,10,0),(170,16,150,10,0),(300,24,220,14,0),(450,35,260,18,0),(300,24,220,14,60),(170,16,180,12,100)]]
DIM=57
V11=dict(upright=-.15,kv=170.,kp=16.,cap_N=150.,cap_tau=10.,duration=22,min_contacts=1,initial_gate=.35)
class Rig(t.TorqueRig):
    def force_tau(self,param):
        loaded=self.loaded();tau=np.zeros(12)
        if len(loaded)<param["min_contacts"]:return tau
        f=param["kv"]*self.d.qvel[:2]+param["kp"]*(self.d.qpos[:2]-self.origin)
        norm=np.linalg.norm(f)
        if norm>param["cap_N"]:f*=param["cap_N"]/norm
        f=np.r_[f,-param.get("preload",0.)]/len(loaded)
        for leg,name in enumerate(("FL","FR","RL","RR")):
            gid=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_GEOM,name)
            if gid not in loaded:continue
            jp=np.zeros((3,self.m.nv));jr=np.zeros((3,self.m.nv));mujoco.mj_jacGeom(self.m,self.d,jp,jr,gid)
            idx=slice(3*leg,3*leg+3);tau[idx]=jp[:,self.va[idx]].T@f
        return np.clip(tau,-param["cap_tau"],param["cap_tau"])
def feature(rig,prev,phase):
    d=rig.d;R=d.xmat[rig.base].reshape(3,3);vel=np.zeros(6)
    mujoco.mj_objectVelocity(rig.m,d,mujoco.mjtObj.mjOBJ_BODY,rig.base,vel,1)
    disp=R.T@np.r_[d.qpos[:2]-rig.origin,0.]
    loaded=rig.loaded();mask=[float(mujoco.mj_name2id(rig.m,mujoco.mjtObj.mjOBJ_GEOM,n) in loaded) for n in ("FL","FR","RL","RR")]
    return np.r_[rig.observe(prev),vel[3:],disp,mask,phase/C["duration"],.65-rig.peak].astype(np.float32)
def step_brake(rig,prev,action):
    raw=b.prior_action(rig.observe(prev));target=np.clip(CURLED+.25*raw,rig.lo,rig.hi)
    nonzero=rig.advance_torque(target,ACTIONS[action])
    return raw,nonzero
def branch_teacher(live,prev,phase):
    # Exact full integration states are cloned only for offline lookahead
    # labels. Behavior trajectory itself never overwrites its physical state.
    state=live.capture();choices=[];n=min(C.get("lookahead",C["block"]),C["duration"]-phase);controls=0
    for i in range(len(ACTIONS)):
        q=Rig(live.m);q.restore(state);q.start_peak();q.origin=live.origin.copy();q.peak=live.peak
        a=prev.copy()
        for _ in range(n):a,_=step_brake(q,a,i);controls+=1
        stance=q.stance(q.origin);d=q.d;disp=d.qpos[:2]-q.origin;speed=float(np.linalg.norm(d.qvel[:2]));outward=float(disp@d.qvel[:2]/max(.001,np.linalg.norm(disp)))
        # Measured native future motion, support and orientation: penalize
        # cap breach and excessive outward velocity, reward upright support.
        cost=2*q.peak+12*max(0.,q.peak-.65)**2+1.4*speed**2+2.*max(0.,outward)**2+.6*stance["displacement_m"]-1.0*stance["upright"]-.12*stance["feet"]
        choices.append(float(cost))
    return int(np.argmin(choices)),choices,controls
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer("mean",torch.zeros(DIM));self.register_buffer("std",torch.ones(DIM))
        self.layers=nn.Sequential(nn.Linear(DIM,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,len(ACTIONS)))
    def forward(self,x):return self.layers((x-self.mean)/self.std)
def save(model,path):np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
def load(path):
    m=Net();d=m.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(d):raise ValueError("schema")
        for k,v in d.items():
            a=z[k]
            if a.dtype!=np.float32 or a.shape!=tuple(v.shape) or not np.isfinite(a).all() or (k=="std" and np.any(a<=0)):raise ValueError(k)
            d[k]=torch.from_numpy(a.copy())
        m.load_state_dict(d)
    return m.eval()
def decide(model,x):
    with torch.no_grad():return int(model(torch.from_numpy(x)[None]).argmax(-1)[0])
def choose(rig,prev,phase,behavior,model,label,log):
    x=feature(rig,prev,phase)
    if label or behavior=="teacher":
        target,costs,controls=branch_teacher(rig,prev,phase);log["branch_controls"]+=controls
        if label:
            log["x"].append(x.copy());log["y"].append(target);log["costs"].append(costs)
    if behavior=="teacher":action=target
    elif behavior=="student":action=decide(model,x)
    else:raise ValueError(behavior)
    log["actions"].append(action)
    return action
def newlog():return {"x":[],"y":[],"costs":[],"branch_controls":0,"live_controls":0,"actions":[]}
def entry_rollout(m,state,origin,prev,behavior,model=None,label=True):
    rig=Rig(m);rig.restore(state);rig.start_peak();rig.origin=np.asarray(origin).copy();rig.peak=float(np.linalg.norm(rig.d.qpos[:2]-rig.origin));log=newlog();action=0
    for phase in range(C["duration"]):
        if phase%C["block"]==0:action=choose(rig,prev,phase,behavior,model,label,log)
        prev,_=step_brake(rig,prev,action);log["live_controls"]+=1
    return log
def full(m,state,behavior,model=None,label=False):
    rig=Rig(m);rig.restore(state);rig.start_peak();d=rig.d;prev=np.zeros(12,np.float32);log=newlog()
    active=activephys=stable=best=0;start=None;ended=False;finish=None;finish_pose=None;events=[];trace=[];action=0
    eligible=rig.observe(prev)[5]>.35
    for tick in range(220):
        q0=rig.stance(rig.origin);v=d.qvel[:2];delta=d.qpos[:2]-rig.origin;speed=float(np.linalg.norm(v));outward=float(delta@v/max(.001,np.linalg.norm(delta)))
        if eligible and start is None and tick<75 and q0["upright"]>-.15 and q0["feet"]>=1 and speed>.18 and outward>.05:
            start=tick;events.append({"event":"learned_brake_start","step":tick,"speed":speed,"shift":q0["displacement_m"],"upright":q0["upright"],"feet":q0["feet"]})
        braking=start is not None and not ended
        if braking and (tick-start>=C["duration"] or (tick-start>=6 and speed<.12)):
            ended=True;braking=False;events.append({"event":"learned_brake_end","step":tick,"speed":speed,"shift":q0["displacement_m"],"upright":q0["upright"],"feet":q0["feet"]})
            if q0["upright"]>.85 and q0["feet"]>=2:finish=tick;finish_pose=d.qpos[rig.qa].copy()
        if braking:
            phase=tick-start
            if phase%C["block"]==0:action=choose(rig,prev,phase,behavior,model,label,log)
            prev,n=step_brake(rig,prev,action);active+=1;activephys+=n
        else:
            raw=b.prior_action(rig.observe(prev));target=np.clip(CURLED+.25*raw,rig.lo,rig.hi)
            if finish is not None:
                if q0["upright"]<.55:finish=None
                else:
                    mix=min(1.,(tick-finish+1)/8.);target=np.clip((1-mix)*finish_pose+mix*DEFAULT,rig.lo,rig.hi)
            prev=np.clip(raw if finish is None else (target-CURLED)/.25,-10,10).astype(np.float32);rig.advance(target,30.,.8)
        log["live_controls"]+=1;q=rig.stance(rig.origin);stable=stable+1 if q["stable"] else 0;best=max(best,stable)
        trace.append([q["upright"],q["height_m"],q["displacement_m"],rig.peak,q["feet"],q["stable"]])
        if not np.isfinite(d.qpos).all() or q["displacement_m"]>1.5:break
    term=bool(tick+1==220 and stable*STEP>=1. and q["displacement_m"]<.65)
    return {**q,**rig.chrono(),"steps":tick+1,"active_controls":active,"nonzero_torque_physics_steps":activephys,"brake_events":events,
      "action_choices":log["actions"],"terminal_success":term,"peak_success":bool(term and rig.peak<=.65),"final_stable_s":stable*STEP,"max_stable_s":best*STEP,"trace_sha256":d7.digest(np.asarray(trace))},log
def evaluate(rows,model=None,behavior="student",label=False,arm=None):
    out=[];logs=[]
    for r,s in rows:
        if r["status"]!="DYNAMIC_FALL":out.append({**r,"eligible":False,"peak_success":False,"terminal_success":False});continue
        m=b.MODELS[r["terrain"]]
        if arm=="v11":q=t.rollout(m,s,V11)
        elif arm:q=b.rollout(m,s,arm=arm)
        else:q,l=full(m,s,behavior,model,label);logs.append(l)
        out.append({**r,"eligible":True,**q})
    return {"summary":summary(out),"trials":out},logs
def pack(logs):
    xs=[x for l in logs for x in l["x"]];ys=[y for l in logs for y in l["y"]];cs=[c for l in logs for c in l["costs"]]
    x=np.asarray(xs,np.float32).reshape(-1,DIM);y=np.asarray(ys,np.int64);costs=np.asarray(cs,np.float32)
    return x,y,costs,{"labels":len(y),"classes":np.bincount(y,minlength=len(ACTIONS)).tolist(),"branch_controls":sum(l["branch_controls"] for l in logs),"live_controls":sum(l["live_controls"] for l in logs),"observations_sha256":d7.digest(x),"actions_sha256":d7.digest(y),"costs_sha256":d7.digest(costs)}
def train(model,x,y,epochs,rng,phase,curve):
    xx=torch.from_numpy(x);yy=torch.from_numpy(y);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0004)
    for ep in range(epochs):
        losses=[]
        for idx in np.array_split(rng.permutation(len(y)),max(1,len(y)//C["batch"])):
            pred=model(xx[idx]);loss=nn.functional.cross_entropy(pred,yy[idx]);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
        curve.append({"phase":phase,"epoch":ep+1,"loss":float(np.mean(losses)),"updates":len(losses)})
    model.eval()
def train_data(cache,data,out):
    torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"])
    old=ROOT/"evidence/dynamic_fall_v11_data";rows,_=states(old,"v11_train");new,man=states(data,"v12_train");b.init(cache,rows+new)
    entry=old/"brake_entry_train";em=json.loads((entry/"manifest.json").read_text());entry_logs=[]
    with np.load(entry/"states.npz",allow_pickle=False) as z:
        for r in em["records"]:
            k=r["key"];s=z[k];origin=z[k+"_origin"];prev=z[k+"_prev"]
            assert d7.digest(s)==r["state_sha256"] and d7.digest(origin)==r["origin_sha256"] and d7.digest(prev)==r["prev_action_sha256"]
            entry_logs.append(entry_rollout(b.MODELS[r["terrain"]],s,origin,prev,"teacher"))
    tr,logs=evaluate(rows+new,behavior="teacher",label=True)
    x,y,costs,rec=pack(entry_logs+logs);assert len(y)>0
    print("teacher",rec,tr["summary"],flush=True)
    model=Net();model.mean.copy_(torch.from_numpy(x).mean(0));model.std.copy_(torch.from_numpy(x).std(0).clamp_min(.05));curve=[]
    train(model,x,y,C["epochs"],rng,"BC",curve);save(model,out/"bc.npz")
    dag,_=states(data,"v12_dagger");da,dl=evaluate(dag,model,"student",True)
    dx,dy,dc,drec=pack(dl);print("DAgger",drec,da["summary"],flush=True)
    if len(dy):train(model,np.concatenate([x,dx]),np.concatenate([y,dy]),C["dagger_epochs"],rng,"DAgger",curve)
    save(model,out/"dagger.npz")
    # Fresh validation is untouched until models frozen; only choose among BC/DAgger.
    val,_=states(data,"v12_validation");arms={k:evaluate(val,arm=k)[0] for k in ("v06","v08","v11")}
    for k in ("bc","dagger"):arms[k]=evaluate(val,load(out/(k+".npz")))[0]
    valid=[k for k in ("bc","dagger") if all(gate(arms[k],arms[j]) for j in ("v06","v08","v11"))]
    chosen=max(valid or ["bc","dagger"],key=lambda k:(arms[k]["summary"]["all"]["peak_success"],min(arms[k]["summary"][z]["peak_success"] for z in ("left","right")),-arms[k]["summary"]["all"]["mean_peak_m"]))
    save(load(out/(chosen+".npz")),out/"terrain_learned_contact_brake_v12.npz")
    # Store actual numerical labels generated from public simulator, not external weights.
    np.savez_compressed(out/"labels.npz",bc_obs=x,bc_action=y,bc_costs=costs,dagger_obs=dx,dagger_action=dy,dagger_costs=dc)
    report={"scope":"short-horizon native candidate label teacher and randomly initialized learned gain classifier; branch clones for labels only; live trajectories no overwriting","config":C,"actions":ACTIONS,
      "entry_manifest":em,"fresh_train_manifest":man,"train_teacher":tr,"dagger_collection":da,"bc_receipt":rec,"dagger_receipt":drec,"curve":curve,"validation":arms,"selected_candidate":chosen,"validation_gate":bool(valid),"updates":sum(q["updates"] for q in curve)}
    (out/"training.json").write_text(json.dumps(report,indent=2)+"\n")
    print("validation",chosen,bool(valid),{k:v["summary"] for k,v in arms.items()},flush=True)
def test(cache,data,out):
    rows,_=states(data,"v12_test");b.init(cache,rows);tr=json.loads((out/"training.json").read_text())
    arms={k:evaluate(rows,arm=k)[0] for k in ("direct","v06","v08","v11")}
    arms["candidate"]=evaluate(rows,load(out/"terrain_learned_contact_brake_v12.npz"))[0]
    passed=all(gate(arms["candidate"],arms[k]) for k in ("v06","v08","v11"))
    r={"scope":"fresh full actual fall recovery, independently frozen gain classifier","config":C,"actions":ACTIONS,"validation_gate":tr["validation_gate"],"test_gate":passed,"selected":"candidate" if passed and tr["validation_gate"] else "v06","test":arms}
    (out/"report.json").write_text(json.dumps(r,indent=2)+"\n");print("test",passed,{k:v["summary"] for k,v in arms.items()},flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate_fit","train","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args()
    torch.set_num_threads(1);cache=ensure_assets(a.cache)
    for k in ("train","dagger","validation","test"):d7.C["v12_"+k]=C[k]
    if a.mode=="generate_fit":d7.generate(cache,a.data,("v12_train","v12_dagger","v12_validation"))
    elif a.mode=="train":a.output.mkdir(parents=True,exist_ok=False);train_data(cache,a.data,a.output)
    elif a.mode=="generate_test":d7.generate(cache,a.data,("v12_test",))
    else:test(cache,a.data,a.output)
if __name__=="__main__":main()
