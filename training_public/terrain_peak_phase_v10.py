# SPDX-License-Identifier: Apache-2.0
"""Two-window state-feedback peak-constrained recovery search; simulation only."""
import argparse,json,hashlib,math,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,policy_session,DEFAULT,STEP,DECIMATION
from training_public import terrain_dynamic_fall_v07 as d7
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_dynamic_recovery_symmetry_v07 import Reflect
from training_public.terrain_dynamic_recenter_v08 import trial as recenter_trial
from training_public.terrain_peak_recovery_v09 import states,summary,gate
C={"seed":100901,"validation":list(range(100940,100948)),"test":list(range(100960,100972)),"population":10,"generations":4,"workers":3,"peak_m":.65,"horizon":220}
# 2 windows each mirror blend, gain, hip, side thigh, side calf.
# Then gyro feedback, body-frame excursion feedback, inversion gate, duration.
LO=np.array([0.,.25,-4.,-4.,-4.]*2+[-2.,-5.,-.2,40.])
HI=np.array([1.,1.35,4.,4.,4.]*2+[2.,5.,.85,100.])
ZERO=np.array([0.,1.,0.,0.,0.]*2+[0.,0.,.45,65.])
REC={"goal":.43,"speed":.55,"trigger":.57,"latest_start":100,"latest_stop":140,"finish_direct":True}
P=None;M=None;G=None;MODELS=None;ROWS=None
class PeakRig(d7.Rig):
    def start_peak(self):
        self.origin=self.d.qpos[:2].copy();self.peak=0.;self.physics_steps=0
    def advance(self,target,kp=25.,kd=.5,wrench=None):
        self.d.xfrc_applied[:]=0.
        if wrench is not None:self.d.xfrc_applied[self.base]=wrench
        for _ in range(DECIMATION):
            tau=kp*(target-self.d.qpos[self.qa])-kd*self.d.qvel[self.va]
            self.d.ctrl[self.ai]=np.clip(tau,self.m.actuator_ctrlrange[self.ai,0],self.m.actuator_ctrlrange[self.ai,1])
            mujoco.mj_step(self.m,self.d);self.physics_steps+=1
            self.peak=max(self.peak,float(np.linalg.norm(self.d.qpos[:2]-self.origin)))
def actor(a,o):
    with torch.no_grad():return a(torch.from_numpy(o)[None])[0].numpy()
def rollout(m,state,p,mirror,params=None,direct=False,arm=""):
    rig=PeakRig(m);rig.restore(state);rig.start_peak();d=rig.d
    if arm=="v08_recenter":
        q=recenter_trial(m,state,p,G,REC,live_rig=rig)
        return {**q,"max_displacement_m":rig.peak,"physics_steps":rig.physics_steps,"terminal_success":q["success"],"peak_success":bool(q["success"] and rig.peak<=.65)}
    prev=np.zeros(12,np.float32);stable=best=0;trace=[];side=np.array([1.,-1.,1.,-1.])
    active=0;initial=rig.observe(prev);direction=float(np.sign(initial[0] if abs(initial[0])>.05 else initial[4])) or 1.
    # Gate based on initial measured gravity z; no direction metadata.
    enabled=params is not None and not np.array_equal(np.asarray(params),ZERO) and initial[5]>params[12]
    for t in range(C["horizon"]):
        o=rig.observe(prev)
        raw=(DEFAULT-CURLED)/.25 if direct else actor(p,o)
        if enabled and t<int(params[13]) and o[5]>-.85:
            active+=1;window=0 if t<int(params[13]*.42) else 1
            mix,scale,hip,thigh,calf=params[window*5:window*5+5]
            R=d.xmat[rig.base].reshape(3,3);body_disp=R.T@np.r_[d.qpos[:2]-rig.origin,0.]
            off=np.zeros(12);off[0::3]=direction*hip+params[10]*o[0]+params[11]*body_disp[1]
            off[1::3]=direction*thigh*side;off[2::3]=direction*calf*side
            w=min(1.,(params[13]-t)/8.,max(0.,(o[5]+.85)/.3))
            raw=(1-w)*raw+w*(scale*((1-mix)*raw+mix*actor(mirror,o))+np.clip(off,-5,5))
        prev=np.clip(raw,-10,10).astype(np.float32)
        rig.advance(np.clip(CURLED+.25*prev,rig.lo,rig.hi),30.,.8)
        q=rig.stance(rig.origin);stable=stable+1 if q["stable"] else 0;best=max(best,stable)
        trace.append([q["upright"],q["height_m"],q["displacement_m"],rig.peak,q["feet"],q["stable"]])
        if not np.isfinite(d.qpos).all() or q["displacement_m"]>1.5:break
    terminal=bool(t+1==220 and stable*STEP>=1. and q["displacement_m"]<.65)
    return {**q,"steps":t+1,"physics_steps":rig.physics_steps,"active_controls":active,"max_displacement_m":rig.peak,"final_stable_s":stable*STEP,
        "max_stable_s":best*STEP,"terminal_success":terminal,"peak_success":bool(terminal and rig.peak<=.65),"trace_sha256":d7.digest(np.asarray(trace))}
def init(cache,rows):
    global P,M,G,MODELS,ROWS
    torch.set_num_threads(1);P=load(ROOT/"models/terrain_getup_student_v06.npz");M=Reflect(P);G=policy_session(cache)
    MODELS={t:make_model(t,cache) for t in ("open","rubble")};ROWS=rows
def evaluate(rows,params=None,arm="candidate"):
    out=[]
    for row,state in rows:
        if row["status"]!="DYNAMIC_FALL":out.append({**row,"eligible":False,"peak_success":False,"terminal_success":False});continue
        out.append({**row,"eligible":True,**rollout(MODELS[row["terrain"]],state,P,M,params,arm=="direct",arm)})
    return {"summary":summary(out),"trials":out}
def worker(p):return evaluate(ROWS,p)
def score(r,b):
    a=r["summary"];base=b["summary"];reg=sum(max(0,base[k]["peak_success"]-a[k]["peak_success"]) for k in ("left","right","flat","strip"))
    # Full horizon. Peak penalty always same measured substep metric.
    return (-reg,a["all"]["peak_success"],a["all"]["terminal_success"],-a["all"]["mean_peak_m"])
def train_rows():
    path=ROOT/"evidence"
    a,_=states(path/"dynamic_fall_v09_data","v09_train")
    b,_=states(path/"dynamic_fall_v08_data","v08_train")
    a=[(r,s) for r,s in a if r["status"]=="DYNAMIC_FALL"]
    b=[(r,s) for r,s in b if r["status"]=="DYNAMIC_FALL"]
    # Fixed stratified subset prior to evaluation; only train archive.
    extra=[q for q in b if q[0]["direction"]==-1][:6]+[q for q in b if q[0]["direction"]==1][:2]
    return a+extra
def main():
    a=argparse.ArgumentParser();a.add_argument("--output",type=Path,required=True);a.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a.add_argument("--population",type=int,default=C["population"]);a.add_argument("--generations",type=int,default=C["generations"]);z=a.parse_args()
    cache=ensure_assets(z.cache);z.output.mkdir(parents=True,exist_ok=False)
    train=train_rows();init(cache,train);base=evaluate(train,arm="v06");print("baseline",base["summary"],flush=True)
    rng=np.random.default_rng(C["seed"]);best=ZERO.copy();best_result=base;mu=ZERO.copy();sigma=(HI-LO)*.27;history=[]
    with ProcessPoolExecutor(max_workers=C["workers"],mp_context=multiprocessing.get_context("spawn"),initializer=init,initargs=(cache,train)) as pool:
        for gen in range(z.generations):
            pop=[best.copy()]
            if gen==0:
                for mix in (1.,.5):
                    v=ZERO.copy();v[0]=v[5]=mix;v[12]=-.15;pop.append(v)
            while len(pop)<z.population:pop.append(np.clip(mu+rng.normal(size=14)*sigma,LO,HI))
            # Stream receipts: action search actual full recovery horizons.
            r=list(pool.map(worker,pop))
            for q,v in zip(r,pop):
                if score(q,base)>score(best_result,base):best=v.copy();best_result=q
            idx=sorted(range(len(pop)),key=lambda i:score(r[i],base),reverse=True)[:max(2,z.population//3)]
            elite=np.stack([pop[i] for i in idx]);mu=.2*mu+.8*elite.mean(0);sigma=np.maximum(.06*(HI-LO),.25*sigma+.75*elite.std(0))
            history.append({"generation":gen,"parameters":[p.tolist() for p in pop],"trials":r,"best":best.tolist(),"best_summary":best_result["summary"]})
            print("gen",gen,"best",best.tolist(),best_result["summary"],flush=True)
            (z.output/"search.json").write_text(json.dumps(history)+"\n")
    np.savez_compressed(z.output/"terrain_peak_phase_v10.npz",params=best)
    report={"scope":"train-only measured gravity/gyro/excursion feedback two windows; peak sampled every native 2ms step; no early stop on peak","config":C,"train_rows":[r for r,_ in train],"train_baseline":base,"search":history,"candidate_params":best.tolist(),"selected":"v06","gates":{},"actual_control_steps":sum(t.get("steps",0) for h in history for r in h["trials"] for t in r["trials"]),"actual_physics_steps":sum(t.get("physics_steps",0) for h in history for r in h["trials"] for t in r["trials"])}
    for split in ("validation","test"):
        group="v10_"+split;d7.C[group]=C[split];d7.generate(cache,z.output/"data",(group,));rows,man=states(z.output/"data",group)
        arms={k:evaluate(rows,best if k=="candidate" else None,k) for k in ("direct","v06","v08_recenter","candidate")}
        passed=gate(arms["candidate"],arms["v06"]) and gate(arms["candidate"],arms["v08_recenter"])
        report[split]={"manifest":man,"arms":arms};report["gates"][split]=bool(passed)
        if split=="test" and all(report["gates"].values()):report["selected"]="candidate"
        (z.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        print(split,{k:v["summary"] for k,v in arms.items()},"gate",passed,flush=True)
if __name__=="__main__":main()
