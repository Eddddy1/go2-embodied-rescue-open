# SPDX-License-Identifier: Apache-2.0
"""New constrained-recovery composition: upright -> bounded recenter -> final stance; no reset."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,policy_session,DEFAULT,STEP
from training_public import terrain_dynamic_fall_v07 as d7
from training_public.terrain_dynamic_residual_v08 import recover,gate,prior_action
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_getup_student_v06 import load
VAL=list(range(81040,81052));TEST=list(range(81060,81080))
# Finite predetermined controller grid, all tuned only on original v08 TRAIN.
GRID=[{"goal":goal,"speed":speed,"trigger":.57,"latest_start":120,"latest_stop":150} for goal in (.35,.43,.50) for speed in (.35,.55)]

def trial(m,state,prior,gait,param,live_rig=None):
    rig=d7.Rig(m) if live_rig is None else live_rig
    if live_rig is None:rig.restore(state)
    elif rig.m is not m or not np.array_equal(rig.capture(),state):raise ValueError("live handoff state mismatch")
    d=rig.d;origin=d.qpos[:2].copy();prev=np.zeros(12,np.float32);gprev=np.zeros(12,np.float32);stable=best=0;maxshift=0.;upright_run=0
    stage="recover";events=[];trace=[];starttarget=None;start_t=0;finish_t=0;finish_pose=None;gait_used=False;name=gait.get_inputs()[0].name
    for t in range(220):
        if stage=="recenter":
            R=d.xmat[rig.base].reshape(3,3);delta=origin-d.qpos[:2];body=R.T@np.r_[delta,0.]
            cmd=np.clip(2.0*body[:2],-param["speed"],param["speed"]);norm=np.linalg.norm(cmd)
            if norm>param["speed"]:cmd*=param["speed"]/norm
            ramp=min(1.,(t-start_t+1)/8.)
            o=rig.observe(gprev,walk=True,cmd=np.r_[cmd,0.]*ramp)
            gprev=gait.run(None,{name:o[None]})[0].reshape(-1).astype(np.float32)
            target=np.clip(DEFAULT+.25*np.clip(gprev,-100,100),rig.lo,rig.hi)
            rig.advance((1-ramp)*starttarget+ramp*target,25.,.5)
        elif stage=="finish" and param.get("finish_direct",False):
            mix=min(1.,(t-finish_t+1)/8.)
            rig.advance(np.clip((1-mix)*finish_pose+mix*DEFAULT,rig.lo,rig.hi),30.,.8)
        else:
            # Same prior as the baseline, reset only controller history when
            # switching out of gait; preserve all physical state.
            prev=prior_action(prior,rig.observe(prev));rig.advance(np.clip(CURLED+.25*prev,rig.lo,rig.hi),30.,.8)
        q=rig.stance(origin);shift=q["displacement_m"];maxshift=max(maxshift,shift)
        stable=stable+1 if q["stable"] else 0;best=max(best,stable)
        upright_run=upright_run+1 if q["upright"]>.93 and .23<q["height_m"]<.44 and q["feet"]>=3 and q["speed_mps"]<.40 and q["angular_rad_s"]<.8 else 0
        if stage=="recover" and not gait_used and upright_run>=3 and shift>param["trigger"] and t<param["latest_start"]:
            events.append({"event":"recenter_start","step":t+1,"shift_m":shift});stage="recenter";gait_used=True;start_t=t+1;starttarget=d.qpos[rig.qa].copy();gprev[:]=0
        elif stage=="recenter" and (shift<=param["goal"] or t>=param["latest_stop"] or q["upright"]<.65):
            events.append({"event":"recenter_stop","step":t+1,"shift_m":shift});stage="finish";prev[:]=0;finish_pose=d.qpos[rig.qa].copy();finish_t=t+1
        trace.append([q["upright"],q["height_m"],shift,q["feet"],q["stable"]])
        if shift>1.5 or not np.isfinite(d.qpos).all():break
    return {**q,"steps":t+1,"final_stable_s":stable*STEP,"max_stable_s":best*STEP,"max_displacement_m":maxshift,"success":bool(t+1==220 and stable*STEP>=1. and q["displacement_m"]<.65),"trace_sha256":d7.digest(np.asarray(trace)),"recenter_events":events}

def evaluate(cache,data,group,prior,gait,param):
    p=data/group;manifest=json.loads((p/"manifest.json").read_text());models={t:make_model(t,cache) for t in ("open","rubble")};rows=[]
    with np.load(p/"states.npz",allow_pickle=False) as z:
        for i,row in enumerate(manifest["rows"]):
            if row["status"]!="DYNAMIC_FALL":rows.append({**row,"eligible":False,"success":False});continue
            state=z[f"state_{i}"];assert d7.digest(state)==row["state_sha256"]
            r=recover(models[row["terrain"]],state,prior,actor=prior) if param is None else trial(models[row["terrain"]],state,prior,gait,param)
            rows.append({**row,"eligible":True,**r})
    filters={"all":lambda r:True,"left":lambda r:r["direction"]==-1,"right":lambda r:r["direction"]==1,"flat":lambda r:r["terrain"]=="open","strip":lambda r:r["terrain"]=="rubble"}
    summary={}
    for k,f in filters.items():
        a=[r for r in rows if f(r)];b=[r for r in a if r["eligible"]]
        summary[k]={"attempted":len(a),"eligible":len(b),"success":sum(r["success"] for r in b),"upright":sum(r["upright"]>.94 for r in b),"mean_displacement_m":float(np.mean([r["displacement_m"] for r in b]))}
    return {"summary":summary,"trials":rows}
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["select","generate_validation","validate","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--fresh",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache)
    prior=load(ROOT/"models/terrain_getup_student_v06.npz");gait=policy_session(cache)
    if a.mode=="select":
        base=evaluate(cache,a.data,"v08_train",prior,gait,None);runs=[]
        for param in GRID:
            r=evaluate(cache,a.data,"v08_train",prior,gait,param);runs.append({"params":param,"result":r,"gate":gate(r,base)});print(param,r["summary"],"gate",gate(r,base),flush=True)
        good=[q for q in runs if q["gate"]];chosen=max(good or runs,key=lambda q:(q["result"]["summary"]["all"]["success"],min(q["result"]["summary"][k]["success"] for k in ("left","right")),-q["result"]["summary"]["all"]["mean_displacement_m"]))
        a.output.mkdir(parents=True,exist_ok=False);(a.output/"selected.json").write_text(json.dumps({"scope":"post-upright recenter using frozen native gait; parameters selected solely on v08 train states","grid":GRID,"train_base":base,"train_candidates":runs,"selected":chosen["params"],"train_gate_passed":bool(good)},indent=2)+"\n")
    elif a.mode.startswith("generate"):
        group="v08_recenter_val" if a.mode=="generate_validation" else "v08_recenter_test"
        d7.C[group]=VAL if group.endswith("val") else TEST;d7.generate(cache,a.fresh,(group,))
    else:
        r=json.loads((a.output/"selected.json").read_text());group="v08_recenter_val" if a.mode=="validate" else "v08_recenter_test"
        base=evaluate(cache,a.fresh,group,prior,gait,None);cand=evaluate(cache,a.fresh,group,prior,gait,r["selected"])
        r[a.mode]={"base":base,"candidate":cand,"gate":gate(cand,base)}
        print(a.mode,base["summary"],cand["summary"],"gate",gate(cand,base),flush=True)
        if a.mode=="test":r["promotion_eligible"]=r["validate"]["gate"] and r["test"]["gate"]
        (a.output/"selected.json").write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":main()
