# SPDX-License-Identifier: Apache-2.0
"""v0.9 peak-constrained native recovery diagnostic; train-only deterministic CEM."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,policy_session,DEFAULT,STEP
from training_public import terrain_dynamic_fall_v07 as d7
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_dynamic_recovery_symmetry_v07 import Reflect
from training_public.terrain_dynamic_recenter_v08 import trial as recenter_trial

CONFIG={"seed":90901,"train":list(range(90900,90906)),
        "validation":list(range(90940,90946)),"test":list(range(90960,90970)),
        "horizon":220,"peak_cap_m":.65,"inversion_trigger_upright":-.45,
        "population":8,"generations":2}
# [mirror blend, raw action scale, hip/side-thigh/side-calf residual,
# early duration]. Applied on severely inverted starts only, tapering to prior.
LO=np.array([0.,.45,-2.,-2.,-2.,15.])
HI=np.array([1.,1.15,2.,2.,2.,65.])
ZERO=np.array([0.,1.,0.,0.,0.,35.])
RECENTER={"goal":.43,"speed":.55,"trigger":.57,"latest_start":100,
          "latest_stop":140,"finish_direct":True}
def run_actor(actor,o):
    with torch.no_grad():return actor(torch.from_numpy(o)[None])[0].numpy()
def rollout(m,state,prior,mirror,params=None,direct=False,stop_peak=False):
    rig=d7.Rig(m);rig.restore(state);d=rig.d;origin=d.qpos[:2].copy()
    prev=np.zeros(12,np.float32);stable=best=0;peak=0.;trace=[]
    initial=rig.observe(prev);inverted=float(d.xmat[rig.base,8])<CONFIG["inversion_trigger_upright"]
    # Only measured body gyro and gravity determine canonical residual sign.
    direction=float(np.sign(initial[0] if abs(initial[0])>.10 else initial[4])) or 1.
    side=np.array([1.,-1.,1.,-1.])
    for t in range(CONFIG["horizon"]):
        obs=rig.observe(prev)
        if direct:raw=(DEFAULT-CURLED)/.25
        else:
            raw=run_actor(prior,obs)
            if params is not None and inverted and t<int(round(params[5])):
                mix,scale,hip,thigh,calf,duration=params
                w=min(1.,(int(round(duration))-t)/8.)
                reflected=run_actor(mirror,obs)
                early=scale*((1.-mix)*raw+mix*reflected)
                off=np.zeros(12);off[0::3]=direction*hip
                off[1::3]=direction*thigh*side;off[2::3]=direction*calf*side
                raw=(1.-w)*raw+w*(early+off)
        prev=np.clip(raw,-10,10).astype(np.float32)
        rig.advance(np.clip(CURLED+.25*prev,rig.lo,rig.hi),30.,.8)
        q=rig.stance(origin);peak=max(peak,q["displacement_m"])
        stable=stable+1 if q["stable"] else 0;best=max(best,stable)
        trace.append([q["upright"],q["height_m"],q["displacement_m"],q["feet"],q["stable"]])
        if not np.isfinite(d.qpos).all() or q["displacement_m"]>1.5:break
        # During train-only optimization, impossible peak successes can exit
        # once the hard cap is breached: no early exit for val/test receipts.
        if stop_peak and peak>CONFIG["peak_cap_m"]:break
    terminal=bool(t+1==CONFIG["horizon"] and stable*STEP>=1. and q["displacement_m"]<.65)
    return {**q,"steps":t+1,"max_displacement_m":peak,"final_stable_s":stable*STEP,
            "max_stable_s":best*STEP,"terminal_success":terminal,
            "peak_success":bool(terminal and peak<=CONFIG["peak_cap_m"]),
            "trace_sha256":d7.digest(np.asarray(trace))}
def states(data,group):
    p=data/group;man=json.loads((p/"manifest.json").read_text());out=[]
    with np.load(p/"states.npz",allow_pickle=False) as z:
        for i,r in enumerate(man["rows"]):
            state=z[f"state_{i}"].copy()
            assert d7.digest(state)==r["state_sha256"];out.append((r,state))
    return out,man
def summary(rows):
    filters={"all":lambda r:True,"left":lambda r:r["direction"]==-1,
       "right":lambda r:r["direction"]==1,"flat":lambda r:r["terrain"]=="open",
       "strip":lambda r:r["terrain"]=="rubble"}
    result={}
    for k,f in filters.items():
        a=[r for r in rows if f(r)];b=[r for r in a if r["eligible"]]
        result[k]={"attempted":len(a),"eligible":len(b),
          "peak_success":sum(r["peak_success"] for r in b),
          "terminal_success":sum(r["terminal_success"] for r in b),
          "mean_peak_m":float(np.mean([r["max_displacement_m"] for r in b])) if b else None,
          "peak_breaches":sum(r["max_displacement_m"]>.65 for r in b)}
    return result
def evaluate(rows,models,prior,mirror,gait,arm,params=None,stop_peak=False):
    result=[]
    for r,state in rows:
        if r["status"]!="DYNAMIC_FALL":
            result.append({**r,"eligible":False,"peak_success":False,"terminal_success":False});continue
        m=models[r["terrain"]]
        if arm=="v08_recenter":
            q=recenter_trial(m,state,prior,gait,RECENTER)
            q["terminal_success"]=q["success"]
            q["peak_success"]=bool(q["success"] and q["max_displacement_m"]<=.65)
        else:q=rollout(m,state,prior,mirror,params,arm=="direct",stop_peak)
        result.append({**r,"eligible":True,**q})
    return {"summary":summary(result),"trials":result}
def gate(a,b):
    sa,sb=a["summary"],b["summary"]
    return sa["all"]["peak_success"]>sb["all"]["peak_success"] and all(
        sa[k]["peak_success"]>=sb[k]["peak_success"] for k in ("left","right","flat","strip"))
def score(a,b):
    s=a["summary"];base=b["summary"]
    regress=sum(max(0,base[k]["peak_success"]-s[k]["peak_success"]) for k in ("left","right","flat","strip"))
    return (-regress,s["all"]["peak_success"],-s["all"]["peak_breaches"],
       -(s["all"]["mean_peak_m"] or 999.))
def run(args):
    torch.set_num_threads(1);cache=ensure_assets(args.cache);args.output.mkdir(parents=True,exist_ok=False)
    data=args.output/"data";prior=load(ROOT/"models/terrain_getup_student_v06.npz");mirror=Reflect(prior)
    gait=policy_session(cache);models={t:make_model(t,cache) for t in ("open","rubble")}
    for k in ("train","validation","test"):d7.C["v09_"+k]=CONFIG[k]
    d7.generate(cache,data,("v09_train",))
    train,trainman=states(data,"v09_train")
    baseline=evaluate(train,models,prior,mirror,gait,"v06",stop_peak=True)
    rng=np.random.default_rng(CONFIG["seed"]);mu=ZERO.copy();sigma=(HI-LO)*.24
    best=ZERO.copy();best_result=baseline;history=[]
    for gen in range(args.generations):
        batch=[best.copy()]
        if gen==0:batch.append(np.array([1.,1.,0.,0.,0.,40.]))
        while len(batch)<args.population:batch.append(np.clip(mu+rng.normal(size=6)*sigma,LO,HI))
        results=[]
        for p in batch:
            r=evaluate(train,models,prior,mirror,gait,"candidate",p,stop_peak=True)
            results.append(r)
            if score(r,baseline)>score(best_result,baseline):best=p.copy();best_result=r
        ranked=sorted(range(len(batch)),key=lambda i:score(results[i],baseline),reverse=True)
        elite=np.stack([batch[i] for i in ranked[:max(2,args.population//3)]])
        mu=.25*mu+.75*elite.mean(0);sigma=np.maximum((HI-LO)*.04,.3*sigma+.7*elite.std(0))
        history.append({"generation":gen,"parameters":[p.tolist() for p in batch],
          "trials":results,"best":best.tolist(),"best_summary":best_result["summary"]})
        print("train",gen,"best",best.tolist(),best_result["summary"],flush=True)
    # Freeze the candidate before generating independent evaluation states.
    np.savez_compressed(args.output/"peak_recovery_candidate.npz",params=best.astype(np.float64))
    report={"scope":"native dynamic fall; partial rollout early-exit for impossible train-only peak target; full validation/test; no deployment",
        "config":CONFIG,"actual_search":{"population":args.population,"generations":args.generations,
        "candidate_rollouts":sum(len(x["trials"])*sum(r["status"]=="DYNAMIC_FALL" for r,_ in train) for x in history),
        "actual_candidate_control_steps":sum(q.get("steps",0) for x in history for y in x["trials"] for q in y["trials"])},
        "train_manifest":trainman,"train_baseline":baseline,"search":history,
        "candidate_params":best.tolist(),"selected":"v06","candidate_peak_gate":{}}
    for split in ("validation","test"):
        group="v09_"+split;d7.generate(cache,data,(group,));rows,man=states(data,group)
        arms={"direct":evaluate(rows,models,prior,mirror,gait,"direct"),
            "v06":evaluate(rows,models,prior,mirror,gait,"v06"),
            "v08_recenter":evaluate(rows,models,prior,mirror,gait,"v08_recenter"),
            "candidate":evaluate(rows,models,prior,mirror,gait,"candidate",best)}
        report[split]={"manifest":man,"arms":arms}
        passed=gate(arms["candidate"],arms["v06"]) and gate(arms["candidate"],arms["v08_recenter"])
        report["candidate_peak_gate"][split]=bool(passed)
        print(split,{k:v["summary"] for k,v in arms.items()},"gate",passed,flush=True)
        if split=="test" and all(report["candidate_peak_gate"].values()):report["selected"]="candidate"
        (args.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--population",type=int,default=CONFIG["population"]);p.add_argument("--generations",type=int,default=CONFIG["generations"])
    a=p.parse_args();assert a.population>=3 and a.generations>=1;run(a)
