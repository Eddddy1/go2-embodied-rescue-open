# SPDX-License-Identifier: Apache-2.0
"""Replay known v0.5 regression cases and matched-reference state interventions.

Simulation diagnosis only; these seeds are NOT new validation or test cases.
"""
import argparse,csv,gzip,json,math
from pathlib import Path
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import STEP
from training_public.terrain_contact_v04 import ContactProbe,row_sample
from training_public.terrain_yaw_v05 import Env,load as load_residual
from training_public.terrain_guidance_v05 import Decoupled
from training_public.rough_reference_guided_v04 import GuidedReference,GuidedBaseline
from training_public.rough_reference_v04 import fetch_reference,verify_graph
from training_public.terrain_distill_v04 import C as PRIOR

CASES=(("yaw","fixed",5603,"regression"),("guide","fixed",5365,"regression"),
       ("yaw","perturbed",5616,"regression"),("yaw","fixed",5601,"control"),
       ("guide","fixed",5364,"control"))
STATES=(1.75,1.95)
BINS=np.arange(.5,3.26,.25)
SIGNAL=("terrain_nonfoot_force_n","max_slip_m_s","upright","vx_deficit_m_s","y_m","yaw_rad")
STATE_SPEC=mujoco.mjtState.mjSTATE_INTEGRATION

def env_for(cache,path,study,mode,arm,params):
    if arm=="frozen":
        e=GuidedBaseline(cache,mode);e.set_gains(PRIOR["shared_guidance"])
    elif arm=="residual" or (arm=="reference" and study=="yaw"):
        e=Env(cache,path,mode)
    elif arm=="decoupled":
        e=Decoupled(cache,mode,path,params)
    else:
        e=GuidedReference(cache,mode,path,PRIOR["joint_order"]);e.set_gains(PRIOR["shared_guidance"])
    return e

def capture(e):
    m,d=e.model,e.data
    state=np.empty(mujoco.mj_stateSize(m,STATE_SPEC),np.float64)
    mujoco.mj_getState(m,d,state,STATE_SPEC)
    return {"physics":state,"geom_pos":m.geom_pos.copy(),"geom_size":m.geom_size.copy(),"geom_quat":m.geom_quat.copy(),
            "t":int(e.t),"max_x":float(e.max_x),"stall":int(e.stall),"last":e.last.copy(),
            "reference_last":e.reference_last.copy(),"cross_integral":float(e.cross_integral),
            "last_guidance_step":int(e.last_guidance_step)}

def restore(e,snapshot,seed):
    e.reset(seed=seed);m,d=e.model,e.data
    for k in ("geom_pos","geom_size","geom_quat"):
        if not np.array_equal(getattr(m,k),snapshot[k]):raise ValueError("geometry mismatch "+k)
    mujoco.mj_setState(m,d,snapshot["physics"],STATE_SPEC)
    for k in ("t","max_x","stall","last","reference_last","cross_integral","last_guidance_step"):
        v=snapshot[k];setattr(e,k,v.copy() if isinstance(v,np.ndarray) else v)
    if hasattr(e,"res"):e.res[:]=0.
    mujoco.mj_forward(m,d)

def event(rows,field,threshold,greater=True,min_x=.55,consecutive=1):
    n=0
    for i,r in enumerate(rows):
        valid=r["x_m"]>=min_x and (r[field]>threshold if greater else r[field]<threshold)
        n=n+1 if valid else 0
        if n>=consecutive:
            v=rows[i-consecutive+1]
            return {k:v[k] for k in ("step","x_m","time_s","y_m","yaw_rad","upright","terrain_nonfoot_force_n","max_slip_m_s")}
    return None

def summarize(rows):
    out={}
    for lo in BINS:
        block=[r for r in rows if lo<=r["x_m"]<lo+.25]
        if block:
            out[f"{lo:.2f}"]={"n":len(block),"first":{k:block[0][k] for k in SIGNAL},
                             "median":{k:float(np.median([r[k] for r in block])) for k in SIGNAL},
                             "max_nonfoot":float(max(r["terrain_nonfoot_force_n"] for r in block)),
                             "max_slip":float(max(r["max_slip_m_s"] for r in block)),
                             "min_upright":float(min(r["upright"] for r in block))}
    return out

def rollout(e,seed,arm,actor,snapshot=None,save_at=()):
    if snapshot is None:e.reset(seed=seed)
    else:restore(e,snapshot,seed)
    probe=ContactProbe(e);rows=[];snap={}
    start_x=float(e.data.qpos[0]);start_y=float(e.data.qpos[1]);start_step=int(e.t)
    while True:
        cmd=e.proprio()[0][6:9].copy()
        raw=actor(e.state()) if arm=="residual" else np.zeros(12 if isinstance(e,Env) else 15,np.float32)
        _,_,term,trunc,info=e.step(raw)
        row=row_sample(e,probe,cmd[0])
        R=e.data.xmat[e.base].reshape(3,3);row.update(command_vy_m_s=float(cmd[1]),command_wz_rad_s=float(cmd[2]),
            yaw_rad=math.atan2(R[1,0],R[0,0]),world_vy_m_s=float(e.data.qvel[1]),yaw_rate_rad_s=float(e.data.qvel[5]))
        rows.append(row)
        for x in save_at:
            if x not in snap and row["x_m"]>=x and not (term or trunc):snap[x]=capture(e)
        if term or trunc:break
    tail=rows[max(0,len(rows)-60):max(1,len(rows)-10)] or rows
    report={"status":info["status"],"steps":int(info["steps"]),"start_step":start_step,"start_x_m":start_x,"start_y_m":start_y,
            "x_m":float(info["progress_x_m"]),"y_m":float(info["lateral_m"]),
            "events":{"first_strip_snag":event(rows,"terrain_nonfoot_force_n",5.),
                      "first_sustained_slip":event(rows,"max_slip_m_s",.25,consecutive=3),
                      "first_sustained_tilt":event(rows,"upright",.85,greater=False,consecutive=3),
                      "first_large_lateral":event(rows,"y_m",.45,consecutive=3),
                      "first_negative_lateral":event(rows,"y_m",-.45,greater=False,consecutive=3)},
            "preterminal":{k:float(np.mean([r[k] for r in tail])) for k in SIGNAL},"position_bins":summarize(rows),
            "max_nonfoot_n":float(max(r["terrain_nonfoot_force_n"] for r in rows)),
            "max_slip_m_s":float(max(r["max_slip_m_s"] for r in rows)),
            "min_upright":float(min(r["upright"] for r in rows))}
    return report,rows,snap

def run(out,cache,ref):
    out.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(cache);path=fetch_reference(ref);verify_graph(path)
    actor=load_residual(ROOT/"models/terrain_yaw_v05.npz")
    with np.load(ROOT/"models/terrain_guidance_v05.npz",allow_pickle=False) as f:params=f["params"]
    yr=json.loads((ROOT/"evidence/terrain_yaw_v05.json").read_text())["test"]
    gr=json.loads((ROOT/"evidence/terrain_guidance_v05.json").read_text())["test"]
    result={"scope":"diagnostic replays of previously evaluated v0.5 seeds; no claim of new holdout; state branches from reference, same geometry and physics", "cases":[],"matched_state":[]}
    traces=[]
    for study,mode,seed,role in CASES:
        cand="residual" if study=="yaw" else "decoupled"
        group={"study":study,"mode":mode,"seed":seed,"role":role,"arms":{}}
        snaps={}
        for arm in ("frozen","reference",cand):
            e=env_for(cache,path,study,mode,arm,params)
            r,rows,s=rollout(e,seed,arm,actor,save_at=STATES if arm=="reference" and role=="regression" and mode=="fixed" else ())
            old=next(v for v in (yr[arm] if study=="yaw" else gr[arm]["trials"]) if v["seed"]==seed)
            r["prior_receipt_exact"]=bool(r["status"]==old["status"] and r["steps"]==old["steps"] and abs(r["x_m"]-old["progress_x_m"])<1e-9 and abs(r["y_m"]-old["lateral_m"])<1e-9)
            if not r["prior_receipt_exact"]:raise RuntimeError(f"replay diverged {study} {seed} {arm}")
            group["arms"][arm]=r;traces.extend({"study":study,"mode":mode,"seed":seed,"branch":"original","arm":arm,**x} for x in rows)
            if arm=="reference":snaps=s
            print(study,seed,arm,r["status"],r["x_m"],flush=True)
        result["cases"].append(group)
        # Each matched-state branch starts from identical donor pose, velocity,
        # history and geometry; candidate filter starts zero, so this isolates
        # post-switch commands, not effects of earlier candidate exposure.
        for pos,s in snaps.items():
            branch={"study":study,"mode":mode,"seed":seed,"donor":"reference","threshold_x_m":pos,"arms":{}}
            for arm in ("reference",cand):
                e=env_for(cache,path,study,mode,arm,params)
                r,rows,_=rollout(e,seed,arm,actor,snapshot=s)
                branch["arms"][arm]=r
                traces.extend({"study":study,"mode":mode,"seed":seed,"branch":f"matched_{pos:.2f}","arm":arm,**x} for x in rows)
                print("MATCHED",study,seed,pos,arm,r["status"],r["x_m"],flush=True)
            result["matched_state"].append(branch)
    (out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    with gzip.open(out/"traces.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(traces[0]));w.writeheader();w.writerows(traces)
    print("recorded",len(traces),"50 Hz samples",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.reference_cache)
