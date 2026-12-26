# SPDX-License-Identifier: Apache-2.0
"""Independent normal-origin first-gap approach via sideways translation.

Keeps forward heading rather than repeatedly turning in the open approach.
Original tall geometry; actual full-body sampled corridor/physical contact.
Known pose/map and fixed 235D gait. No pose assignment after native reset.
"""
import argparse,json,fcntl
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_gap_probe_v12 import GapProbe,ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_motion_model_v11 import get_x,load_model,yaw,rot,wrap
from training_public import terrain_obstacle_route_v09 as v9
SEEDS={"dev":list(range(14200,14206)),"validation":list(range(14220,14226)),"test":list(range(14240,14248))}
H=10
def move(e,cmd,n=1):
    trace=[];status="RUNNING"
    for _ in range(n):
        e.cmd=np.asarray(cmd).copy()
        try:e.advance()
        except CollisionStop:status="CONTACT";break
        except ClearanceStop:status="BODY_CLEARANCE_EXIT";break
        d=e.data;up=float(d.xmat[e.base,8]);trace.append([float(d.time),float(d.qpos[0]),float(d.qpos[1]),up,yaw(e),float(np.linalg.norm(d.qvel[:2])),e.max_edge])
        if up<.55 or d.qpos[2]<.19:status="FALL";break
    return status,trace
def approach(e,target,arm,predict):
    d=e.data;psi=yaw(e);delta=target-d.qpos[:2];r=rot(psi)
    world=np.clip(1.8*delta-.20*d.qvel[:2],[-.14,-.32],[.14,.32])
    base=np.r_[r.T@world,np.clip(-2*psi,-.6,.6)]
    if arm=="analytic":return np.clip(base,[-.25,-.35,-.85],[.72,.35,.85])
    grid=[np.unique(np.clip([base[0],-.12,0,.12,.25],-.25,.35)),
          np.unique(np.clip([base[1],-.35,-.20,0.,.20,.35],-.35,.35)),
          np.unique(np.clip([base[2],base[2]-.20,base[2]+.20,0.],-.65,.65))]
    a=np.stack(np.meshgrid(*grid,indexing="ij"),-1).reshape(-1,3)
    x=np.repeat(get_x(e,base)[None],len(a),axis=0);x[:,6:9]=a;p=predict(x)
    dp=p[:,:2]@r.T;v=p[:,3:5]@r.T;future=d.qpos[:2]+dp
    stop=future+.14*v;desired=np.clip(2.5*delta,[-.14,-.30],[.14,.30])
    cost=2.0*np.sum(((v-desired)/[.20,.23])**2,axis=1)+1.8*np.sum(((stop-target)/[.12,.18])**2,axis=1)+2.*((psi+p[:,2])/.17)**2
    cost+=15*np.maximum(.91-p[:,6],0.)**2+(.15 if arm=="predictive" else .55)*np.mean(((a-base)/[.25,.30,.5])**2,axis=1)
    return a[int(np.argmin(cost))]
def worker(item):
    cache,ref,seed,arm,w=item;torch.set_num_threads(1);predict=load_model(w) if arm!="analytic" else None
    with (cache/".v13_gap_build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        e=GapProbe(cache,"fixed" if seed%2==0 else "irregular",ref);e.reset(seed=seed);fcntl.flock(lock,fcntl.LOCK_UN)
    e.substeps=0;e.max_edge=0.;e.peak_force=0.
    initial=e.data.qpos[:2].copy();cx,cy,hx,hy,_=v9.BOXES[0];center=(cy-hy-.8)/2
    goal=np.array([initial[0]+.10,center])
    trace=[];commands=[];status="APPROACH_TIMEOUT";aligned=False;entry=False;stable=0;move_status="RUNNING"
    for _ in range(22):
        c=approach(e,goal,arm,predict);move_status,rows=move(e,c,H);trace+=rows;commands.append(c.tolist())
        if move_status!="RUNNING":status=move_status;break
        d=e.data
        if abs(d.qpos[1]-center)<.075 and abs(d.qpos[0]-goal[0])<.14 and abs(yaw(e))<.15 and np.linalg.norm(d.qvel[:2])<.16:
            aligned=True;break
    if aligned:
        status="GAP_TIMEOUT";passed=False;stable=0;target_x=cx+hx+.42
        for _ in range(380):
            d=e.data;psi=yaw(e)
            if not entry and d.qpos[0]>=cx-hx-.57:
                if abs(d.qpos[1]-center)>=.085 or abs(psi)>=.20:status="ENTRY_MISS";break
                entry=True
            if d.qpos[0]>=target_x:passed=True
            world=np.zeros(2) if passed else np.array([.42,np.clip(2.3*(center-d.qpos[1]),-.14,.14)])
            c=np.r_[rot(psi).T@world,np.clip(-2*psi,-.6,.6)]
            move_status,rows=move(e,c,1);trace+=rows;commands.append(c.tolist())
            if move_status!="RUNNING":status=move_status;break
            if rows:
                row=rows[-1];stable=stable+1 if passed and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:status="SUCCESS";break
    return {"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","arm":arm,"initial_xy":initial.tolist(),"target_entry_center_y":center,
        "aligned":aligned,"entrance_accepted":entry,"status":status,"success":status=="SUCCESS","final_xy":e.data.qpos[:2].tolist(),
        "native_substeps":e.substeps,"peak_body_edge_m":e.max_edge,"peak_obstacle_force_N":e.peak_force,"commands":commands,"trace":trace}
def stats(rows):
    return {"n":len(rows),"aligned":sum(r["aligned"] for r in rows),"entry":sum(r["entrance_accepted"] for r in rows),"success":sum(r["success"] for r in rows),"contacts":sum(r["status"]=="CONTACT" for r in rows),"falls":sum(r["status"]=="FALL" for r in rows),"exits":sum(r["status"]=="BODY_CLEARANCE_EXIT" for r in rows),"mean_final_x":float(np.mean([r["final_xy"][0] for r in rows])),"statuses":{k:sum(r["status"]==k for r in rows) for k in sorted({r["status"] for r in rows})}}
def gate(a,b):
    return a["success"]>b["success"] and all(a[k]<=b[k] for k in ("falls","contacts","exits"))
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);ref=fetch_reference(ref)
    with np.load(ROOT/"models/terrain_motion_model_v11.npz",allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    r={"scope":"original first gap from normal reset origin via forward heading sideways approach; known ideal map/pose, no push or pose assignment after reset, not full route","seeds":SEEDS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,seeds in SEEDS.items():
            modes=("analytic","predictive","conservative") if split=="dev" else ("analytic",r["selected"])
            q={}
            for arm in modes:
                rows=list(pool.map(worker,[(cache,ref,s,arm,w) for s in seeds]));q[arm]={"summary":stats(rows),"trials":rows}
                print(split,arm,q[arm]["summary"],flush=True)
            r[split]=q
            if split=="dev":
                allowed=[x for x in ("predictive","conservative") if gate(q[x]["summary"],q["analytic"]["summary"])]
                r["selected"]=max(allowed or ["predictive","conservative"],key=lambda x:(q[x]["summary"]["success"],-q[x]["summary"]["contacts"]-q[x]["summary"]["falls"]-q[x]["summary"]["exits"],q[x]["summary"]["entry"],q[x]["summary"]["mean_final_x"]))
                r["dev_gate"]=bool(allowed)
            else:r[split+"_gate"]=gate(q[r["selected"]]["summary"],q["analytic"]["summary"])
            (out/"report.json").write_text(json.dumps(r,indent=2)+"\n")
        r["full_first_gap_candidate_passed"]=bool(r["dev_gate"] and r["validation_gate"] and r["test_gate"]);r["route_promotion"]=False
        (out/"report.json").write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=1);a=p.parse_args();run(a.cache,a.reference_cache,a.output,a.workers)
