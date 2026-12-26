# SPDX-License-Identifier: Apache-2.0
"""Train-only matched native first-gap slip-aware profile learning."""
import argparse,hashlib,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public import terrain_success_selector_v32 as v32
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_corridor_route_v27 as v27
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_terminal_capture_v33 as v33
BASE_WEIGHT=ROOT/"models/terrain_success_selector_v32.npz"
PROFILES=(0,1,2,3)
SEEDS={"train":{d:list(range(350000+40*i,350000+40*i+(10 if d=="low_friction" else 2))) for i,d in enumerate(v21.DOMAINS)},
       "validation":{d:list(range(351000+40*i,351000+40*i+(4 if d=="low_friction" else 1))) for i,d in enumerate(v21.DOMAINS)},
       "test":{d:list(range(352000+40*i,352000+40*i+(6 if d=="low_friction" else 2))) for i,d in enumerate(v21.DOMAINS)}}
def contact_context(e):
    load,slip,nf,mx=e.contact_probe.sample();d=e.data;_,_,mid,margin=v30.state(e)
    return [float(mx),float(np.sum(load>5)),float(d.qvel[1]),float(d.qvel[0]),float(d.xmat[e.base,8]),float(margin),float(mid[1]-v30.CENTER),float(nf)]
def context(rows):
    a=np.asarray(rows);return np.r_[np.mean(a[:,0]),np.quantile(a[:,0],.9),np.mean(a[:,0]>.18),np.mean(a[:,1]),np.quantile(np.maximum(-a[:,2],0),.9),np.std(a[:,2]),np.mean(a[:,4]),a[-1,5:7]].astype(np.float64)
def slip_command(e,c,profile,ewma,q):
    d=e.data;lo,hi,mid,margin=v30.state(e);psi=yaw(e);world=rot(psi)@c[:2]
    # Measured contact tangent velocity and outward velocity; lane geometry
    # determines the safe direction. No friction coefficient or domain ID.
    risk=float(np.clip(max((ewma-.04)/.16,(-d.qvel[1]-.025)/.13,(.095-margin)/.06),0.,1.))
    if profile==1:
        gain=.08*risk;bias=.015*risk;damp=.65*risk;vx=.42-.07*risk
    elif profile==2:
        gain=.20+.4*risk;bias=.035;damp=.75+ .5*risk;vx=.39-.06*risk
    else:
        gain=.35+.4*risk;bias=.055;damp=.95+.6*risk;vx=.37-.06*risk
    err=v30.CENTER+bias-mid[1];vy=(1-gain)*world[1]+gain*3.5*err-damp*d.qvel[1]
    vy=v27.project_velocity(vy,lo,hi,v30.LANE,horizon=.20,reserve=.012)
    cmd=np.r_[rot(psi).T@np.array([max(.28,min(world[0],vx)),np.clip(vy,-.18,.18)]),np.clip(c[2]-.15*risk*d.qvel[5],-.65,.65)]
    return cmd,bool(np.max(np.abs(cmd-c))>1e-8)
def first_prefix(e,actor,base_actor):
    """Same strict v32 first passage; select once after native approach."""
    d=e.data;origin=d.qpos[:2].copy();goal=np.array([origin[0]+.10,v30.CENTER]);rows=[];commands=[];stable=0;entry=False;passed=False;hold=False;hold_stable=0
    diag={"approach_controls":0,"traverse_controls":0,"reacquire_entries":0,"reacquire_controls":0,"reacquire_releases":0,"entry_accepted":False,"entry_margin_m":None,"min_actual_lane_margin_m":None,"first_rear_clear":False,"approach_aligned":False,"guard_stop":False,"guard_controls":0,"learned_controls":0,"ood_fallback":0,"tight_margin_floor":0,"outside_guard":0}
    e.first_v30_diag=diag; e.v35_diag={"profile":0,"active_controls":0,"samples":[]}; history=[]
    old_advance=e.advance
    def observed_advance():
        try:return old_advance()
        finally:history.append(contact_context(e))
    e.advance=observed_advance
    for _ in range(22):
        c=v14.approach(e,goal,"analytic",None);st,z=v14.move(e,c,10);rows+=z;commands.extend([c.tolist()]*len(z));diag["approach_controls"]+=len(z)
        if st!="RUNNING":e.advance=old_advance;return st,rows,commands
        if abs(d.qpos[1]-v30.CENTER)<.075 and abs(d.qpos[0]-goal[0])<.14 and abs(yaw(e))<.15 and np.linalg.norm(d.qvel[:2])<.16:diag["approach_aligned"]=True;break
    else:e.advance=old_advance;return "APPROACH_TIMEOUT",rows,commands
    e.advance=old_advance
    x=context(history); profile=int(actor(x)); e.v35_diag.update({"context":x.tolist(),"profile":profile,"approach_samples":len(history),"samples":history})
    assert 0<=profile<=3
    ewma=0.
    for _ in range(v30.TRAVERSE):
        lo,hi,mid,margin=v30.state(e);psi=yaw(e);old_ok=bool(abs(d.qpos[1]-v30.CENTER)<.085 and abs(psi)<.20);robust_ok=bool(old_ok and margin>.02 and abs(mid[1]-v30.CENTER)<.08)
        if not entry:
            if not hold and d.qpos[0]>=v30.ENTRY_X-.07 and not robust_ok:hold=True;hold_stable=0;diag["reacquire_entries"]+=1
            if hold:
                if hi[0]>=v30.FACE_X-.02 and not robust_ok:diag["guard_stop"]=True;return "REALIGN_FRONT_GUARD",rows,commands
                hold_stable=hold_stable+1 if robust_ok and abs(d.qvel[1])<.12 else 0
                if hold_stable>=v30.REACQUIRE_STABLE:hold=False;diag["reacquire_releases"]+=1
            if not hold and d.qpos[0]>=v30.ENTRY_X:
                if not old_ok or not robust_ok:hold=True;hold_stable=0;diag["reacquire_entries"]+=1
                else:entry=True;diag["entry_accepted"]=True;diag["entry_margin_m"]=margin
        if d.qpos[0]>=v14.TARGET1:passed=True
        base=np.array([.42,np.clip(2.3*(v30.CENTER-d.qpos[1]),-.14,.14)])
        if passed:c=np.r_[0.,0.,np.clip(-2*psi,-.6,.6)]
        elif hold:c=v30.first_command(e,False,True)
        else:
            alpha,mode=v32.choose_alpha(e,base_actor);diag["learned_controls" if mode=="learned" else mode]+=1
            if alpha>0:
                vy=v27.project_velocity(3.5*(v30.CENTER-mid[1])-.5*d.qvel[1],lo,hi,v30.LANE,horizon=.2)
                world=np.array([.42-.06*alpha,(1-alpha)*base[1]+alpha*vy]);c=np.r_[rot(psi).T@world,np.clip(-(2+.6*alpha)*psi-.12*alpha*d.qvel[5],-.65,.65)];diag["guard_controls"]+=1
            else:c=np.r_[rot(psi).T@base,np.clip(-2*psi,-.6,.6)]
        q=contact_context(e);ewma=.85*ewma+.15*q[0]
        if profile and not passed and not hold:
            c,active=slip_command(e,c,profile,ewma,q)
            e.v35_diag["active_controls"]+=int(active)
        e.v35_diag["samples"].append(q)
        st,z=v14.move(e,c,1);rows+=z;commands.append(np.asarray(c).tolist());diag["traverse_controls"]+=1;diag["reacquire_controls"]+=int(hold)
        lo,hi,mid,margin=v30.state(e)
        if hi[0]>=v30.FACE_X and lo[0]<=v30.FACE_REAR:diag["min_actual_lane_margin_m"]=margin if diag["min_actual_lane_margin_m"] is None else min(diag["min_actual_lane_margin_m"],margin)
        diag["first_rear_clear"]=bool(lo[0]>=v30.FACE_REAR+.02)
        if st!="RUNNING":return st,rows,commands
        if z:
            row=z[-1];stable=stable+1 if passed and diag["first_rear_clear"] and row[1]>=v14.TARGET1-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:return "SUCCESS",rows,commands
    return "GAP_TIMEOUT",rows,commands

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={"mean","std","coef","support"}:raise ValueError("schema")
        mean,std,coef,support=[z[k] for k in ("mean","std","coef","support")]
    if mean.shape!=(9,) or std.shape!=(9,) or coef.shape!=(10,4) or support.shape!=(4,) or not all(np.isfinite(x).all() for x in (mean,std,coef,support)) or np.any(std<=0):raise ValueError("numeric schema")
    def actor(x):
        x=np.asarray(x)
        if x.shape!=(9,) or not np.isfinite(x).all():return 0
        y=(x-mean)/std
        if np.max(np.abs(y))>5:return 0
        q=np.r_[1.,np.clip(y,-4,4)]@coef
        q[(support<2)&(np.arange(4)!=0)]=-np.inf
        p=int(np.argmax(q))
        return p if q[p]>q[0]+.1 else 0
    return actor

def worker(task):
    cache,ref,seed,domain,arm,split,out,weight=task;torch.set_num_threads(1);base_actor=v32.load_actor(BASE_WEIGHT)
    old=v14.prefix;holder=[];capture=[]
    def p(e):
        holder.append(e)
        if arm=="baseline":return old(e)
        if arm=="v32":return v32.first_prefix(e,base_actor)
        actor=load_actor(weight) if arm=="learned" else (lambda x:int(arm[-1]))
        oldadv=e.advance
        if split=="train":
            def advance():
                s=v32.capture(e);cmd=e.cmd.copy();n0=e.substeps
                try:return oldadv()
                finally:capture.append((s,v32.capture(e),cmd,e.last.copy(),e.substeps-n0))
            e.advance=advance
        try:return first_prefix(e,actor,base_actor)
        finally:e.advance=oldadv
    v14.prefix=p
    try:r=v27.candidate((cache,ref,seed,domain,"lower_guard"))
    finally:v14.prefix=old
    e=holder[0];r["arm"]=arm;r["first_feedback"]=getattr(e,"first_v30_diag",{});r["slip"]=getattr(e,"v35_diag",{})
    r["archive"]=[]
    if split=="train" and r["first_status"]=="SUCCESS" and r["numeric_valid"] and capture:
        d=out/"reference";d.mkdir(exist_ok=True);chain=np.asarray([x[0] for x in capture]+[capture[-1][1]])
        assert np.array_equal(chain[1:],np.asarray([x[1] for x in capture]))
        for i in range(0,len(capture),300):
            zz=capture[i:i+300];f=d/f"{seed}_{arm}_{i:04}.npz"
            np.savez_compressed(f,state_chain=chain[i:i+len(zz)+1],command=np.asarray([x[2] for x in zz]),action=np.asarray([x[3] for x in zz]),substeps=np.asarray([x[4] for x in zz]))
            r["archive"].append({"file":f.name,"rows":len(zz),"sha256":hashlib.sha256(f.read_bytes()).hexdigest()})
    return r

def fit(rows,out):
    # Complete matched profile outcomes define one label per measured
    # approach context; a candidate must produce a true strict first pass.
    # Full goal outranks first-only; baseline wins ties; invalid paths never label.
    groups={}
    for r in rows:groups.setdefault(r["seed"],{})[r["arm"]]=r
    x=[];y=[];meta=[]
    for seed,rr in groups.items():
        p=[rr.get("profile"+str(k)) for k in PROFILES]
        if any(z is None or "context" not in z["slip"] for z in p):continue
        assert all(z["slip"]["context"]==p[0]["slip"]["context"] for z in p)
        scores=[(int(z["success"])*2+int(z["first_status"]=="SUCCESS")) if z["numeric_valid"] and z["first_status"]=="SUCCESS" and z["status"] not in ("SECOND_CONTACT","SECOND_FALL","SECOND_BODY_CLEARANCE_EXIT","GOAL_CONTACT","GOAL_FALL","GOAL_BODY_CLEARANCE_EXIT") else -1 for z in p]
        k=int(np.argmax(scores))
        if scores[k]<1:continue
        x.append(p[0]["slip"]["context"]);y.append(k);meta.append({"seed":seed,"domain":p[0]["domain"],"scores":scores,"winner":k})
    x=np.asarray(x,np.float64).reshape(-1,9);y=np.asarray(y,np.int64);support=np.bincount(y,minlength=4)
    # At least two independently successful changed-profile layouts, with
    # at least two in low-friction; otherwise honest abstention, no fit.
    if len(y)<4 or sum(z["domain"]=="low_friction" and z["winner"]!=0 for z in meta)<2:
        return {"trained":False,"reason":"insufficient independent low-friction successful labels","labels":meta,"support":support.tolist()}
    mean=x.mean(0);std=np.maximum(x.std(0),.015);X=np.c_[np.ones(len(x)),np.clip((x-mean)/std,-4,4)];Y=np.eye(4)[y]
    coef=np.linalg.solve(X.T@X+np.diag([.01]+[2.]*9),X.T@Y)
    np.savez_compressed(out/"model.npz",mean=mean,std=std,coef=coef,support=support)
    np.savez_compressed(out/"labels.npz",context=x,profile=y)
    return {"trained":True,"method":"regularized least squares on exact matched success preference labels","labels":meta,"support":support.tolist(),"label_sha256":hashlib.sha256((out/"labels.npz").read_bytes()).hexdigest(),"model_sha256":hashlib.sha256((out/"model.npz").read_bytes()).hexdigest(),"train_accuracy":float(np.mean(np.argmax(X@coef,axis=1)==y))}

def run(cache,ref,out,split):
    out.mkdir(parents=True,exist_ok=True);weight=out/"model.npz"
    arms=("baseline","v32",*("profile"+str(k) for k in PROFILES)) if split=="train" else ("baseline","v32","learned")
    tasks=[(cache,ref,s,d,a,split,out,weight) for d,ss in SEEDS[split].items() for s in ss for a in arms]
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as ex:
        for r in ex.map(worker,tasks):
            rows.append(r);print(split,r["seed"],r["domain"],r["arm"],r["first_status"],r["status"],r["slip"].get("profile"),flush=True)
    by={a:[r for r in rows if r["arm"]==a] for a in arms};assert all(v30.match_setup(by["baseline"],by[a]) for a in arms[1:]);common=[all(by[a][i]["numeric_valid"] for a in arms) for i in range(len(by["baseline"]))]
    rep={"split":split,"seed_groups":SEEDS,"all":{a:v30.stats(rr) for a,rr in by.items()},"common":{a:v30.stats([r for r,ok in zip(rr,common) if ok]) for a,rr in by.items()},"common_n":sum(common),"trials":rows}
    if split=="train":rep["fit"]=fit(rows,out)
    else:rep["gate"]=all(v30.gate(rep[q]["learned"],rep[q][b]) for q in ("all","common") for b in ("baseline","v32"))
    (out/f"{split}.json.xz").write_bytes(lzma.compress(json.dumps(rep,separators=(",",":")).encode()))
    print("REPORT",split,{a:(rep["all"][a]["all"]["first_pass"],rep["all"][a]["all"]["goal_success"]) for a in arms},rep.get("fit",{}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--split",choices=tuple(SEEDS),required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args();c=ensure_assets(a.cache);run(c,fetch_reference(c/"rough_reference_v04"),a.out,a.split)
