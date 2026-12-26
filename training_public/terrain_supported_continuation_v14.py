# SPDX-License-Identifier: Apache-2.0
"""Paired native second-gap continuation after a genuine stable first-gap pass.

Every arm begins with the same v13 analytic controller at normal reset.
No placement at the second gap, no state assignment during a live trial.
First-stage failures are included in unconditional success. Compare forward
speed and measured body-envelope tracking only on development; freeze selection
for held-out validation/test. Ideal odometry and known obstacle geometry.
"""
import argparse, fcntl, gzip, json, hashlib, lzma
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco, torch
from benchmark.fetch_assets import ROOT, ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_gap_probe_v12 import GapProbe
from training_public.terrain_crab_entry_v13 import approach,move
from training_public.terrain_motion_model_v11 import yaw,rot,LO,HI
from training_public.terrain_second_gap_v13 import min_ground_dist
from training_public.terrain_envelope_v10 import digest
from training_public.terrain_obstacle_route_v09 import BOXES

SEEDS={"development":list(range(14460,14468)),"validation":list(range(14480,14488)),"test":list(range(14500,14512))}
ARMS=("baseline","fast","envelope","envelope_fast")
CENTER1=(BOXES[0][1]-BOXES[0][3]-.8)/2
CENTER2=(BOXES[1][1]-BOXES[1][3]-.8)/2
TARGET1=BOXES[0][0]+BOXES[0][2]+.42
TARGET2=BOXES[1][0]+BOXES[1][2]+.42

def prefix(e):
    initial=e.data.qpos[:2].copy();goal=np.array([initial[0]+.10,CENTER1])
    trace=[];commands=[];status="APPROACH_TIMEOUT";stable=0;entry=False;passed=False
    for _ in range(22):
        c=approach(e,goal,"analytic",None);st,rows=move(e,c,10);trace+=rows;commands.extend([c.tolist()]*len(rows))
        if st!="RUNNING":return st,trace,commands
        d=e.data
        if abs(d.qpos[1]-CENTER1)<.075 and abs(d.qpos[0]-goal[0])<.14 and abs(yaw(e))<.15 and np.linalg.norm(d.qvel[:2])<.16:break
    else:return status,trace,commands
    for _ in range(380):
        d=e.data;psi=yaw(e)
        if not entry and d.qpos[0]>=BOXES[0][0]-BOXES[0][2]-.57:
            if abs(d.qpos[1]-CENTER1)>=.085 or abs(psi)>=.20:return "ENTRY_MISS",trace,commands
            entry=True
        if d.qpos[0]>=TARGET1:passed=True
        world=np.zeros(2) if passed else np.array([.42,np.clip(2.3*(CENTER1-d.qpos[1]),-.14,.14)])
        c=np.r_[rot(psi).T@world,np.clip(-2*psi,-.6,.6)]
        st,rows=move(e,c);trace+=rows;commands.append(c.tolist())
        if st!="RUNNING":return st,trace,commands
        if rows:
            row=rows[-1];stable=stable+1 if passed and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
        if stable>=15:return "SUCCESS",trace,commands
    return "GAP_TIMEOUT",trace,commands

def support(e):
    d,m=e.data,e.model;feet=set();normal=0.
    for i,c in enumerate(d.contact[:d.ncon]):
        b1,b2=int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])
        if (b1==0)==(b2==0):continue
        body=b2 if b1==0 else b1
        if c.geom1 in e.obs_ids or c.geom2 in e.obs_ids:continue
        geom=int(c.geom2 if b1==0 else c.geom1)
        name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,geom) or ""
        if name not in ("FL","FR","RL","RR"):continue
        f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
        if f[0]>1.:feet.add(body);normal+=float(f[0])
    lo,hi=e.envelope.bounds(d)
    return {"time_s":float(d.time),"xy":d.qpos[:2].tolist(),"z":float(d.qpos[2]),"speed":float(np.linalg.norm(d.qvel[:2])),
            "upright":float(d.xmat[e.base,8]),"min_ground_contact_m":min_ground_dist(e),"foot_contact_bodies":len(feet),
            "foot_normal_force_N":normal,"body_y_bounds":[float(lo[1]),float(hi[1])],
            "state_sha256":digest(np.r_[d.qpos,d.qvel,e.reference_last,e.last,e.cmd])}

def next_command(e,arm,passed):
    d=e.data;psi=yaw(e)
    if passed:return np.r_[0.,0.,np.clip(-2*psi,-.6,.6)]
    speed=.42 if arm in ("baseline","envelope") else .68
    if arm in ("baseline","fast"):
        vy=np.clip(2.3*(CENTER2-d.qpos[1]),-.14,.14);w=np.array([speed,vy]);turn=np.clip(-2*psi,-.6,.6)
    else:
        lo,hi=e.envelope.bounds(d);mid=.5*(lo[1]+hi[1])
        # Center actual body envelope; damp measured drift, rather than assume
        # root center equals symmetric geometry. Gradual transition to narrower gap.
        blend=np.clip((d.qpos[0]-TARGET1)/.26,0.,1.)
        center=(1.-blend)*CENTER1+blend*CENTER2
        vy=np.clip(3.0*(center-mid)-.38*d.qvel[1],-.22,.22)
        # Stronger heading damping reduces projected body width and drift.
        risk=max(0.,abs(mid-center)-.035)
        speed=max(.18,speed-2.4*risk-.45*abs(psi))
        w=np.array([speed,vy]);turn=np.clip(-2.6*psi-.16*d.qvel[5],-.65,.65)
    return np.clip(np.r_[rot(psi).T@w,turn],LO,HI)

def worker(task):
    cache,ref,seed,arm=task;torch.set_num_threads(1)
    with (cache/".v13_gap_build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=GapProbe(cache,"fixed" if seed%2==0 else "irregular",ref);e.reset(seed=seed);fcntl.flock(lock,fcntl.LOCK_UN)
    e.substeps=0;e.max_edge=0.;e.peak_force=0.
    origin=e.data.qpos[:2].copy()
    pstatus,ptrace,pcmd=prefix(e)
    handoff=support(e);prefix_steps=e.substeps;prefix_edge=e.max_edge;prefix_force=e.peak_force
    rows=[];cmds=[];passed=False;stable=0;status="FIRST_"+pstatus
    if pstatus=="SUCCESS":
        status="SECOND_TIMEOUT"
        for _ in range(480):
            if e.data.qpos[0]>=TARGET2:passed=True
            c=next_command(e,arm,passed);st,trace=move(e,c);rows+=trace;cmds.append(c.tolist())
            if st!="RUNNING":status="SECOND_"+st;break
            if trace:
                r=trace[-1];stable=stable+1 if passed and r[1]>=TARGET2-.03 and r[5]<.12 and abs(r[4])<.2 and r[3]>.92 else 0
            if stable>=15:status="SUCCESS";break
    return {"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","arm":arm,
      "initial_xy":origin.tolist(),"first_status":pstatus,"handoff":handoff,"first_substeps":prefix_steps,
      "first_peak_body_edge_m":prefix_edge,"first_peak_force_N":prefix_force,"first_trace_sha256":digest(np.asarray(ptrace)),
      "second_passed_x":passed,"status":status,"success":status=="SUCCESS","final_xy":e.data.qpos[:2].tolist(),
      "max_x":float(max([r[1] for r in ptrace+rows] or [origin[0]])),
      "native_substeps":e.substeps,"second_native_substeps":e.substeps-prefix_steps,"peak_body_edge_m":e.max_edge,
      "peak_obstacle_force_N":e.peak_force,"prefix_trace":ptrace,"prefix_commands":pcmd,
      "second_trace":rows,"second_commands":cmds,"second_trace_sha256":digest(np.asarray(rows))}

def metric(rows):
    return {"n":len(rows),"first_pass":sum(r["first_status"]=="SUCCESS" for r in rows),
      "second_pass":sum(r["success"] for r in rows),"second_passed_x":sum(r["second_passed_x"] for r in rows),
      "contacts":sum(r["status"].endswith("_CONTACT") for r in rows),"exits":sum(r["status"].endswith("_BODY_CLEARANCE_EXIT") for r in rows),
      "falls":sum(r["status"].endswith("_FALL") for r in rows),"mean_final_x":float(np.mean([r["final_xy"][0] for r in rows])),
      "statuses":{k:sum(r["status"]==k for r in rows) for k in sorted({r["status"] for r in rows})}}
def stats(rows):
    return {"all":metric(rows),"fixed":metric([r for r in rows if r["terrain"]=="fixed"]),
      "irregular":metric([r for r in rows if r["terrain"]=="irregular"]),
      "conditional":metric([r for r in rows if r["first_status"]=="SUCCESS"]) if any(r["first_status"]=="SUCCESS" for r in rows) else None}
def matched(a,b):
    return all(x["seed"]==y["seed"] and x["first_trace_sha256"]==y["first_trace_sha256"] and x["handoff"]==y["handoff"]
      and x["first_substeps"]==y["first_substeps"] for x,y in zip(a,b)) and len(a)==len(b)
def gate(a,b):
    return a["all"]["second_pass"]>b["all"]["second_pass"] and all(a[k]["second_pass"]>=b[k]["second_pass"] and all(a[k][j]<=b[k][j] for j in ("contacts","falls","exits")) for k in ("fixed","irregular"))

def run(cache,ref,out,workers):
    cache=ensure_assets(cache);ref=fetch_reference(ref);out.mkdir(parents=True,exist_ok=False)
    report={"scope":"two original tall obstacles, fresh normal reset, identical first gap analytic v13, then continuous second-gap command; no resets or state injection, no push, ideal pose/map; not complete rescue","seeds":SEEDS,
     "target_x":[TARGET1,TARGET2],"arms":ARMS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,seeds in SEEDS.items():
            modes=ARMS if split=="development" else ("baseline",report["selected"]);entries={};base=None
            for arm in modes:
                rows=list(pool.map(worker,[(cache,ref,s,arm) for s in seeds]))
                if base is None:base=rows
                else:assert matched(base,rows),"first-stage trajectory diverged"
                metrics=stats(rows);entries[arm]=metrics
                (out/f"{split}_{arm}.json.gz").write_bytes(gzip.compress((json.dumps(rows,indent=2)+"\n").encode(),mtime=0))
                print(split,arm,metrics["all"],"conditional",metrics["conditional"],flush=True)
            report[split]=entries
            if split=="development":
                candidates=[x for x in ARMS[1:] if gate(entries[x],entries["baseline"])]
                report["selected"]=max(candidates or ARMS[1:],key=lambda k:(entries[k]["all"]["second_pass"],-entries[k]["all"]["contacts"]-entries[k]["all"]["exits"]-entries[k]["all"]["falls"],entries[k]["all"]["mean_final_x"]))
                report["development_gate"]=bool(candidates)
            else:report[split+"_gate"]=gate(entries[report["selected"]],entries["baseline"])
            (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    report["two_gap_gate"]=all(report[k+"_gate"] for k in SEEDS);report["route_promotion"]=False
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
def pack(out):
    """Losslessly share identical first-stage traces across arms; keep source hashes."""
    summary=json.loads((out/"summary.json").read_text());index={}
    for split in SEEDS:
        arms=summary[split];group={};base=None;hashes={}
        for arm in arms:
            path=out/f"{split}_{arm}.json.gz"
            source=gzip.decompress(path.read_bytes());rows=json.loads(source)
            hashes[arm]=hashlib.sha256(source).hexdigest()
            if base is None:base=rows
            else:
                assert matched(base,rows)
                for x,y in zip(base,rows):
                    assert x["prefix_trace"]==y["prefix_trace"] and x["prefix_commands"]==y["prefix_commands"]
                    del y["prefix_trace"];del y["prefix_commands"]
            group[arm]=rows
        path=out/f"{split}.json.xz"
        body=lzma.compress((json.dumps(group,separators=(",",":"))+"\n").encode(),preset=6)
        path.write_bytes(body)
        index[split]={"file":path.name,"sha256":hashlib.sha256(body).hexdigest(),"source_sha256":hashes}
    (out/"index.json").write_text(json.dumps(index,indent=2)+"\n")
    for split in SEEDS:
        for arm in summary[split]:
            assert read_archive(out,split,arm,packed=True)==json.loads(gzip.decompress((out/f"{split}_{arm}.json.gz").read_bytes()))
    for split in SEEDS:
        for arm in summary[split]:(out/f"{split}_{arm}.json.gz").unlink()

def read_archive(out,split,arm,packed=False):
    p=out/f"{split}_{arm}.json.gz"
    if p.exists() and not packed:return json.loads(gzip.decompress(p.read_bytes()))
    index=json.loads((out/"index.json").read_text())[split]
    b=(out/index["file"]).read_bytes();assert hashlib.sha256(b).hexdigest()==index["sha256"]
    group=json.loads(lzma.decompress(b));rows=group[arm];base=group["baseline"]
    if arm!="baseline":
        for x,y in zip(base,rows):
            # Reinsert in original order to reconstruct the exact source bytes.
            rebuilt={}
            for key,value in x.items():
                rebuilt[key]=y[key] if key in y else value
            y.clear();y.update(rebuilt)
    assert hashlib.sha256((json.dumps(rows,indent=2)+"\n").encode()).hexdigest()==index["source_sha256"][arm]
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=2);p.add_argument("--pack",action="store_true",help="Losslessly pack a completed output directory");a=p.parse_args();pack(a.output) if a.pack else run(a.cache,a.reference_cache,a.output,a.workers)
