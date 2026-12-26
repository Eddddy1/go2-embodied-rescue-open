# SPDX-License-Identifier: Apache-2.0
"""CEM trajectory search for simulated pose recovery. No hardware interface."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT, ensure_assets
from benchmark.physics_benchmark import make_model, NAMES, DEFAULT, DT, DECIMATION, STEP

C = json.loads((ROOT / "configs/terrain_getup_v05.json").read_text())
CONDITIONS = tuple(C["initial_conditions"])
# Canonical positive-roll layout (right side down). Left/right mirroring swaps corresponding legs
# and reverses hip angles, matching the geometric sagittal reflection.
MIRROR = np.array([3,4,5,0,1,2,9,10,11,6,7,8])
SIGN = np.tile([-1.,1.,1.],4)
REST = np.tile([0.0,1.32,-2.48],4)
# Bounds on the optimization parameters, narrower than model joint limits.
LO = np.tile([-.55,-.1,-2.7],4)
HI = np.tile([.55,2.4,-.80],4)

def mirrored(q):
    return np.asarray(q)[MIRROR] * SIGN

def case(condition, seed, cache, params):
    rng = np.random.default_rng(seed)
    # Alternate flat and low raised-strip geometry in each split.
    terrain = "open" if seed % 2 == 0 else "rubble"
    m = make_model(terrain,cache)
    d = mujoco.MjData(m)
    base = mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base")
    joints = np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES])
    qa,va = m.jnt_qposadr[joints],m.jnt_dofadr[joints]
    ai = np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in NAMES])
    lower, upper = m.jnt_range[joints].T
    foot_ids = set()
    for i in range(m.ngeom):
        body = mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[i])) or ""
        if "calf" in body.lower() and int(m.geom_type[i])==int(mujoco.mjtGeom.mjGEOM_SPHERE):
            foot_ids.add(i)
    # Low rubble start over first strip, no geometry edits after initialization.
    floor = .05 if terrain == "rubble" else 0.
    x = 1.0 if terrain == "rubble" else 0.
    roll = {"crouched":0., "side_left":math.pi/2, "side_right":-math.pi/2}[condition]
    roll += float(rng.uniform(-.12,.12))
    d.qpos[:3] = [x+float(rng.uniform(-.05,.05)),float(rng.uniform(-.08,.08)),floor+(.16 if condition=="crouched" else .30)]
    d.qpos[3:7] = [math.cos(roll/2),math.sin(roll/2),0,0]
    d.qpos[qa] = np.clip(REST+rng.uniform(-.12,.12,12),lower,upper)
    mujoco.mj_forward(m,d)
    # Let gravity settle for 0.40 s with folded-leg PD before recovery.
    def advance(target):
        for _ in range(DECIMATION):
            torque=25.*(target-d.qpos[qa])-.5*d.qvel[va]
            d.ctrl[ai]=np.clip(torque,m.actuator_ctrlrange[ai,0],m.actuator_ctrlrange[ai,1])
            mujoco.mj_step(m,d)
    for _ in range(20):
        advance(np.clip(REST,lower,upper))
    initial = d.qpos[:3].copy()
    initial_up = float(d.xmat[base,8])
    initial_height = float(initial[2])
    # A direct stand baseline shares the same PD, rate and torque bounds.
    start_q = d.qpos[qa].copy()
    if params is None or condition=="crouched":
        # Crouch is intentionally unchanged (no unnecessary recovery motion).
        keyframes = [(0.,start_q),(.8,DEFAULT)]
    else:
        p=np.asarray(params).reshape(-1,12)
        if condition=="side_right":
            p=np.stack([mirrored(q) for q in p])
        if len(p)==2:
            keyframes = [(0.,start_q),(.65,p[0]),(1.35,p[1]),(2.20,DEFAULT)]
        elif len(p)==3:
            keyframes = [(0.,start_q),(.24,p[0]),(.60,p[1]),(1.10,p[2]),(1.85,DEFAULT)]
        else:
            raise ValueError("invalid keyframe count")
    stable = max_stable = 0
    final_up = initial_up
    reward_sum = 0.
    target = start_q.copy()
    peak_torque = 0.
    for t in range(int(round(C["sim_seconds"]/STEP))):
        time=t*STEP
        desired=keyframes[-1][1]
        for (ta,a),(tb,b) in zip(keyframes,keyframes[1:]):
            if time<tb:
                frac=float(np.clip((time-ta)/(tb-ta),0,1))
                desired=(1-frac)*a+frac*b
                break
        desired=np.clip(desired,lower,upper)
        rate=.12 if params is not None and np.asarray(params).shape==(3,12) and condition!="crouched" else .06
        target+=np.clip(desired-target,-rate,rate)
        advance(target)
        peak_torque=max(peak_torque,float(np.max(np.abs(d.ctrl[ai]))))
        up=float(d.xmat[base,8]); z=float(d.qpos[2]-floor); speed=float(np.linalg.norm(d.qvel[:3])); omega=float(np.linalg.norm(d.qvel[3:6]))
        feet=set()
        for i,c in enumerate(d.contact[:d.ncon]):
            a,b=int(c.geom1),int(c.geom2)
            if a in foot_ids and int(m.geom_bodyid[b])==0:
                foot=a
            elif b in foot_ids and int(m.geom_bodyid[a])==0:
                foot=b
            else:
                continue
            f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
            if f[0]>1.0:feet.add(foot)
        shift=float(np.linalg.norm(d.qpos[:2]-initial[:2]))
        pose=(up>.94 and .24<z<.43 and speed<.18 and omega<.4 and len(feet)>=3 and shift<.65)
        stable=stable+1 if pose else 0
        max_stable=max(max_stable,stable)
        if time>2.2:
            reward_sum+=up+2*min(z,.33)-.2*speed-.05*omega-.5*shift+.1*len(feet)
        final_up=up
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            break
    success=bool(stable*STEP>=C["stable_seconds"])
    delta=float(np.linalg.norm(d.qpos[:2]-initial[:2]))
    score=float((100 if success else 0)+reward_sum/max(1,int((C["sim_seconds"]-2.2)/STEP))+max_stable*STEP-.5*delta)
    return {"condition":condition,"seed":seed,"terrain":terrain,"success":success,
            "initial_upright":initial_up,"initial_height_m":initial_height,"final_upright":final_up,
            "final_height_m":float(d.qpos[2]-floor),"final_stable_s":stable*STEP,"max_stable_s":max_stable*STEP,
            "displacement_m":delta,"peak_last_substep_torque_nm":peak_torque,"score":score}

def eval_one(args):
    cond,seed,cache,p=args
    return case(cond,seed,cache,p)

def evaluate(pool,cache,seeds,params,conditions=CONDITIONS):
    return list(pool.map(eval_one,[(c,s,cache,params) for c in conditions for s in seeds]))

def summary(rows):
    return {c:{"success":sum(r["success"] for r in rows if c=="all" or r["condition"]==c),
               "n":sum(1 for r in rows if c=="all" or r["condition"]==c)} for c in ("all",)+CONDITIONS}

def load(path):
    with np.load(path,allow_pickle=False) as data:
        p=data["keyframes"]
        if p.shape!=(2,12) or not np.isfinite(p).all() or (p<LO).any() or (p>HI).any():
            raise ValueError("invalid numerical checkpoint")
        return p

def run(out,cache,checkpoint=None):
    assert len(set(C["train_seeds"]+C["validation_seeds"]+C["test_seeds"]))==sum(len(C[x]) for x in ("train_seeds","validation_seeds","test_seeds"))
    out.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(cache)
    log=[]
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        if checkpoint:
            best=load(checkpoint)
        else:
            rng=np.random.default_rng(C["optimizer_seed"])
            mean=np.stack([REST.copy(),DEFAULT.copy()])
            # Asymmetric canonical targets encourage roll onto the feet.
            mean[0,[0,6]]=.35
            mean[0,[3,9]]=-.40
            mean[1,[0,6]]=.22
            sd=np.tile([.25,.55,.45],(2,4))
            best=mean.copy();bestscore=-np.inf
            for gen in range(C["generations"]):
                candidates=[best.copy()]+[np.clip(mean+sd*rng.normal(size=(2,12)),LO,HI) for _ in range(C["population"]-1)]
                tasks=[(cond,s,cache,p) for p in candidates for cond in ("side_left","side_right") for s in C["train_seeds"]]
                results=list(pool.map(eval_one,tasks))
                n=2*len(C["train_seeds"])
                groups=[results[i*n:(i+1)*n] for i in range(len(candidates))]
                scores=[float(np.mean([r["score"] for r in rows])) for rows in groups]
                rank=np.argsort(scores)[::-1]
                if scores[rank[0]]>bestscore:
                    bestscore=scores[rank[0]]
                    best=candidates[rank[0]].copy()
                elite=np.asarray([candidates[i] for i in rank[:C["elite"]]])
                mean=.2*mean+.8*elite.mean(axis=0)
                sd=np.maximum(.08,.3*sd+.7*elite.std(axis=0))
                log.append({"generation":gen,"candidates":len(candidates),"scores":scores,
                            "best_score":bestscore,"best_success":sum(r["success"] for r in groups[int(rank[0])]),
                            "trials":groups,"keyframes":[p.tolist() for p in candidates]})
                print(gen,bestscore,log[-1]["best_success"],flush=True)
                np.savez_compressed(out/"terrain_getup_v05.npz",keyframes=best.astype(np.float32))
                (out/"training.json").write_text(json.dumps(log,indent=2)+"\n")
            best=load(out/"terrain_getup_v05.npz")
        report={"scope":"pose recovery only; simulated settled initial poses; common PD controller; no physical deployment","configuration":C,"training_rollouts":sum(x["candidates"]*2*len(C["train_seeds"]) for x in log)}
        for split in ("validation","test"):
            arms={}
            for arm,p in (("direct_stand",None),("cem",best)):
                rows=evaluate(pool,cache,C[split+"_seeds"],p)
                arms[arm]={"summary":summary(rows),"trials":rows}
            report[split]=arms
            print(split,{k:v["summary"] for k,v in arms.items()},flush=True)
            if split=="validation":
                a,b=arms["cem"]["summary"],arms["direct_stand"]["summary"]
                report["validation_gate_passed"]=a["all"]["success"]>b["all"]["success"] and all(a[c]["success"]>=b[c]["success"] for c in CONDITIONS)
                report["selected"]="cem" if report["validation_gate_passed"] else "direct_stand"
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    run(a.output,a.cache,a.checkpoint)
