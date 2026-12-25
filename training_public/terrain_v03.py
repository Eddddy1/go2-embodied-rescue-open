# SPDX-License-Identifier: Apache-2.0
"""Risk-constrained ray-conditioned terrain calibration on three native course families."""
import argparse
import csv
import json
import math
from pathlib import Path
import mujoco
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_feedforward_v02 import FeedforwardRayEnv
from training_public.terrain_v02 import evaluate,summarize,score
CONFIG=Path(__file__).with_name("terrain_v03.json")
MODES=("fixed","perturbed","irregular")
REFERENCE=[.3,.5,0.,0.,0.,0.] # v0.2 speed-only feedforward formula

class MultiTerrainEnv(FeedforwardRayEnv):
    """Additional collider geometry is never read by the actor's ray scanner."""
    def __init__(self,cache,mode):
        if mode not in MODES:raise ValueError("unknown terrain family")
        self.mode=mode
        super().__init__(cache,randomize=mode!="fixed")
    def reset(self,*,seed=None,options=None):
        # Reset orientations before inherited layout randomization, then optionally modify.
        self.model.geom_quat[self.terrain_ids]=np.array([1.,0.,0.,0.])
        obs,info=super().reset(seed=seed,options=options)
        if self.mode=="irregular":
            m,d=self.model,self.data
            self.layout[:,1]=self.np_random.uniform(-.12,.12,4)
            self.layout[:,2]=self.np_random.uniform(.13,.26,4)
            self.layout[:,3]=self.np_random.uniform(.9,1.10,4)
            self.layout[:,4]*=self.np_random.uniform(1.05,1.35,4)
            angles=self.np_random.uniform(-.22,.22,4)
            for i,(x,y,hx,hy,hz),ang in zip(self.terrain_ids,self.layout,angles):
                m.geom_pos[i]=[x,y,hz];m.geom_size[i]=[hx,hy,hz]
                m.geom_quat[i]=[math.cos(ang/2),0,0,math.sin(ang/2)]
            qpos=d.qpos.copy();qvel=d.qvel.copy()
            mujoco.mj_setConst(m,d);d.qpos[:]=qpos;d.qvel[:]=qvel
            mujoco.mj_forward(m,d)
            obs=self.obs()
        return obs,info

def actor_from_params(params):
    p=np.asarray(params,dtype=np.float32)
    # max base speed reduction .10 m/s; yaw/leg corrections remain symmetric.
    if p.shape!=(6,) or not np.isfinite(p).all() or not(0<=p[0]<=.4 and 0<=p[1]<=1. and 0<=p[2]<=.2 and max(abs(p[3:5]))<=.25 and 0<=p[5]<=.2):
        raise ValueError("invalid terrain v0.3 coefficients")
    def actor(o):
        a=np.zeros(15,np.float32);h=o[45:51]
        if not np.isfinite(o).all() or np.min(h)<0. or max(h)<.1 or -o[5]<.70 or o[55]<.99:return a
        near=float(np.clip(max(h[:2]),0.,1.));ahead=float(np.clip(max(h[2:]),0.,1.))
        rise=max(0.,ahead-near)
        f=(1.-p[1])*ahead+p[1]*rise
        # Pose warning before extreme tilt; angular pitch rate is corrected-frame local.
        tilt=float(np.clip((.94+o[5])/.20,0.,1.))
        pitch=float(np.clip((abs(o[1])-.08)/.20,0.,1.))
        thigh=p[3]*f;calf=p[4]*f
        a[:12]=[0,thigh,calf,0,thigh,calf,0,.5*thigh,.5*calf,0,.5*thigh,.5*calf]
        a[12]=-min(.4,p[0]*f+p[2]*tilt+p[5]*pitch)
        return a
    return actor

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:return actor_from_params(z["params"])

def combine(rows):
    return [r for m in MODES for r in rows[m]]

def run_split(envs,actor,seeds):
    return {m:evaluate(envs[m],actor,seeds[m]) for m in MODES}

def stats(rows):
    return {"all":summarize(combine(rows)),**{m:summarize(rows[m]) for m in MODES}}

def feasible(candidate,baseline,strict_domain):
    a,b=stats(candidate),stats(baseline)
    return a["all"]["fall"]<=b["all"]["fall"] and a["all"]["out"]<=b["all"]["out"] and a["all"]["success"]>=b["all"]["success"] and (not strict_domain or all(a[m]["fall"]<=b[m]["fall"] and a[m]["out"]<=b[m]["out"] for m in MODES))

def rank(rows):
    a=summarize(combine(rows))
    return (a["success"],-a["fall"],-a["out"],score(combine(rows)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--config",type=Path,default=CONFIG)
    a=p.parse_args();c=json.loads(a.config.read_text())
    groups=[set(s for m in MODES for s in c[k][m]) for k in ("train","validation","test")]
    assert not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3))
    a.output.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(a.cache);envs={m:MultiTerrainEnv(cache,m) for m in MODES}
    train=[];validation=[];selected=None
    if a.checkpoint:actor=load_actor(a.checkpoint)
    else:
        # All candidates are declared before any run; zero residual is index 0.
        for i,param in enumerate(c["candidates"]):
            rows=run_split(envs,actor_from_params(param),c["train"])
            rec={"candidate":i,"params":param,"score":score(combine(rows)),"summary":stats(rows),"trials":rows}
            train.append(rec);print("train",i,rec["summary"]["all"],flush=True)
            (a.output/"train_history.json").write_text(json.dumps(train,indent=2)+"\n")
        base=train[0]["trials"]
        eligible=[t for t in train[1:] if feasible(t["trials"],base,False)]
        eligible.sort(key=lambda t:rank(t["trials"]),reverse=True)
        shortlist=[0]+[t["candidate"] for t in eligible[:c["validation_shortlist"]]]
        # Validation is separate and strictly constrained; test is untouched.
        for i in shortlist:
            rows=run_split(envs,actor_from_params(c["candidates"][i]),c["validation"])
            rec={"candidate":i,"params":c["candidates"][i],"score":score(combine(rows)),"summary":stats(rows),"trials":rows}
            validation.append(rec);print("validation",i,rec["summary"]["all"],flush=True)
            (a.output/"validation_history.json").write_text(json.dumps(validation,indent=2)+"\n")
        baseval=validation[0]["trials"]
        valid=[x for x in validation if feasible(x["trials"],baseval,True)]
        selected=max(valid,key=lambda x:rank(x["trials"]))["candidate"]
        chosen=np.array(c["candidates"][selected],dtype=np.float32)
        np.savez_compressed(a.output/"terrain_v03.npz",params=chosen)
        actor=load_actor(a.output/"terrain_v03.npz")
        with (a.output/"calibration_curve.csv").open("w") as f:
            w=csv.writer(f);w.writerow(["split","candidate","objective","success","falls","stalls","eligible"])
            for label,rows,b in [("train",train,base),("validation",validation,baseval)]:
                for x in rows:
                    s=x["summary"]["all"];w.writerow([label,x["candidate"],x["score"],s["success"],s["fall"],s["stall"],int(feasible(x["trials"],b,label=="validation"))])
        print("selected",selected,"from",shortlist,flush=True)
    test={}
    for m in MODES:
        test[m]={"baseline":evaluate(envs[m],None,c["test"][m]),"v02_reference":evaluate(envs[m],actor_from_params(REFERENCE),c["test"][m]),"selected":evaluate(envs[m],actor,c["test"][m])}
        print("test",m,{k:summarize(v) for k,v in test[m].items()},flush=True)
    report={"scope":"sim-only ray range scanner, corrected frame, fixed/perturbed/irregular terrain, strict bounds, train+validation risk gate",
            "config":c,"train":train,"validation":validation,"selected_candidate":selected,"test":test}
    (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()
