# SPDX-License-Identifier: Apache-2.0
"""Separate anticipatory, smoothed ray-conditioned terrain residual experiment."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_v02 import RayTerrainEnv,evaluate,summarize,score

CONFIG=Path(__file__).with_name("terrain_feedforward_v02.json")
class FeedforwardRayEnv(RayTerrainEnv):
    def reset(self,*,seed=None,options=None):
        self.filtered_action=np.zeros(15,np.float32)
        return super().reset(seed=seed,options=options)
    def step(self,action):
        # Low-pass smoothing; exact zero immediately restores the frozen base.
        a=np.asarray(action,dtype=np.float32)
        if np.max(np.abs(a))<1e-8 or self.data.xmat[self.base].reshape(3,3)[2,2]<.70:
            self.filtered_action[:]=0.
        else:
            self.filtered_action=.80*self.filtered_action+.20*np.clip(a,-1.,1.)
        return super().step(self.filtered_action)

def actor_from_params(params):
    p=np.asarray(params,dtype=np.float32)
    if p.shape!=(6,) or not np.isfinite(p).all() or not (0<=p[0]<=.6 and max(abs(p[1:5]))<=.4 and 0<=p[5]<=.3):
        raise ValueError("invalid feedforward coefficients")
    def actor(o):
        a=np.zeros(15,np.float32);h=o[45:51]
        if not np.isfinite(o).all() or np.min(h)<0. or max(h)<.1 or -o[5]<.70 or o[55]<.99:return a
        near=np.clip(max(h[:2]),0.,1.)
        ahead=np.clip(max(h[2:]),0.,1.)
        rise=np.clip(ahead-near,0.,1.)
        # Continuous small adjustments keyed only to ahead/near ray profile, never to stall.
        f=np.clip(.5*ahead+.5*rise,0.,1.)
        r=np.clip(.5*near+.5*max(h[0]-ahead,0.),0.,1.)
        thigh=p[1]*f;calf=p[2]*f
        rear_thigh=p[3]*r;rear_calf=p[4]*r
        tilt=np.clip((.92+o[5])/.15,0.,1.)
        return np.array([0,thigh,calf,0,thigh,calf,0,rear_thigh,rear_calf,0,rear_thigh,rear_calf,-min(.6,p[0]*f+p[5]*tilt),0,0],np.float32)
    return actor

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:return actor_from_params(z["params"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--config",type=Path,default=CONFIG)
    a=p.parse_args();c=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=False)
    assert not(set(c["train_fixed"]+c["train_perturbed"])&set(c["test_fixed"]+c["test_perturbed"]))
    cache=ensure_assets(a.cache);fixed=FeedforwardRayEnv(cache,False);pert=FeedforwardRayEnv(cache,True)
    history=[]
    if a.checkpoint:actor=load_actor(a.checkpoint)
    else:
        best=None;best_score=-np.inf
        for i,param in enumerate(c["candidates"]):
            actor=actor_from_params(param)
            rows=evaluate(fixed,actor,c["train_fixed"])+evaluate(pert,actor,c["train_perturbed"])
            rec={"candidate":i,"params":param,"score":score(rows),"summary":summarize(rows),"trials":rows}
            history.append(rec);print(i,rec["score"],rec["summary"],flush=True)
            if rec["score"]>best_score:best_score=rec["score"];best=np.array(param,dtype=np.float32)
            (a.output/"training_history.json").write_text(json.dumps(history,indent=2)+"\n")
            np.savez_compressed(a.output/"terrain_feedforward_v02.npz",params=best)
        actor=load_actor(a.output/"terrain_feedforward_v02.npz")
        with (a.output/"learning_curve.csv").open("w") as f:
            w=csv.writer(f);w.writerow(["candidate","episodes_total","score","running_best_score","success","fall","stall"])
            running=-np.inf
            for i,x in enumerate(history):
                running=max(running,x["score"]);s=x["summary"]
                w.writerow([i,(i+1)*s["episodes"],x["score"],running,s["success"],s["fall"],s["stall"]])
    results={}
    for label,env,seeds in [("fixed_rubble",fixed,c["test_fixed"]),("perturbed_rubble",pert,c["test_perturbed"])]:
        base=evaluate(env,None,seeds);trained=evaluate(env,actor,seeds)
        results[label]={"baseline":base,"trained":trained}
        print(label,"baseline",summarize(base),"trained",summarize(trained),flush=True)
    (a.output/"report.json").write_text(json.dumps({"scope":"simulator only, ray-based feedforward, strict bounds, corrected frame, frozen actor","config":c,"history":history,"results":results},indent=2)+"\n")
if __name__=="__main__":main()
