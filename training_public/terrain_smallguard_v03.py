# SPDX-License-Identifier: Apache-2.0
"""Independent, very small ray/low-speed corrective calibration with risk gate."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_corrected import CorrectedTerrainEnv
from training_public.terrain_v02 import evaluate,summarize,score
from training_public.terrain_v03 import MultiTerrainEnv,MODES,run_split,stats,combine,rank,feasible
CONFIG=Path(__file__).with_name("terrain_smallguard_v03.json")
def observation_safe(o):
    h=o[45:51]
    return bool(np.isfinite(o).all() and np.min(h)>=0 and max(h)>=.1 and -o[5]>=.70 and o[55]>=.99)

class SmallGuardEnv(MultiTerrainEnv):
    def obs(self):
        self._latest=super().obs()
        return self._latest.copy()
    def step(self,action):
        if not observation_safe(self._latest):
            self.filtered_action[:]=0.
        else:
            self.filtered_action=.90*self.filtered_action+.10*np.clip(np.asarray(action,dtype=np.float32),-1.,1.)
        return CorrectedTerrainEnv.step(self,self.filtered_action)

def actor_from_params(params):
    p=np.asarray(params,dtype=np.float32)
    if p.shape!=(4,) or not np.isfinite(p).all() or not(-.050001<=p[0]<=.050001 and .19<=p[1]<=.51 and 0<=p[2]<=1 and .70<=p[3]<=.95):
        raise ValueError("invalid tiny-guard parameters")
    def actor(o):
        a=np.zeros(15,np.float32)
        if not observation_safe(o):return a
        h=o[45:51]
        near=float(np.clip(max(h[:2]),0.,1.))
        ahead=float(np.clip(max(h[2:]),0.,1.))
        rise=max(0.,ahead-near)
        # Joint gate: measured upcoming elevation AND low measured body speed.
        # No slowdown on normal-speed flat regions; no stall-triggered pulse.
        terrain=np.clip(((1-p[2])*ahead+p[2]*rise-.1)/.9,0.,1.)
        velocity=float(o[51]/2.)
        low_speed=np.clip((p[1]-max(0.,velocity))/max(.1,p[1]),0.,1.)
        upright=-float(o[5])
        # Warning gently removes the small correction; does not command braking.
        posture=np.clip((upright-p[3])/max(.05,1.-p[3]),0.,1.)
        a[12]=p[0]/.25*terrain*low_speed*posture
        return a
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
    groups=[set(s for m in MODES for s in c[k][m]) for k in ("train","validation","test")]
    assert not any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3))
    cache=ensure_assets(a.cache);envs={m:SmallGuardEnv(cache,m) for m in MODES}
    train=[];validation=[];selected=None
    if a.checkpoint:actor=load_actor(a.checkpoint)
    else:
        for i,param in enumerate(c["candidates"]):
            rows=run_split(envs,actor_from_params(param),c["train"])
            rec={"candidate":i,"params":param,"score":score(combine(rows)),"summary":stats(rows),"trials":rows}
            train.append(rec);print("train",i,rec["summary"]["all"],flush=True)
            (a.output/"train_history.json").write_text(json.dumps(train,indent=2)+"\n")
        base=train[0]["trials"];eligible=[t for t in train[1:] if feasible(t["trials"],base,False)]
        eligible.sort(key=lambda t:rank(t["trials"]),reverse=True)
        shortlist=[0]+[t["candidate"] for t in eligible[:c["validation_shortlist"]]]
        for i in shortlist:
            rows=run_split(envs,actor_from_params(c["candidates"][i]),c["validation"])
            rec={"candidate":i,"params":c["candidates"][i],"score":score(combine(rows)),"summary":stats(rows),"trials":rows}
            validation.append(rec);print("validation",i,rec["summary"]["all"],flush=True)
            (a.output/"validation_history.json").write_text(json.dumps(validation,indent=2)+"\n")
        baseval=validation[0]["trials"]
        valid=[x for x in validation if feasible(x["trials"],baseval,True)]
        selected=max(valid,key=lambda x:rank(x["trials"]))["candidate"]
        np.savez_compressed(a.output/"terrain_smallguard_v03.npz",params=np.array(c["candidates"][selected],dtype=np.float32))
        actor=load_actor(a.output/"terrain_smallguard_v03.npz");print("selected",selected,"shortlist",shortlist,flush=True)
        with (a.output/"calibration_curve.csv").open("w") as f:
            w=csv.writer(f);w.writerow(["split","candidate","objective","success","falls","stalls","eligible"])
            for label,rows,b in [("train",train,base),("validation",validation,baseval)]:
                for x in rows:
                    s=x["summary"]["all"];w.writerow([label,x["candidate"],x["score"],s["success"],s["fall"],s["stall"],int(feasible(x["trials"],b,label=="validation"))])
    test={}
    for m in MODES:
        test[m]={"baseline":evaluate(envs[m],None,c["test"][m]),"selected":evaluate(envs[m],actor,c["test"][m])}
        print("test",m,{k:summarize(v) for k,v in test[m].items()},flush=True)
    (a.output/"report.json").write_text(json.dumps({"scope":"simulator-only ray/profile tiny forward correction and risk selection; strict bounds","config":c,"train":train,"validation":validation,"selected_candidate":selected,"test":test},indent=2)+"\n")
if __name__=="__main__":main()
