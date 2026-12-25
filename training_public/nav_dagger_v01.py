# SPDX-License-Identifier: Apache-2.0
"""Simulation DAgger-style aggregation on learner-visited states and mixed teacher rollouts.

New public procedural layouts, sensor/odometry observations, no historical
competition data; teacher is same explicitly map-free reactive geometry
controller used in the heuristic comparator. Not a full DAgger reproduction.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import policy_session
from training_public.nav_v01 import (
    CFG,BIN,layout,model_for,rollout,load_weights,save_weights,generate_layouts,angular_metrics,
)

DAGGER_LAYOUTS=[900,901,902,903]
DAGGER_SEEDS=[14,25,36]
NEW_TEST_LAYOUTS=[1005,1006,1007]

def collect(cache,weights,output):
    model=load_weights(weights);torch.set_num_threads(1);ppo=policy_session(ensure_assets(cache))
    features=[];labels=[];episode=[];rows=[]
    for i,layout_seed in enumerate(DAGGER_LAYOUTS):
        name=f"holdout_{layout_seed}";m=model_for(cache,name,layout(layout_seed))
        for seed in DAGGER_SEEDS:
            xs=[];ys=[]
            def record(x,y):xs.append(x);ys.append(y)
            result=rollout(m,ppo,model,name,seed,"dagger_mix",dagger_observer=record,teacher_probability=.85)
            idx=len(rows);features.extend(xs);labels.extend(ys);episode.extend([idx]*len(xs))
            rows.append({**result,"layout_seed":layout_seed,"teacher_labelled_steps":len(xs)})
            print(json.dumps(rows[-1]),flush=True)
    np.savez_compressed(output/"dagger_data.npz",features=np.array(features,np.float32),labels=np.array(labels,np.int64),episode=np.array(episode,np.int32))
    (output/"dagger_collection.json").write_text(json.dumps({"scope":"native MuJoCo mixed rollouts, oracle-map-free heuristic teacher queried on visited states, fixed 85% teacher action probability, includes failed episodes","episodes":rows},indent=2)+"\n")

def fit(input_file,weights,output,updates):
    torch.set_num_threads(2);torch.manual_seed(123);rng=np.random.default_rng(123)
    with np.load(input_file,allow_pickle=False) as d:
        features=d["features"];labels=d["labels"];episode=d["episode"]
    seq=32;xs=[];ys=[]
    for ep in np.unique(episode):
        ix=np.flatnonzero(episode==ep)
        for j in range(0,max(0,len(ix)-seq+1),4):
            s=ix[j:j+seq];xs.append(features[s]);ys.append(labels[s])
    ax,ay,_=generate_layouts(range(100,180),12)
    vx,vy,_=generate_layouts(range(500,512),12)
    dx=torch.from_numpy(np.array(xs,np.float32));dy=torch.from_numpy(np.array(ys,np.int64))
    ax=torch.from_numpy(ax);ay=torch.from_numpy(ay)
    model=load_weights(weights).train();opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    hist=[]
    for i in range(updates):
        # Actual mixed-rollout correction sequences and original analytical examples.
        j=rng.integers(len(dx),size=24);k=rng.integers(len(ax),size=12)
        x=torch.cat([dx[j],ax[k]]);y=torch.cat([dy[j],ay[k]])
        logits,_=model(x);loss=nn.functional.cross_entropy(logits.reshape(-1,len(BIN)),y.flatten())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if i%100==0 or i+1==updates:
            row={"update":i+1,"loss":float(loss.detach()),"analytical_validation":angular_metrics(model,vx,vy)}
            hist.append(row);print(json.dumps(row),flush=True)
    save_weights(model,output/"nav_dagger_v01.npz")
    (output/"dagger_fit.json").write_text(json.dumps({"scope":"new simulation DAgger-style mixed teacher/student relabelling; no claim of contest reproduction","native_samples":len(labels),"native_sequences":len(dx),"analytical_sequences":len(ax),"updates":updates,"history":hist,"fresh_test_layouts_excluded_from_training":NEW_TEST_LAYOUTS},indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--weights",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--updates",type=int,default=400)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    collect(a.cache,a.weights,a.output);fit(a.output/"dagger_data.npz",a.weights,a.output,a.updates)
