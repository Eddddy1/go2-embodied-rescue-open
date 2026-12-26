# SPDX-License-Identifier: Apache-2.0
"""Supplementary frozen v26 protocol, historical v23 Thompson initialization; new seeds."""
import argparse,copy,json,lzma
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_controllability_v26 as m
from training_public import terrain_failure_cache_v23 as v
from training_public.terrain_direct_distill_v20 import load_actor
C_B={**m.C,"train":[list(range(261700,261712))],"validation":list(range(261940,261952)),"test":list(range(261960,261976)),"seed":261981}
INIT=ROOT/"models/terrain_failure_thompson_v23.npz"
def fit_arm(task):
    cache,path,out,arm=task;torch.set_num_threads(1);m.C.update(C_B);e=v.new_probe(cache,path);actor=load_actor(INIT);base=v.base_labels();rng=np.random.default_rng(C_B["seed"]);post={k:[[1.,1.],[1.,1.]] for k in m.CATS};data=out/"pairs";data.mkdir(exist_ok=True)
    pool=[];cases=[];labels=[];manifests=[]
    for ep,s in enumerate(C_B["train"][0]):
        flat=(ep%4)<2;info,ss=m.collect(e,s,flat,actor,arm,0,ep);cases.append(info);pool.extend(ss)
    if not pool:raise RuntimeError("empty actual cache")
    failed=[s for s in pool if s["outcome"]!="SUCCESS"];eligible=failed or pool;remaining=list(range(len(eligible)));count=Counter();tags=Counter();br=[]
    for j in range(C_B["budget"]):
        if not remaining:remaining=list(range(len(eligible)))
        i,reason=m.select(eligible,remaining,rng,arm,j,count,post);remaining.remove(i);s=eligible[i]
        info,lr,tr=m.paired(e,s,actor);info.update(selection=reason,id=j);br.append(info);k=s["cat"];count[k]+=1;tags.update(s["tags"])
        u,sa=post[k];u[0]+=int(info["useful"]);u[1]+=int(not info["useful"]);sa[0]+=int(info["safe"]);sa[1]+=int(not info["safe"])
        if info["accepted"]:labels.extend(tr)
        manifest=m.write_pair(data,arm,0,j,s,lr,tr);manifest.update(round=0,arm=arm,id=j);manifests.append(manifest)
    new=out/f"{arm}_final.npz";curve=v.fit(INIT,new,labels,base,261230)
    q={"round":0,"rollout":v.metrics(cases),"cases":cases,"cache_states":len(pool),"eligible_states":len(eligible),"failed_only":bool(failed),"candidate_categories":dict(Counter(s["cat"] for s in eligible)),"candidate_tags":dict(Counter(tag for s in eligible for tag in s["tags"])),"missing_categories":[k for k in m.CATS if not any(s["cat"]==k for s in eligible)],"selected_categories":dict(count),"selected_tags":dict(tags),"selection_reasons":dict(Counter(x["selection"] for x in br)),"attempts":len(br),"accepted":sum(x["accepted"] for x in br),"safe":sum(x["safe"] for x in br),"pre_guard_abstain":sum(not x["pre_guard"] for x in br),"native_teacher_substeps":sum(x["teacher"]["native_substeps"] for x in br if x["teacher"]),"native_learner_substeps":sum(x["learner"]["native_substeps"] for x in br if x["learner"]),"cumulative_labels":len(labels),"posterior":copy.deepcopy(post),"branches":br,"curve":curve,"updates":C_B["updates"]}
    (out/f"{arm}_training.json.xz").write_bytes(lzma.compress(json.dumps({"arm":arm,"rounds":[q],"manifest":manifests,"initial":"historical_v23_thompson","config":C_B}).encode()))
    print(arm,{k:q[k] for k in ("rollout","candidate_categories","selected_categories","accepted","safe","pre_guard_abstain","cumulative_labels")},flush=True);return arm,q
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache/rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--mode",choices=("train","test"),default="train");a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(a.reference_cache);m.C.update(C_B)
    if a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=False)
        with ProcessPoolExecutor(max_workers=C_B["workers"]) as pool:res=dict(pool.map(fit_arm,[(cache,ref,a.output,arm) for arm in m.ARMS]))
        (a.output/"summary_training.json.xz").write_bytes(lzma.compress(json.dumps({"config":C_B,"arms":res}).encode()))
    models={arm:a.output/f"{arm}_final.npz" for arm in m.ARMS};models["historical_v23_thompson"]=INIT
    split="validation" if a.mode=="train" else "test"
    with ProcessPoolExecutor(max_workers=C_B["workers"]) as pool:res=dict(pool.map(m.eval_arm,[(cache,ref,arm,model,C_B[split]) for arm,model in models.items()]))
    gate=all(v.gate(res["controllable"]["summary"],res[k]["summary"]) for k in models if k!="controllable")
    report={"config":C_B,"split":split,"initial":"historical_v23_thompson","arms":res,"gate":gate}
    (a.output/(split+".json.xz")).write_bytes(lzma.compress(json.dumps(report).encode()));print(split,{k:r["summary"] for k,r in res.items()},gate,flush=True)
if __name__=="__main__":main()
