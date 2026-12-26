# SPDX-License-Identifier: Apache-2.0
"""Separate native reference/direct-action blend diagnostic; no newly trained residual."""
import argparse,json,lzma
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_failure_cache_v23 as v
from training_public.terrain_direct_distill_v20 import load_actor,teacher_action
from training_public.terrain_envelope_v10 import digest
from training_public.terrain_progress_correction_v29 import INIT
C={"train":list(range(291700,291708)),"validation":list(range(291940,291952)),"test":list(range(291960,291976)),"alphas":[.15,.35],"workers":3}
def evaluate(task):
    cache,ref,seed,flat,arm,alpha,path=task;torch.set_num_threads(1);e=v.new_probe(cache,ref);direct=load_actor(path);historical=load_actor(INIT)
    if arm=="initial_v26b":actor=historical
    elif arm=="progress_direct":actor=direct
    elif arm=="reference":actor=lambda o:teacher_action(e)
    else:actor=lambda o:((1.-alpha)*teacher_action(e)+alpha*direct(o)).astype(np.float32)
    info,_,_,_=v.rollout(e,seed,flat,actor,-1,-1,0,-1,False);info.update(arm=arm,alpha=alpha,trace_sha256=digest(np.asarray(info.get("trace",[]))))
    return info
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache/rough_reference_v04");p.add_argument("--model",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(a.reference_cache);a.output.mkdir(parents=True,exist_ok=False)
    rep={"config":C,"scope":"actual native fixed-reference/direct action interpolation; no newly learned residual, no heldout selection"}
    for split,seeds in [(k,C[k]) for k in ("train","validation","test")]:
        arms={"reference":0.,"initial_v26b":1.,"progress_direct":1.}
        if split=="train":arms.update({"blend15":.15,"blend35":.35})
        else:arms["selected_blend"]=rep["selected_alpha"]
        rows={}
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for arm,alpha in arms.items():
                tasks=[(cache,ref,s,(i%4)<2,arm,alpha,a.model) for i,s in enumerate(seeds)];q=list(pool.map(evaluate,tasks))
                rows[arm]={"trials":q,"summary":v.metrics(q)};print(split,arm,rows[arm]["summary"],flush=True)
        rep[split]=rows
        if split=="train":
            # Risk-aware selection on train only, never use heldout. Prefer
            # strict success, then lower risks, then original and flat progress.
            k=max(("blend15","blend35"),key=lambda k:(rows[k]["summary"]["all"]["success"],-rows[k]["summary"]["all"]["risk"],rows[k]["summary"]["original"]["mean_progress_m"],rows[k]["summary"]["all"]["mean_progress_m"]))
            rep["selected_alpha"]=arms[k];rep["selected_train_arm"]=k
        else:rep[split+"_gate"]=all(v.gate(rows["selected_blend"]["summary"],rows[k]["summary"]) for k in ("reference","initial_v26b","progress_direct"))
        # Save per split to avoid oversized blob and preserve exact outcomes.
        (a.output/f"{split}.json.xz").write_bytes(lzma.compress(json.dumps({"config":C,"split":split,"selected_alpha":rep["selected_alpha"],"arms":rows,"gate":rep.get(split+"_gate",False)}).encode()))
    (a.output/"selected.json").write_text(json.dumps({"alpha":rep["selected_alpha"],"train_arm":rep["selected_train_arm"],"validation_gate":rep["validation_gate"],"test_gate":rep["test_gate"],"model":"v29 progress_aware checkpoint","scope":"fixed blend diagnostic only, no separately trained residual"},indent=2)+"\n")
if __name__=="__main__":main()
