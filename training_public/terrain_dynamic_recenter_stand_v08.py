# SPDX-License-Identifier: Apache-2.0
"""Separate refined post-recenter standing handoff; fresh validation/test cohorts."""
import argparse,json
from pathlib import Path
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import policy_session
from training_public import terrain_dynamic_fall_v07 as d7
from training_public.terrain_dynamic_recenter_v08 import evaluate
from training_public.terrain_dynamic_residual_v08 import gate
from training_public.terrain_getup_student_v06 import load
VAL=list(range(81140,81152));TEST=list(range(81160,81180))
GRID=[{"goal":goal,"speed":.55,"trigger":.57,"latest_start":100,"latest_stop":stop,"finish_direct":True} for goal in (.43,.50) for stop in (120,140)]
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["select","generate_validation","validate","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--fresh",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache)
    prior=load(ROOT/"models/terrain_getup_student_v06.npz");gait=policy_session(cache)
    if a.mode=="select":
        base=evaluate(cache,a.data,"v08_train",prior,gait,None);runs=[]
        for param in GRID:
            r=evaluate(cache,a.data,"v08_train",prior,gait,param);runs.append({"params":param,"result":r,"gate":gate(r,base)});print(param,r["summary"],"gate",gate(r,base),flush=True)
        good=[q for q in runs if q["gate"]];chosen=max(good or runs,key=lambda q:(q["result"]["summary"]["all"]["success"],min(q["result"]["summary"][k]["success"] for k in ("left","right")),-q["result"]["summary"]["all"]["mean_displacement_m"]))
        a.output.mkdir(parents=True,exist_ok=False);(a.output/"selected.json").write_text(json.dumps({"scope":"separate train-only refinement uses ramped native default standing PD after recenter, no reset; new distinct validation/test","grid":GRID,"train_base":base,"train_candidates":runs,"selected":chosen["params"],"train_gate_passed":bool(good)},indent=2)+"\n")
    elif a.mode.startswith("generate"):
        group="v08_stand_val" if a.mode=="generate_validation" else "v08_stand_test"
        d7.C[group]=VAL if group.endswith("val") else TEST;d7.generate(cache,a.fresh,(group,))
    else:
        r=json.loads((a.output/"selected.json").read_text());group="v08_stand_val" if a.mode=="validate" else "v08_stand_test"
        base=evaluate(cache,a.fresh,group,prior,gait,None);cand=evaluate(cache,a.fresh,group,prior,gait,r["selected"])
        r[a.mode]={"base":base,"candidate":cand,"gate":gate(cand,base)}
        print(a.mode,base["summary"],cand["summary"],"gate",gate(cand,base),flush=True)
        if a.mode=="test":r["promotion_eligible"]=r["validate"]["gate"] and r["test"]["gate"]
        (a.output/"selected.json").write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":main()
