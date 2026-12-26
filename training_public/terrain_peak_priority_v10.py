# SPDX-License-Identifier: Apache-2.0
"""Separate peak-priority CEM diagnostic, no test-derived tuning."""
import argparse,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public import terrain_dynamic_fall_v07 as d7
from training_public import terrain_peak_phase_v10 as p
from training_public.terrain_peak_recovery_v09 import states,gate
SEEDS={"validation":list(range(101040,101048)),"test":list(range(101060,101072))}
def score(r,b):
    s=r["summary"];base=b["summary"]
    regress=sum(max(0,base[k]["peak_success"]-s[k]["peak_success"]) for k in ("left","right","flat","strip"))
    # Peak first: number of strict successes, fewer actual cap breaches,
    # then smaller peak excursion. Terminal success last.
    return (-regress,s["all"]["peak_success"],-s["all"]["peak_breaches"],-s["all"]["mean_peak_m"],s["all"]["terminal_success"])
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--primary",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=ap.parse_args()
    cache=ensure_assets(a.cache);a.output.mkdir(parents=True,exist_ok=False)
    old=json.loads((a.primary/"search.json").read_text());rows=p.train_rows();p.init(cache,rows);base=p.evaluate(rows,arm="v06")
    candidates=[(np.array(x),q) for h in old for x,q in zip(h["parameters"],h["trials"])]
    best,br=max(candidates+[(p.ZERO,base)],key=lambda q:score(q[1],base))
    rng=np.random.default_rng(101001);mu=best.copy();sigma=(p.HI-p.LO)*.16;history=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context("spawn"),initializer=p.init,initargs=(cache,rows)) as pool:
        for gen in range(2):
            pop=[best.copy()]
            if gen==0:
                v=best.copy();v[12]=-.15;pop.append(v)
            while len(pop)<8:pop.append(np.clip(mu+rng.normal(size=14)*sigma,p.LO,p.HI))
            res=list(pool.map(p.worker,pop))
            for x,r in zip(pop,res):
                if score(r,base)>score(br,base):best=x.copy();br=r
            idx=sorted(range(len(pop)),key=lambda i:score(res[i],base),reverse=True)[:3];elite=np.stack([pop[i] for i in idx])
            mu=.2*mu+.8*elite.mean(0);sigma=np.maximum(.05*(p.HI-p.LO),.25*sigma+.75*elite.std(0))
            history.append({"generation":gen,"parameters":[x.tolist() for x in pop],"trials":res,"best":best.tolist(),"best_summary":br["summary"]})
            print("priority_gen",gen,br["summary"],flush=True)
    np.savez_compressed(a.output/"terrain_peak_priority_v10.npz",params=best)
    rep={"scope":"separate pre-test peak-priority followup using same train banks only; no prior heldout results read, independently new val/test","seeds":SEEDS,"candidate_params":best.tolist(),"train_base":base,"search":history,"selected":"v06","gates":{},"actual_control_steps":sum(t.get("steps",0) for h in history for r in h["trials"] for t in r["trials"]),"actual_physics_steps":sum(t.get("physics_steps",0) for h in history for r in h["trials"] for t in r["trials"])}
    for split in ("validation","test"):
        name="v10_priority_"+split;d7.C[name]=SEEDS[split];d7.generate(cache,a.output/"data",(name,));cases,man=states(a.output/"data",name)
        arms={k:p.evaluate(cases,best if k=="candidate" else None,k) for k in ("direct","v06","v08_recenter","candidate")}
        passed=gate(arms["candidate"],arms["v06"]) and gate(arms["candidate"],arms["v08_recenter"])
        rep[split]={"manifest":man,"arms":arms};rep["gates"][split]=bool(passed)
        if split=="test" and all(rep["gates"].values()):rep["selected"]="candidate"
        (a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
        print(split,{k:v["summary"] for k,v in arms.items()},"gate",passed,flush=True)
if __name__=="__main__":main()
