# SPDX-License-Identifier: Apache-2.0
"""Independent second paired route cohort with frozen recovery actors."""
import argparse,csv,json
from pathlib import Path
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_route_recovery_v07 import trial,summary,CONFIG

COMPARE=Path(__file__).with_name("terrain_route_compare_v07.json")
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--dynamic-checkpoint",type=Path)
    a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache)
    c=json.loads(CONFIG.read_text());d=json.loads(COMPARE.read_text());a.output.mkdir(parents=True,exist_ok=False)
    old=load(ROOT/"models/terrain_getup_student_v06.npz")
    arms=[("no_recovery",False,old),("v06_student",True,old)]
    if a.dynamic_checkpoint:arms.append(("v07_dynamic_student",True,load(a.dynamic_checkpoint)))
    rep={"scope":"independent second same-course dynamic push cohort, fixed controller and perturbation, no test selection","route_config":c,"cohort":d,"arms":{}}
    for arm,on,actor in arms:
        rows=[trial(cache,path,actor,c,m,s,on,d["push"],True) for m in ("fixed","irregular") for s in d["seeds"][m]]
        rep["arms"][arm]={"summary":summary(rows),"trials":rows};print(arm,summary(rows),flush=True)
        (a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
    for arm in rep["arms"]:
        if arm=="no_recovery":continue
        for x,y in zip(rep["arms"]["no_recovery"]["trials"],rep["arms"][arm]["trials"]):
            assert x["events"]==y["events"][:len(x["events"])]
    with (a.output/"traces.csv").open("w") as f:
        fields=["arm","terrain","seed","step","time_s","state","x","y","z","up","nonfoot_N","loaded_feet","waypoint"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for arm,rec in rep["arms"].items():
            for r in rec["trials"]:w.writerows({"arm":arm,"terrain":r["terrain"],"seed":r["seed"],**x} for x in r.pop("trace"))
    (a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":main()
