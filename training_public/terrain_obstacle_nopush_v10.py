# SPDX-License-Identifier: Apache-2.0
"""Fresh paired no-push diagnostic on unchanged original physical obstacle layout."""
import argparse,json
from pathlib import Path
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_getup_student_v06 import load as load_student
from training_public import terrain_obstacle_route_v09 as v9
from training_public.terrain_obstacle_route_v10 import evaluate,gate
SEEDS={"fixed":[10801,10802,10803],"irregular":[10811,10812,10813]}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache)
    actor=load_student(ROOT/"models/terrain_getup_student_v06.npz")
    c=json.loads(v9.BASE_CONFIG.read_text());c.update(waypoints=[[.60,0.],[2.,0.],[3.65,0.]],max_steps=1700)
    params=json.loads(v9.RP_CONFIG.read_text())["candidates"][1]
    tuning=json.loads((ROOT/"evidence/terrain_obstacle_route_v10.json").read_text())["selected"]
    assert tuning=={"speed":.36}
    a.output.mkdir(parents=True,exist_ok=False)
    rep={"scope":"independent no-push diagnostic; unchanged original tall obstacle geometry and previously selected parameters; no tuning/promotion","seeds":SEEDS,"wrench":[0,0,0],"tuning":tuning,"boxes":v9.BOXES,"arms":{}}
    old=v9.PUSH;v9.PUSH=(0.,0.,0)
    try:
        for arm in ("v09_known_map","v10_known_map"):
            rep["arms"][arm]=evaluate(cache,path,actor,c,params,SEEDS,arm,tuning)
            assert all(r["push_control_updates"]==0 for r in rep["arms"][arm]["trials"])
            print(arm,rep["arms"][arm]["summary"],flush=True)
    finally:v9.PUSH=old
    rep["gate"]=gate(rep["arms"]["v10_known_map"],rep["arms"]["v09_known_map"])
    (a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":main()
