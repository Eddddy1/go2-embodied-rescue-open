# SPDX-License-Identifier: Apache-2.0
"""Independent direct-heading walk/stop diagnostic, no turn prerequisite."""
import argparse,json
from pathlib import Path
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_primitives_v11 import Primitive
SEEDS={"fixed":[11501,11502,11503],"irregular":[11511,11512,11513]}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache)
    selected=json.loads((ROOT/"training_runs/terrain_primitives_v11/report.json").read_text())["selected"] if (ROOT/"training_runs/terrain_primitives_v11/report.json").is_file() else json.loads((ROOT/"evidence/terrain_primitives_v11.json").read_text())["selected"]
    a.output.mkdir(parents=True,exist_ok=False);rep={"scope":"fresh independent direct straight/brake diagnostic without turn; fixed selected previous params","seeds":SEEDS,"params":selected,"arms":{}}
    for brake in ("zero_gait","stand"):
        rows=[]
        for m in SEEDS:
            for seed in SEEDS[m]:
                e=Primitive(cache,m,path);e.reset(seed=seed)
                straight=e.straight(e.yaw(),.55,selected,1.2);stop=e.brake(selected,1.2,brake) if straight["status"]=="SUCCESS" else None
                rows.append({"terrain":m,"seed":seed,"straight":straight,"brake":stop,"success":bool(stop and stop["status"]=="SUCCESS"),"elapsed_s":float(e.data.time)})
        rep["arms"][brake]=rows;print(brake,"straight",sum(r["straight"]["status"]=="SUCCESS" for r in rows),"brake",sum(r["success"] for r in rows),flush=True)
    assert all(a["straight"]==b["straight"] for a,b in zip(*rep["arms"].values()))
    (a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":main()
