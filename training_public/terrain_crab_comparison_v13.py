# SPDX-License-Identifier: Apache-2.0
"""Independent post-diagnostic comparison: simple crab vs v12 strict prefix.
Both physical continuous normal-origin first gap; no geo relaxation.
"""
import argparse,json,gzip
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_crab_entry_v13 as crab
from training_public import terrain_origin_gap_v13 as origin
from training_public import terrain_continuous_route_v12 as old
SPLITS={"validation":list(range(14300,14306)),"test":list(range(14320,14328))}
def s(rows):
    return {"n":len(rows),"success":sum(r["success"] for r in rows),"contacts":sum(r["status"]=="CONTACT" for r in rows),
            "falls":sum(r["status"]=="FALL" for r in rows),"exits":sum(r["status"]=="BODY_CLEARANCE_EXIT" for r in rows),
            "mean_final_x":float(np.mean([r["final_xy"][0] for r in rows])),
            "statuses":{k:sum(r["status"]==k for r in rows) for k in sorted({r["status"] for r in rows})}}
def run(cache,ref,out):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);ref=fetch_reference(ref)
    with np.load(ROOT/"models/terrain_motion_model_v11.npz",allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    base=json.loads(old.CONFIG.read_text())["candidates"][0]
    r={"scope":"post-diagnostic analytic crab hypothesis fixed before fresh independent cohorts; v12 strict first obstacle prefix against simple sideways approach; both original scene, normal reset, no push; not full route","seeds":SPLITS}
    for split,seeds in SPLITS.items():
        q={}
        for arm in ("v12","crab"):
            rows=[origin.trial((cache,ref,seed,"v12",base,w)) if arm=="v12" else crab.worker((cache,ref,seed,"analytic",w)) for seed in seeds]
            q[arm]={"summary":s(rows),"trials":rows};print(split,arm,q[arm]["summary"],flush=True)
        r[split]=q;a=q["crab"]["summary"];b=q["v12"]["summary"]
        r[split+"_gate"]=a["success"]>b["success"] and all(a[k]<=b[k] for k in ("contacts","falls","exits"))
        with gzip.open(out/"report.json.gz","wt") as f:json.dump(r,f)
    r["isolated_first_gap_gate"]=r["validation_gate"] and r["test_gate"];r["route_promotion"]=False
    with gzip.open(out/"report.json.gz","wt") as f:json.dump(r,f)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.output)
