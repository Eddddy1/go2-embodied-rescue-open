# SPDX-License-Identifier: Apache-2.0
"""On-demand deterministic regeneration of native teacher action labels; no dataset shipped."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_getup_student_v06 import C,collect,load
from training_public.terrain_getup_frnet_transfer_v06 import extract,load as load_teacher,SHA
def hasharray(a):
    a=np.ascontiguousarray(a);return {"shape":list(a.shape),"dtype":str(a.dtype),"sha256":hashlib.sha256(a.tobytes()).hexdigest()}
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--temporary-npz",type=Path,required=True);p.add_argument("--bc",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--save-arrays",action="store_true");a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);cache=ensure_assets(a.cache);extract(a.checkpoint,a.temporary_npz);teacher=load_teacher(a.temporary_npz);bc=load(a.bc)
    receipts={"scope":"regenerated after original fit; original array hashes not captured; no equivalence claimed beyond per-episode receipts","teacher_sha256":SHA,"groups":{}}
    for name,seeds,behavior in (("bc",C["train"],teacher),("dagger",C["dagger"],bc)):
        x,y,rows=collect(cache,seeds,teacher,behavior)
        receipts["groups"][name]={"seeds":seeds,"labels":len(y),"observations":hasharray(x),"teacher_actions":hasharray(y),"trials":rows}
        if a.save_arrays:np.savez_compressed(a.output/(name+".npz"),observations=x,teacher_actions=y)
        print(name,receipts["groups"][name]["observations"],receipts["groups"][name]["teacher_actions"],flush=True)
    (a.output/"receipts.json").write_text(json.dumps(receipts,indent=2)+"\n")
if __name__=="__main__":main()
