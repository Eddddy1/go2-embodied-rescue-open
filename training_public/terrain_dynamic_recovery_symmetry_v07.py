# SPDX-License-Identifier: Apache-2.0
"""Diagnostic sagittal reflection of frozen recovery actors, selected on validation only."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_dynamic_fall_v07 import C,eval_group,generate,receipt
from training_public.terrain_getup_frnet_transfer_v06 import extract,load as teacher_load
from training_public.terrain_getup_student_v06 import load as student_load
from training_public.terrain_getup_v05 import MIRROR,SIGN

def mirror_obs(x):
    y=x.clone();y[...,0]*=-1;y[...,2]*=-1;y[...,4]*=-1;y[...,7:9]*=-1
    for i in (9,21,33):y[...,i:i+12]=x[...,i:i+12][...,MIRROR]*torch.as_tensor(SIGN,dtype=x.dtype)
    return y
class Reflect(torch.nn.Module):
    def __init__(self,base):super().__init__();self.base=base
    def forward(self,x):return self.base(mirror_obs(x))[...,MIRROR]*torch.as_tensor(SIGN,dtype=x.dtype)
class Conditional(torch.nn.Module):
    # Stateless measured-gravity rule. No world push direction/seed input.
    def __init__(self,base,mode):super().__init__();self.base=base;self.ref=Reflect(base);self.mode=mode
    def forward(self,x):
        mask=(x[...,4]>0) if self.mode=="positive" else (x[...,4]<0)
        return torch.where(mask[...,None],self.ref(x),self.base(x))
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["select","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--new-data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--temporary-npz",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);cache=ensure_assets(a.cache);extract(a.checkpoint,a.temporary_npz);teacher=teacher_load(a.temporary_npz);student=student_load(ROOT/"models/terrain_getup_student_v06.npz")
    arms={"teacher":teacher,"v06":student,"teacher_mirror":Reflect(teacher),"v06_mirror":Reflect(student),"v06_gpos":Conditional(student,"positive"),"v06_gneg":Conditional(student,"negative")}
    if a.mode=="select":
        vals={}
        for name,actor in arms.items():
            r,_,_=eval_group(cache,a.data,"validation",actor);vals[name]=r;print(name,r["summary"],flush=True)
        selected=max(vals,key=lambda k:(vals[k]["summary"]["all"]["success"],min(vals[k]["summary"][s]["success"] for s in ("left","right"))))
        a.output.mkdir(parents=True,exist_ok=False);(a.output/"selected.json").write_text(json.dumps({"scope":"diagnostic fixed sagittal reflection, validation-only selection; no training and no old test access","validation":vals,"selected":selected},indent=2)+"\n")
    elif a.mode=="generate_test":
        C["symmetry_test"]=list(range(70960,70980));generate(cache,a.new_data,("symmetry_test",))
    else:
        r=json.loads((a.output/"selected.json").read_text());r["test"]={}
        for name in ("v06","teacher",r["selected"]):
            if name in r["test"]:continue
            q,_,_=eval_group(cache,a.new_data,"symmetry_test",arms[name]);r["test"][name]=q;print("test",name,q["summary"],flush=True)
        (a.output/"report.json").write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":main()
