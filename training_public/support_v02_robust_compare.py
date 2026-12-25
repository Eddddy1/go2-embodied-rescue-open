# SPDX-License-Identifier: Apache-2.0
"""Evaluate frozen earlier v0.2 checkpoint on the exact fresh robust-candidate test data; no fitting."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from training_public.support_v02 import metrics
from training_public.support_v02_inference import load_support,classify
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument("--extra",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);r=json.loads((ROOT/"evidence/support_v02_results.json").read_text())
    model=load_support(ROOT/"models/support_v02_depth_weights.npz")
    threshold=r["models"]["depth"]["calibration"]["threshold"]
    out={"scope":"same fresh nominal/stress layouts as robust candidate; frozen earlier depth model; no calibration or fit","threshold":threshold,"tests":{}}
    for label in ("fresh_nominal","fresh_stress"):
        with np.load(a.extra/label/(label+".npz"),allow_pickle=False) as z:
            _,p=classify(model,z["depth"],z["lidar"],z["reference"],threshold);p=p.numpy();y=z["label"];s=z["scene"]
            out["tests"][label]={"metrics":metrics(y,p,threshold),"by_scene":{str(k):metrics(y[s==k],p[s==k],threshold) for k in np.unique(s)}}
            print(label,out["tests"][label]["metrics"],flush=True)
    a.output.write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
