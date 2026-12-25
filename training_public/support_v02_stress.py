# SPDX-License-Identifier: Apache-2.0
"""Independent stress scenes after model/threshold freeze, no refitting."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from training_public.support_v02 import generate,metrics
from training_public.support_v02_inference import load_support,classify
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--models",type=Path,default=ROOT/"models");p.add_argument("--evidence",type=Path,default=ROOT/"evidence/support_v02_results.json")
    a=p.parse_args();torch.set_num_threads(2)
    cfg=json.loads((ROOT/"training_public/support_v02.json").read_text())
    cfg.update({"scene_seeds":{"stress":[810,811,812,813,814,815]},"range_noise_std_m":.012,"depth_dropout_probability":.15,"sensor_height_jitter_m":.055})
    generate(a.data,cfg)
    frozen=json.loads(a.evidence.read_text());z=np.load(a.data/"stress.npz",allow_pickle=False)
    result={"scope":"new scenes + stronger independent ray dropout/noise and mount-height jitter, frozen weights and thresholds, no refitting","config":cfg,"manifest":json.loads((a.data/"manifest.json").read_text()),"models":{}}
    for name in ("lidar","depth"):
        model=load_support(a.models/f"support_v02_{name}_weights.npz",name)
        t=frozen["models"][name]["calibration"]["threshold"]
        _,p=classify(model,z["depth"],z["lidar"],z["reference"],t,name);p=p.numpy()
        y=z["label"];s=z["scene"]
        result["models"][name]={"test":metrics(y,p,t),"test_raw":metrics(y,p,None),"per_scene":{str(k):metrics(y[s==k],p[s==k],t) for k in np.unique(s)}}
        print(name,result["models"][name]["test"],flush=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
