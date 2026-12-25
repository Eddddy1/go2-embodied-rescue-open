# SPDX-License-Identifier: Apache-2.0
"""Fit original sensor GRU with expanded public native teacher collection.

Separate offline BC checkpoint, not the goal-conditioned closed-loop hybrid.
The supplied project-owned support CNN contributes a frozen image encoder.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from sim.v12.support_perception import SupportPerception
from sim.v12.navigation_gru import FrozenNavFeatures,NavSequence
from sim.v12.train_navigation_gru import read_episode,validation

def strict_load(path,model):
    with np.load(path,allow_pickle=False) as d:
        exp=model.state_dict()
        if set(exp)!=set(d.files):raise ValueError("unexpected NPZ keys")
        state={}
        for name,ref in exp.items():
            value=d[name]
            if tuple(value.shape)!=tuple(ref.shape) or value.dtype!=ref.numpy().dtype or not np.isfinite(value).all():
                raise ValueError("invalid checkpoint array "+name)
            state[name]=torch.from_numpy(value.copy())
        model.load_state_dict(state)
    return model.eval()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--support",type=Path,required=True)
    p.add_argument("--motion",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--updates",type=int,default=400)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    manifest=json.loads((a.data/"dataset_manifest.json").read_text())
    train=[r for r in manifest["episodes"] if r["split"]=="train" and r["accepted_for_navigation"]]
    hold=[r for r in manifest["episodes"] if r["split"]=="validation" and r["accepted_for_navigation"]]
    rejected=[r for r in manifest["episodes"] if not r["accepted_for_navigation"]]
    if len(hold)<2:raise ValueError("need separate validation and test success trajectories; retain rejected manifest")
    def path(r):return a.data/r["split"]/f'{r["scene"]}_s{r["seed"]}.json'
    # Authorized project-generated arrays are converted locally for the archived trainer.
    support=strict_load(a.support,SupportPerception())
    enc=a.output/"support_encoder_local.pt";torch.save({"model":support.state_dict()},enc)
    args=[sys.executable,"-m","sim.v12.train_navigation_gru"]
    for r in train:args+=["--report",str(path(r))]
    args+=["--validation-report",str(path(hold[0])),"--encoder",str(enc),"--motion-model",str(a.motion),"--output",str(a.output/"fit"),"--updates",str(a.updates)]
    subprocess.run(args,check=True)
    saved=torch.load(a.output/"fit/best.pt",map_location="cpu",weights_only=True);model=NavSequence();model.load_state_dict(saved["model"]);model.eval()
    np.savez_compressed(a.output/"native_gru_v01.npz",**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    encoder=FrozenNavFeatures(enc).eval();held=[]
    for r in hold[1:]:
        e=read_episode(path(r),encoder,augment=False)[0]
        held.append({"scene":r["scene"],"seed":r["seed"],**validation(model,e)})
    curve=[{"update":x["update"],"training_loss":x["loss"],"validation":x["validation"]} for x in [json.loads(l) for l in (a.output/"fit/metrics.jsonl").read_text().splitlines()]]
    report={"scope":"offline original sensor GRU with newly collected public native teacher data; no learner closed-loop claim",
            "dataset":manifest,"train_accepted":len(train),"model_selection":hold[0],"rejected":rejected,
            "test_heldout_success_trajectory":held,"training_updates":a.updates,"history":curve}
    (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"train":len(train),"heldout_test":held}))
if __name__=="__main__":main()
