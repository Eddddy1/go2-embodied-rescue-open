# SPDX-License-Identifier: Apache-2.0
"""Follow-up after baseline; select on train/calibration, report only fresh test."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from sim.v12.support_perception import SupportPerception
from training_public.support_v01 import generate,load,measure

NEW_SEEDS=[410,411,412,413]
OPTIONS=[(1.35,1.25,100),(2.5,1.8,100),(4.,2.,100)]

def probs(model,x,r):
    with torch.no_grad():return torch.cat([model(a,b).reshape(-1,3,3).softmax(-1) for a,b in zip(x.split(128),r.split(128))]).numpy()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["generate","fit","test"])
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--fresh",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache",type=Path)
    a=parser.parse_args();torch.set_num_threads(2)
    if a.mode=="generate":
        generate(a.fresh,a.cache,{"scene_seeds":{"test":NEW_SEEDS},"frames_per_scene":144});return
    if a.mode=="fit":
        a.output.mkdir(parents=True,exist_ok=False)
        x,r,y,_=load(a.data/"train.npz");cx,cr,cy,cs=load(a.data/"calibration.npz");cy=cy.numpy()
        # Mirror across the robot local sagittal plane for training only.
        xr=x.clone();ray_idx=torch.tensor([(-j)%72 for j in range(72)])
        xr[:,45:117]=x[:,45:117][:,ray_idx];xr[:,117:189]=x[:,117:189][:,ray_idx];xr[:,4]*=-1
        x=torch.cat((x,xr));r=torch.cat((r,r.flip(-1)));y=torch.cat((y,y.flip(-1)))
        candidates=[];best=None
        for no,(w0,w2,epochs) in enumerate(OPTIONS):
            seed=43+no;torch.manual_seed(seed);rng=np.random.default_rng(seed);model=SupportPerception()
            opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.00025)
            weight=torch.tensor([w0,1.,w2]);curve=[]
            for ep in range(epochs):
                model.train();losses=[]
                for idx in np.array_split(rng.permutation(len(y)),max(1,len(y)//96)):
                    b=r[idx];gain=torch.rand(len(idx),1,1,1)*.3+.85;bias=torch.rand(len(idx),1,1,1)*.06-.03
                    loss=torch.nn.functional.cross_entropy(model(x[idx],(b*gain+bias).clamp(0,1)).reshape(-1,3),y[idx].flatten(),weight=weight)
                    opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
                curve.append(float(np.mean(losses)))
                if ep in (40,70):opt.param_groups[0]["lr"]*=.5
            model.eval();p=probs(model,cx,cr)
            options=[measure(cy,p,t) for t in np.r_[np.arange(.50,1.,.0025),.999,.9999,1.01]]
            valid=[q for q in options if max(q["unsafe_false_supported_rate"],q["unknown_false_supported_rate"])<=.025]
            choice=max(valid,key=lambda q:(q["supported_recall"],-q["threshold"]))
            record={"seed":seed,"unsafe_weight":w0,"unknown_weight":w2,"epochs":epochs,"curve":curve,"calibration":choice}
            candidates.append(record);print(record["seed"],choice,flush=True)
            if best is None or choice["supported_recall"]>best["calibration"]["supported_recall"]:
                best=record
                np.savez_compressed(a.output/"support_v01_candidate_weights.npz",**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
        (a.output/"selected.json").write_text(json.dumps({"selection":"calibration only","selected":best,"candidates":candidates},indent=2)+"\n")
    else:
        from training_public.support_v01_inference import load_support
        result=json.loads((a.output/"selected.json").read_text())
        model=load_support(a.output/"support_v01_candidate_weights.npz")
        x,r,y,s=load(a.fresh/"test.npz");y=y.numpy();p=probs(model,x,r)
        t=result["selected"]["calibration"]["threshold"]
        result.update({"fresh_scene_seeds":NEW_SEEDS,"fresh_manifest":json.loads((a.fresh/"manifest.json").read_text()),
            "fresh_test":measure(y,p,t),"fresh_test_raw":measure(y,p,None),
            "fresh_test_by_scene":{str(k):measure(y[s==k],p[s==k],t) for k in np.unique(s)},
            "dataset_sha256":hashlib.sha256((a.fresh/"test.npz").read_bytes()).hexdigest(),
            "weights_sha256":hashlib.sha256((a.output/"support_v01_candidate_weights.npz").read_bytes()).hexdigest()})
        (a.output/"support_v01_candidate_results.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result["fresh_test"],flush=True)
if __name__=="__main__":main()
