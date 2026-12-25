# SPDX-License-Identifier: Apache-2.0
"""Single robust feature/regularization candidate with disjoint nominal/stress calibration and fresh tests."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from training_public.support_v02 import generate,features,metrics,T,S
ROOT=Path(__file__).resolve().parents[1]
GROUPS={"aug_train":list(range(1110,1118)),"aug_cal":list(range(1210,1214)),"fresh_nominal":list(range(910,916)),"fresh_stress":list(range(1010,1016))}
DIMS=97+3*len(T)
CFG={"seed":202,"epochs":65,"check_every":5,"dropout":.12,"weight_decay":.004,"class_weights":[2.4,1.,1.5],"max_false_support":.025}

def data_config(group):
    cfg=json.loads((ROOT/"training_public/support_v02.json").read_text())
    cfg["scene_seeds"]={group:GROUPS[group]}
    if group!="fresh_nominal":
        cfg.update({"range_noise_std_m":.012,"depth_dropout_probability":.15,"sensor_height_jitter_m":.055})
    return cfg

def robust_features(depth,lidar,reference):
    # Drop 324 raw height/mask channels to reduce memorization; retain the
    # independently measured summary statistics and augment with robust fractions.
    summary=features(depth,lidar,reference,"depth")[:,:,2*len(T)*len(S):]
    z=depth[...,0];valid=depth[...,1];den=valid.sum(-1).clip(1)
    row_hi=((z>.06)*valid).sum(-1)/den
    row_lo=((z<-.08)*valid).sum(-1)/den
    row_mean=(np.clip(z,-.25,.25)*valid).sum(-1)/den
    return np.concatenate([summary,row_hi,row_lo,row_mean],axis=-1).astype(np.float32)

def load(path):
    with np.load(path,allow_pickle=False) as z:
        return robust_features(z["depth"],z["lidar"],z["reference"]),z["label"],z["scene"]

def network():
    return torch.nn.Sequential(torch.nn.Linear(DIMS,64),torch.nn.ReLU(),torch.nn.Dropout(CFG["dropout"]),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Dropout(CFG["dropout"]),torch.nn.Linear(32,3))

def probabilities(model,x,mean,std):
    model.eval()
    with torch.no_grad():
        xt=(torch.from_numpy(x.reshape(-1,DIMS))-mean)/std
        return model(xt).softmax(-1).numpy().reshape(*x.shape[:-1],3)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def fit(base,extra,out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(CFG["seed"]);rng=np.random.default_rng(CFG["seed"])
    x,y,_=load(base/"train.npz");ax,ay,_=load(extra/"aug_train/aug_train.npz")
    x=np.concatenate([x,ax]);y=np.concatenate([y,ay])
    trainx=torch.from_numpy(x.reshape(-1,DIMS));trainy=torch.from_numpy(y.ravel())
    mean=trainx.mean(0);std=trainx.std(0).clamp_min(.025);trainx=(trainx-mean)/std
    c1,y1,_=load(base/"calibration.npz");c2,y2,_=load(extra/"aug_cal/aug_cal.npz")
    cals=[(c1,y1),(c2,y2)]
    model=network();opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=CFG["weight_decay"])
    weights=torch.tensor(CFG["class_weights"]);curve=[];best=None;best_summary=None
    grid=np.r_[np.arange(.5,1.,.0025),.999,.9999,1.01]
    for ep in range(CFG["epochs"]):
        model.train();losses=[]
        for idx in np.array_split(rng.permutation(len(trainy)),max(1,len(trainy)//160)):
            loss=torch.nn.functional.cross_entropy(model(trainx[idx]),trainy[idx],weight=weights)
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
        if ep in (30,48):opt.param_groups[0]["lr"]*=.5
        entry={"epoch":ep+1,"train_loss":float(np.mean(losses))}
        if (ep+1)%CFG["check_every"]==0:
            ps=[probabilities(model,c,mean,std) for c,yc in cals]
            eligible=[];all_receipts=[]
            for t in grid:
                rr=[metrics(yc,p,float(t)) for (c,yc),p in zip(cals,ps)]
                if max(max(r["unsafe_false_supported_rate"],r["unknown_false_supported_rate"]) for r in rr)<=CFG["max_false_support"]:
                    score=min(r["supported_recall"] for r in rr)
                    eligible.append((score,float(np.mean([r["supported_recall"] for r in rr])),-float(t),rr))
            selected=max(eligible,key=lambda v:v[:3]);entry["calibration_nominal"],entry["calibration_augmented"]=selected[3]
            print("epoch",ep+1,"min_recall",selected[0],"threshold",-selected[2],flush=True)
            if best is None or selected[:3]>best:
                best=selected[:3];best_summary=entry.copy()
                np.savez_compressed(out/"support_v02_robust_weights.npz",mean=mean.numpy(),std=std.numpy(),**{k:v.detach().numpy() for k,v in model.state_dict().items()})
        curve.append(entry)
    report={"config":CFG,"groups":GROUPS,"feature_dim":DIMS,"selection":"min supported recall across nominal and noisy calibration, requiring both unsafe and unknown false-support <=2.5% on each; tie average recall then lower threshold","selected":best_summary,"curve":curve,
     "train_data":{"nominal_sha256":digest(base/"train.npz"),"augmented_manifest":json.loads((extra/"aug_train/manifest.json").read_text())},"calibration_data":{"nominal_sha256":digest(base/"calibration.npz"),"augmented_manifest":json.loads((extra/"aug_cal/manifest.json").read_text())},"weights_sha256":digest(out/"support_v02_robust_weights.npz")}
    (out/"selected.json").write_text(json.dumps(report,indent=2)+"\n")

def load_weights(path):
    model=network();sd=model.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(sd)|{"mean","std"}:raise ValueError("unexpected tensor keys")
        mean=z["mean"];std=z["std"]
        if mean.shape!=(DIMS,) or std.shape!=(DIMS,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):raise ValueError("invalid normalizer")
        for k,v in sd.items():
            a=z[k]
            if a.shape!=tuple(v.shape) or a.dtype!=v.numpy().dtype or not np.isfinite(a).all():raise ValueError("invalid tensor "+k)
            sd[k]=torch.from_numpy(a.copy())
        model.load_state_dict(sd)
    return model.eval(),torch.from_numpy(mean.copy()),torch.from_numpy(std.copy())

def evaluate(extra,out):
    torch.set_num_threads(2);res=json.loads((out/"selected.json").read_text())
    model,mean,std=load_weights(out/"support_v02_robust_weights.npz")
    threshold=res["selected"]["calibration_nominal"]["threshold"];res["test"]={}
    for name in ("fresh_nominal","fresh_stress"):
        x,y,s=load(extra/name/(name+".npz"));p=probabilities(model,x,mean,std)
        res["test"][name]={"manifest":json.loads((extra/name/"manifest.json").read_text()),"metrics":metrics(y,p,threshold),"raw":metrics(y,p,None),"by_scene":{str(k):metrics(y[s==k],p[s==k],threshold) for k in np.unique(s)}}
        print(name,res["test"][name]["metrics"],flush=True)
    (out/"support_v02_robust_results.json").write_text(json.dumps(res,indent=2)+"\n")

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate_fit","fit","generate_test","test"]);p.add_argument("--base",type=Path,required=True);p.add_argument("--extra",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.mode=="generate_fit":
        for group in ("aug_train","aug_cal"):generate(a.extra/group,data_config(group))
    elif a.mode=="fit":fit(a.base,a.extra,a.output)
    elif a.mode=="generate_test":
        for group in ("fresh_nominal","fresh_stress"):generate(a.extra/group,data_config(group))
    else:evaluate(a.extra,a.output)
if __name__=="__main__":main()
