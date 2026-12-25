# SPDX-License-Identifier: Apache-2.0
"""Procedural MuJoCo support sensing: calibrated near-ground depth fan, training and fresh scene holdout."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"training_public/support_v02.json"
OFFSETS=np.array([-.48,0.,.48])
T=np.linspace(.23,.93,18);S=np.linspace(-.18,.18,9)
TT,SS=np.meshgrid(T,S,indexing="ij")
LABEL_T,LABEL_S=np.meshgrid(np.linspace(.25,.90,26),np.linspace(-.16,.16,13),indexing="ij")
LABELS=["unsafe","supported","unknown"]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def scene_spec(seed):
    rng=np.random.default_rng(seed);half=rng.uniform(2.05,2.65,2)
    hole=np.r_[rng.uniform(-.75,.75,2),rng.uniform(.15,.35,2)]
    blocks=[]
    for i in range(12):
        c=rng.uniform(-half+.27,half-.27); h=rng.uniform(.055,.27,2)
        z=rng.uniform(.075,.23) if i%2==0 else rng.uniform(.35,.65)
        if np.all(np.abs(c-hole[:2])<=h+hole[2:]+.10):continue
        blocks.append((*c,*h,z))
    return rng,half,hole,blocks

def labels(pos,yaw,half,hole,blocks):
    out=[]
    for a in yaw+OFFSETS:
        x=pos[0]+LABEL_T*np.cos(a)-LABEL_S*np.sin(a)
        y=pos[1]+LABEL_T*np.sin(a)+LABEL_S*np.cos(a)
        unsafe=any(np.any((np.abs(x-cx)<=hx+.015)&(np.abs(y-cy)<=hy+.015)) for cx,cy,hx,hy,h in blocks)
        missing=np.any((np.abs(x)>half[0])|(np.abs(y)>half[1])|((np.abs(x-hole[0])<=hole[2])&(np.abs(y-hole[1])<=hole[3])))
        out.append(0 if unsafe else 2 if missing else 1)
    return np.array(out,np.int64)

def make_model(half,hole,blocks):
    import mujoco
    x,y=half;cx,cy,hx,hy=hole
    rects=[(-x,cx-hx,-y,y),(cx+hx,x,-y,y),(cx-hx,cx+hx,-y,cy-hy),(cx-hx,cx+hx,cy+hy,y)]
    geom=[]
    for i,(x0,x1,y0,y1) in enumerate(rects):
        geom.append(f'<geom name="platform_{i}" type="box" pos="{(x0+x1)/2} {(y0+y1)/2} -.1" size="{(x1-x0)/2} {(y1-y0)/2} .1"/>')
    for i,(cx,cy,hx,hy,h) in enumerate(blocks):
        geom.append(f'<geom name="rubble_{i}" type="box" pos="{cx} {cy} {h/2}" size="{hx} {hy} {h/2}"/>')
    # Virtual sensor rig: native geometric rays, no robot mesh or third-party policy.
    m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom name="lower_floor" type="plane" pos="0 0 -1" size="10 10 .1"/>'+''.join(geom)+'</worldbody></mujoco>')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d);return m,d

def sensor(m,d,pos,yaw,height,rng,cfg,corrupt=True):
    """Model features are ONLY ray returns in a virtual yaw-aligned sensor frame.
    Ground height estimated using one real downward ray under base. The world
    pose merely places the sensor in MuJoCo and is never returned to learning.
    """
    import mujoco
    gid=np.array([-1],np.int32);groups=np.array([1,0,0,0,0,0],np.uint8)
    R=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    p=np.r_[pos,height]
    def ray(origin,direction,maxrange):
        dist=mujoco.mj_ray(m,d,p+R@origin,R@direction,groups,True,-1,gid)
        if dist<0 or dist>maxrange:return maxrange,0
        if corrupt and rng.random()<cfg["depth_dropout_probability"]:return maxrange,0
        if corrupt:dist=max(0.,dist+rng.normal(0,cfg["range_noise_std_m"]))
        return dist,1
    # Reference sensor is directly below robot base and can fail; fallback
    # is nominal mount height, with reliability explicitly returned.
    ref,ok=ray(np.array([0.,0.,0.]),np.array([0.,0.,-1.]),1.5)
    if not ok:ref=.34
    ref=np.clip(ref,.24,.45)
    origin=np.array([.20,0.,.075])
    depth=np.zeros((3,len(T),len(S),2),np.float32)
    for k,a in enumerate(OFFSETS):
        x=TT*np.cos(a)-SS*np.sin(a);y=TT*np.sin(a)+SS*np.cos(a)
        target=np.stack((x,y,np.full_like(x,-ref)),axis=-1)
        vectors=target-origin
        vectors/=np.linalg.norm(vectors,axis=-1,keepdims=True)
        for i in range(len(T)):
            for j in range(len(S)):
                direction=vectors[i,j];dist,valid=ray(origin,direction,2.5)
                # Height relative to the sensed support plane; no use of
                # geometry names, texture, world coordinates or label oracle.
                z=origin[2]+direction[2]*dist+ref
                depth[k,i,j]=[np.clip(z,-.8,.6),valid]
    scan=np.zeros((72,2),np.float32)
    for j in range(72):
        a=2*np.pi*j/72
        dist,valid=ray(np.array([.24,0.,.02]),np.array([np.cos(a),np.sin(a),0.]),4.)
        scan[j]=[dist,valid]
    return depth,scan,np.array([ref,ok],np.float32)

def generate(out,cfg):
    import mujoco
    out.mkdir(parents=True,exist_ok=False);manifest={"scope":"native MuJoCo virtual-sensor static snapshots; no dynamics/real robot","mujoco":mujoco.__version__,"splits":{}}
    all_seeds=[s for split in cfg["scene_seeds"].values() for s in split]
    if len(set(all_seeds))!=len(all_seeds):raise ValueError("scene sets overlap")
    for split,seeds in cfg["scene_seeds"].items():
        frames=[];receipts=[]
        for seed in seeds:
            rng,half,hole,blocks=scene_spec(seed);m,d=make_model(half,hole,blocks)
            local=[];attempt=0
            while len(local)<cfg["frames_per_scene"]:
                attempt+=1
                if attempt>cfg["frames_per_scene"]*1000:raise RuntimeError("pose rejection exhausted")
                mode=len(local)%4
                if mode==0:
                    pos=rng.uniform(-half+.23,half-.23); yaw=rng.uniform(-np.pi,np.pi)
                elif mode==1:
                    b=blocks[rng.integers(len(blocks))]
                    a=rng.uniform(-np.pi,np.pi);pos=np.array(b[:2])+(rng.uniform(.36,1.05)+max(b[2:4]))*np.array([np.cos(a),np.sin(a)])
                    yaw=a+np.pi+rng.uniform(-.55,.55)
                elif mode==2:
                    k=rng.integers(2);sign=rng.choice([-1,1]);pos=rng.uniform(-half+.23,half-.23)
                    pos[k]=sign*(half[k]-rng.uniform(.26,.90));yaw=(0 if k==0 else np.pi/2)+(0 if sign==1 else np.pi)+rng.uniform(-.55,.55)
                else:
                    a=rng.uniform(-np.pi,np.pi);pos=hole[:2]+(rng.uniform(.35,.88)+max(hole[2:]))*np.array([np.cos(a),np.sin(a)])
                    yaw=a+np.pi+rng.uniform(-.55,.55)
                if np.any(np.abs(pos)>half-.22):continue
                if np.all(np.abs(pos-hole[:2])<hole[2:]+.23):continue
                if any(abs(pos[0]-x)<hx+.27 and abs(pos[1]-y)<hy+.27 for x,y,hx,hy,h in blocks):continue
                y=labels(pos,yaw,half,hole,blocks)
                target=[1,0,2,2][mode]
                if not np.any(y==target):continue
                height=.34+rng.uniform(-cfg["sensor_height_jitter_m"],cfg["sensor_height_jitter_m"])
                dep,scan,ref=sensor(m,d,pos,yaw,height,rng,cfg)
                local.append({"depth":dep,"lidar":scan,"reference":ref,"label":y,"scene":seed,"sampling_mode":mode})
            frames.extend(local);r={"seed":seed,"frames":len(local),"labels":np.bincount(np.concatenate([e["label"] for e in local]),minlength=3).tolist()}
            receipts.append(r);print(split,r,flush=True)
        path=out/(split+".npz");np.savez_compressed(path,**{k:np.stack([r[k] for r in frames]) for k in frames[0]})
        manifest["splits"][split]={"scene_receipts":receipts,"frames":len(frames),"sha256":sha(path),"labels":np.bincount(np.concatenate([r["label"] for r in frames]),minlength=3).tolist()}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

def features(depth,lidar,ref,method):
    """Feature contract shared by training and inference, strictly sensor-derived.
    Near-ground height stats and local horizontal lidar windows, no ground truth."""
    n=len(depth);parts=[]
    for k,a in enumerate(OFFSETS):
        j=int(round(a*72/(2*np.pi)));ids=(j+np.arange(-8,9))%72
        hor=lidar[:,ids,:].reshape(n,-1)
        if method=="lidar":f=np.c_[hor,ref]
        elif method=="depth":
            z=depth[:,k,:,:,0];v=depth[:,k,:,:,1]
            # Invalid readings replaced by sentinel; validity retained.
            p=np.where(v>0,z,0)
            hi=np.where(v>0,z,-.8).max(axis=(1,2));lo=np.where(v>0,z,.6).min(axis=(1,2))
            rowhi=np.where(v>0,z,-.8).max(axis=2);rowlo=np.where(v>0,z,.6).min(axis=2)
            rowvalid=v.mean(axis=2)
            stats=np.c_[hi,lo,v.mean(axis=(1,2)),(p>.035).mean(axis=(1,2)),(p>.065).mean(axis=(1,2)),(p<-.07).mean(axis=(1,2)),(p<-.14).mean(axis=(1,2))]
            f=np.c_[p.reshape(n,-1),v.reshape(n,-1),stats,rowhi,rowlo,rowvalid,hor,ref]
        else:raise ValueError(method)
        parts.append(f.astype(np.float32))
    return np.stack(parts,axis=1)

def make_model_network(d):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(d,96),torch.nn.ReLU(),torch.nn.Linear(96,48),torch.nn.ReLU(),torch.nn.Linear(48,3))

def load_data(path,method):
    with np.load(path,allow_pickle=False) as z:
        return features(z["depth"],z["lidar"],z["reference"],method),z["label"],z["scene"]

def metrics(y,p,threshold):
    raw=p.argmax(-1);safe=(raw==1) if threshold is None else p[...,1]>=threshold
    pred=np.where(safe,1,np.where(raw==0,0,2))
    mat=np.zeros((3,3),int);np.add.at(mat,(y.ravel(),pred.ravel()),1);tot=mat.sum(axis=1)
    return {"threshold":threshold,"confusion":mat.tolist(),"counts":tot.tolist(),"supported_recall":float(mat[1,1]/max(1,tot[1])),
    "supported_precision":float(mat[1,1]/max(1,mat[:,1].sum())),"unsafe_false_supported":int(mat[0,1]),"unknown_false_supported":int(mat[2,1]),
    "unsafe_false_supported_rate":float(mat[0,1]/max(1,tot[0])),"unknown_false_supported_rate":float(mat[2,1]/max(1,tot[2])),"accuracy":float(mat.trace()/mat.sum())}

def train(data,out,cfg):
    import torch
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=False)
    report={"scope":"static simulated virtual sensors; not hardware or locomotion validation","config":cfg,"data":json.loads((data/"manifest.json").read_text()),"torch":str(torch.__version__),"models":{}}
    for method in ("lidar","depth"):
        x,y,_=load_data(data/"train.npz",method);cx,cy,cs=load_data(data/"calibration.npz",method)
        trainx=torch.from_numpy(x.reshape(-1,x.shape[-1]));trainy=torch.from_numpy(y.ravel())
        mean=trainx.mean(0);std=trainx.std(0).clamp_min(.025);trainx=(trainx-mean)/std
        torch.manual_seed(cfg["train_seed"]);rng=np.random.default_rng(cfg["train_seed"])
        model=make_model_network(trainx.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.001)
        weights=torch.tensor([2.,1.,1.5]);curve=[]
        for ep in range(cfg["epochs"]):
            model.train();losses=[]
            for idx in np.array_split(rng.permutation(len(trainy)),max(1,len(trainy)//128)):
                loss=torch.nn.functional.cross_entropy(model(trainx[idx]),trainy[idx],weight=weights)
                opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
            if ep in (30,48):opt.param_groups[0]["lr"]*=.5
            curve.append(float(np.mean(losses)))
        model.eval()
        def probs(x):
            shape=x.shape[:-1];xt=(torch.from_numpy(x.reshape(-1,x.shape[-1]))-mean)/std
            with torch.no_grad():return model(xt).softmax(-1).numpy().reshape(*shape,3)
        calp=probs(cx)
        grid=[metrics(cy,calp,float(t)) for t in np.r_[np.arange(.5,1.,.0025),.999,.9999,1.01]]
        allowed=[g for g in grid if max(g["unsafe_false_supported_rate"],g["unknown_false_supported_rate"])<=cfg["max_calibration_false_support"]]
        best=max(allowed,key=lambda g:(g["supported_recall"],-g["threshold"]))
        # No test access before the threshold is frozen.
        tx,ty,ts=load_data(data/"test.npz",method);tp=probs(tx);t=best["threshold"]
        outfile=out/("support_v02_"+method+"_weights.npz")
        np.savez_compressed(outfile,mean=mean.numpy(),std=std.numpy(),**{k:v.detach().numpy() for k,v in model.state_dict().items()})
        r={"feature_dim":int(trainx.shape[1]),"curve":curve,"calibration":best,"calibration_grid":grid,"test":metrics(ty,tp,t),"test_raw":metrics(ty,tp,None),
        "test_by_scene":{str(s):metrics(ty[ts==s],tp[ts==s],t) for s in np.unique(ts)},"weights_sha256":sha(outfile)}
        report["models"][method]=r
        print(method,"cal",best,"test",r["test"],flush=True)
    (out/"support_v02_results.json").write_text(json.dumps(report,indent=2)+"\n")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["generate","train"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path)
    a=p.parse_args();cfg=json.loads(CONFIG.read_text())
    if a.mode=="generate":generate(a.data,cfg)
    else:train(a.data,a.output,cfg)
if __name__=="__main__": main()
