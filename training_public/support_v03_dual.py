# SPDX-License-Identifier: Apache-2.0
"""Independent follow-up: redundant physically mounted virtual depth fans and ground reference."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from training_public import support_v03 as v3
from training_public.support_v02 import T,S,TT,SS,OFFSETS,labels,scene_spec
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"training_public/support_v03_dual.json"

def fuse(views):
    """Conservative target-coordinate fusion: valid union, a high/low return
    overrides near-ground in another view; no labels or world position."""
    h=views[...,0];v=views[...,1]>0
    valid=v.any(axis=0);n=v.sum(axis=0).clip(1);mean=(h*v).sum(axis=0)/n
    maxh=np.where(v,h,-.8).max(axis=0);minh=np.where(v,h,.6).min(axis=0)
    fused=np.where(maxh>.045,maxh,np.where(minh<-.06,minh,mean))
    return np.stack([np.where(valid,fused,0.),valid],axis=-1).astype(np.float32)

def sensor_dual(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc):
    """Single-view observation is kept for frozen baseline comparison on
    the same simulated state. Dual uses two extra separate lateral mounts."""
    import mujoco
    single,lidar,ref_single,sh0,n0=v3.sensor(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc)
    R=v3.rz(yaw);bodyR=R@v3.ry(pitch)@v3.rx(roll);p=np.r_[pos,height]
    gid=np.array([-1],np.int32);groups=np.array([1,1,0,0,0,0],np.uint8)
    self_hits=0;total=0
    def ray(origin,direction,maxrange):
        nonlocal self_hits,total
        total+=1;dist=mujoco.mj_ray(m,d,p+R@origin,R@direction,groups,True,-1,gid)
        if gid[0]==selfid:self_hits+=1;return maxrange,0
        if dist<0 or dist>maxrange or rng.random()<sc["depth_dropout_probability"]:return maxrange,0
        return max(0.,dist+rng.normal(0,sc["range_noise_std_m"])),1
    # Three independent reference measurements from within nominal base
    # footprint. Correct measured origin z in gravity frame; do not expose
    # actual simulated base height or world surface height.
    ref_samples=[]
    for local in ([0.,0.,0.],[-.06,.06,0.],[-.06,-.06,0.]):
        origin=R.T@bodyR@np.asarray(local);dist,valid=ray(origin,np.array([0.,0.,-1.]),1.5)
        if valid:ref_samples.append(dist-origin[2])
    ref_ok=len(ref_samples)>=2;ref=np.clip(np.median(ref_samples) if ref_samples else .34,.24,.45)
    dual=[]
    for mount in ([.17,-.13,.10],[.17,.13,.10]):
        origin=R.T@bodyR@np.asarray(mount);depth=np.zeros((3,len(T),len(S),2),np.float32)
        for k,a in enumerate(OFFSETS):
            x=TT*np.cos(a)-SS*np.sin(a);y=TT*np.sin(a)+SS*np.cos(a)
            target=np.stack((x,y,np.full_like(x,-ref)),axis=-1);vectors=target-origin
            vectors/=np.linalg.norm(vectors,axis=-1,keepdims=True)
            for i in range(len(T)):
                for j in range(len(S)):
                    direction=vectors[i,j];dist,valid=ray(origin,direction,2.5)
                    z=origin[2]+direction[2]*dist+ref
                    depth[k,i,j]=[np.clip(z,-.8,.6),valid]
        dual.append(depth)
    views=np.stack(dual)
    fused=fuse(views)
    return fused,lidar,np.array([ref,ref_ok],np.float32),single,ref_single,sh0,n0,self_hits,total

def generate(out,group,conf):
    import mujoco
    seeds=conf["groups"][group];sc=conf["stress" if group.endswith("stress") else "nominal"]
    out.mkdir(parents=True,exist_ok=False);allframes=[];receipts=[]
    for seed in seeds:
        rng,half,hole,blocks=scene_spec(seed);occ=rng.random()<sc["occluder_probability"];occxy=[rng.uniform(.27,.33),rng.choice([-1,1])*rng.uniform(.055,.11)]
        m,d,selfid=v3.make_model(half,hole,blocks,occ,occxy);local=[];attempt=0
        while len(local)<conf["frames_per_scene"]:
            attempt+=1
            if attempt>conf["frames_per_scene"]*1000:raise RuntimeError("pose selection exhausted")
            mode=len(local)%4
            if mode==0:pos=rng.uniform(-half+.23,half-.23);yaw=rng.uniform(-np.pi,np.pi)
            elif mode==1:
                b=blocks[rng.integers(len(blocks))];a=rng.uniform(-np.pi,np.pi);pos=np.array(b[:2])+(rng.uniform(.36,1.05)+max(b[2:4]))*np.array([np.cos(a),np.sin(a)]);yaw=a+np.pi+rng.uniform(-.55,.55)
            elif mode==2:
                k=rng.integers(2);sign=rng.choice([-1,1]);pos=rng.uniform(-half+.23,half-.23);pos[k]=sign*(half[k]-rng.uniform(.26,.90));yaw=(0 if k==0 else np.pi/2)+(0 if sign==1 else np.pi)+rng.uniform(-.55,.55)
            else:
                a=rng.uniform(-np.pi,np.pi);pos=hole[:2]+(rng.uniform(.35,.88)+max(hole[2:]))*np.array([np.cos(a),np.sin(a)]);yaw=a+np.pi+rng.uniform(-.55,.55)
            if np.any(np.abs(pos)>half-.22) or np.all(np.abs(pos-hole[:2])<hole[2:]+.23):continue
            if any(abs(pos[0]-x)<hx+.27 and abs(pos[1]-y)<hy+.27 for x,y,hx,hy,h in blocks):continue
            y=labels(pos,yaw,half,hole,blocks)
            if not np.any(y==[1,0,2,2][mode]):continue
            height=.34+rng.uniform(-sc["sensor_height_jitter_m"],sc["sensor_height_jitter_m"]);roll,pitch=np.deg2rad(rng.uniform(-sc["roll_pitch_deg"],sc["roll_pitch_deg"],2))
            dep,lidar,ref,single,oldref,sh0,n0,sh,n=sensor_dual(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc)
            local.append({"depth":dep,"lidar":lidar,"reference":ref,"depth_single":single,"reference_single":oldref,"label":y,"scene":seed,"attitude":np.array([roll,pitch],np.float32),"self_hits_single":sh0,"total_single":n0,"self_hits_dual":sh,"total_dual":n})
        allframes+=local;receipt={"seed":seed,"frames":len(local),"labels":np.bincount(np.concatenate([v["label"] for v in local]),minlength=3).tolist(),"occluder_installed":bool(occ),
         "self_hits_single":int(sum(v["self_hits_single"] for v in local)),"total_rays_single":int(sum(v["total_single"] for v in local)),
         "self_hits_dual":int(sum(v["self_hits_dual"] for v in local)),"total_rays_dual":int(sum(v["total_dual"] for v in local)),
         "single_valid_fraction":float(np.stack([v["depth_single"][...,1] for v in local]).mean()),
         "fused_valid_fraction":float(np.stack([v["depth"][...,1] for v in local]).mean()),
         "single_reference_valid_fraction":float(np.stack([v["reference_single"][1] for v in local]).mean()),
         "dual_reference_valid_fraction":float(np.stack([v["reference"][1] for v in local]).mean())}
        receipts.append(receipt);print(group,receipt,flush=True)
    path=out/"data.npz";np.savez_compressed(path,**{k:np.stack([r[k] for r in allframes]) for k in allframes[0]})
    manifest={"group":group,"scenario":sc,"mujoco":mujoco.__version__,"scope":"static virtual multi-view, body attitude and native ray self-occlusion; old baseline on same pose single view",
      "frames":len(allframes),"labels":np.bincount(np.concatenate([v["label"] for v in allframes]),minlength=3).tolist(),"sha256":v3.sha(path),"scenes":receipts}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

def evaluate(data,out,conf,primary):
    from training_public.support_v02_robust_inference import classify as classify_robust,load_weights as load_robust
    from training_public.support_v02_inference import classify as classify_depth,load_support
    torch.set_num_threads(2);report=json.loads((out/"selected.json").read_text());model,mean,std=v3.load_weights(out/"support_v03_weights.npz")
    sel=report["selected"];g=sel["gate"];t=sel["threshold"]
    psel=json.loads((primary/"selected.json").read_text())["selected"];pm,pmn,pstd=v3.load_weights(primary/"support_v03_weights.npz")
    old=load_robust(ROOT/"models/support_v02_robust_weights.npz");oldt=json.loads((ROOT/"evidence/support_v02_robust_results.json").read_text())["selected"]["calibration_nominal"]["threshold"]
    report["tests"]={}
    for name in ("test_nominal","test_stress"):
        with np.load(data/name/"data.npz",allow_pickle=False) as z:
            y,s=z["label"],z["scene"];p=v3.predict(model,v3.features(z),mean,std)
            oldz={"depth":z["depth_single"],"lidar":z["lidar"],"reference":z["reference_single"]}
            pp=v3.predict(pm,v3.features(oldz),pmn,pstd);_,po=classify_robust(old,oldz["depth"],oldz["lidar"],oldz["reference"],oldt)
            result={"manifest":json.loads((data/name/"manifest.json").read_text()),"v03_dual":v3.with_ci(y,v3.gated_probs(p,v3.gate_stats(z),g),t,s,conf["bootstrap_samples"]),
                "v03_dual_confidence_only":v3.with_ci(y,p,t,s,conf["bootstrap_samples"]),
                "v03_primary_single":v3.with_ci(y,v3.gated_probs(pp,v3.gate_stats(oldz),psel["gate"]),psel["threshold"],s,conf["bootstrap_samples"]),
                "v02_robust_single":v3.with_ci(y,po,oldt,s,conf["bootstrap_samples"])}
            report["tests"][name]=result;print(name,{k:{a:v[a] for a in ("supported_recall","unsafe_false_supported_rate","unknown_false_supported_rate")} for k,v in result.items() if k!="manifest"},flush=True)
    (out/"support_v03_dual_results.json").write_text(json.dumps(report,indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate_fit","train","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--primary",type=Path);a=p.parse_args();conf=json.loads(CONFIG.read_text())
    groups=sum(conf["groups"].values(),[])
    if len(set(groups))!=len(groups):raise ValueError("groups overlap")
    if a.mode=="generate_fit":
        for g in ("train_nominal","train_stress","cal_nominal","cal_stress"):generate(a.data/g,g,conf)
    elif a.mode=="train":v3.train(a.data,a.output,conf)
    elif a.mode=="generate_test":
        for g in ("test_nominal","test_stress"):generate(a.data/g,g,conf)
    else:evaluate(a.data,a.output,conf,a.primary)
if __name__=="__main__":main()
