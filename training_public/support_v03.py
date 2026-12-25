# SPDX-License-Identifier: Apache-2.0
"""Static virtual support sensor v0.3: body attitude, real occlusion, independent safety gate."""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
import torch
from training_public.support_v02 import T,S,TT,SS,OFFSETS,labels,scene_spec,metrics
from training_public.support_v02_robust import robust_features,DIMS

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"training_public/support_v03.json"
def cfg():return json.loads(CONFIG.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ry(a):return np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
def rx(a):return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
def rz(a):return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])

def make_model(half,hole,blocks,occluder,occluder_xy):
    import mujoco
    x,y=half;cx,cy,hx,hy=hole
    rects=[(-x,cx-hx,-y,y),(cx+hx,x,-y,y),(cx-hx,cx+hx,-y,cy-hy),(cx-hx,cx+hx,cy+hy,y)]
    geom=[]
    for i,(x0,x1,y0,y1) in enumerate(rects):
        geom.append(f'<geom name="platform_{i}" type="box" pos="{(x0+x1)/2} {(y0+y1)/2} -.1" size="{(x1-x0)/2} {(y1-y0)/2} .1"/>')
    for i,(cx,cy,hx,hy,h) in enumerate(blocks):
        geom.append(f'<geom name="rubble_{i}" type="box" pos="{cx} {cy} {h/2}" size="{hx} {hy} {h/2}"/>')
    # Body-fixed hypothetical bumper/payload patch. Actual MuJoCo self-hits
    # are marked invalid, not passed as world obstacle geometry to the model.
    occ=f'<geom name="body_patch" group="1" type="box" pos="{occluder_xy[0]} {occluder_xy[1]} .015" size=".018 .045 .025" contype="0" conaffinity="0"/>' if occluder else ''
    xml='<mujoco><worldbody><geom name="lower_floor" type="plane" pos="0 0 -1" size="10 10 .1"/>'+''.join(geom)+'<body name="rig" mocap="true">'+occ+'</body></worldbody></mujoco>'
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
    selfid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,"body_patch") if occluder else -2
    return m,d,selfid

def sensor(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc,corrupt=True):
    """Gravity-aligned steerable virtual depth fan on a physically tilted mount.
    Body attitude is used to transform sensor origin/occluding body. Ground
    reference and all scene heights are measured via rays, not oracle geometry.
    """
    import mujoco
    R=rz(yaw);bodyR=R@ry(pitch)@rx(roll);p=np.r_[pos,height]
    quat=np.empty(4);mujoco.mju_mat2Quat(quat,bodyR.ravel())
    d.mocap_pos[0]=p;d.mocap_quat[0]=quat;mujoco.mj_forward(m,d)
    gid=np.array([-1],np.int32);groups=np.array([1,1,0,0,0,0],np.uint8)
    self_hits=0;total_rays=0
    def ray(origin,direction,maxrange):
        nonlocal self_hits,total_rays
        total_rays+=1
        dist=mujoco.mj_ray(m,d,p+R@origin,R@direction,groups,True,-1,gid)
        if gid[0]==selfid:
            self_hits+=1;return maxrange,0
        if dist<0 or dist>maxrange:return maxrange,0
        if corrupt and rng.random()<sc["depth_dropout_probability"]:return maxrange,0
        if corrupt:dist=max(0.,dist+rng.normal(0,sc["range_noise_std_m"]))
        return dist,1
    ref,ok=ray(np.zeros(3),np.array([0.,0.,-1.]),1.5)
    if not ok:ref=.34
    ref=np.clip(ref,.24,.45);origin=R.T@bodyR@np.array([.20,0.,.075]);depth=np.zeros((3,len(T),len(S),2),np.float32)
    for k,a in enumerate(OFFSETS):
        x=TT*np.cos(a)-SS*np.sin(a);y=TT*np.sin(a)+SS*np.cos(a)
        target=np.stack((x,y,np.full_like(x,-ref)),axis=-1);vectors=target-origin
        vectors/=np.linalg.norm(vectors,axis=-1,keepdims=True)
        for i in range(len(T)):
            for j in range(len(S)):
                direction=vectors[i,j];dist,v=ray(origin,direction,2.5)
                z=origin[2]+direction[2]*dist+ref;depth[k,i,j]=[np.clip(z,-.8,.6),v]
    scan=np.zeros((72,2),np.float32);hor_origin=R.T@bodyR@np.array([.24,0.,.02])
    for j in range(72):
        a=2*np.pi*j/72;dist,v=ray(hor_origin,np.array([np.cos(a),np.sin(a),0.]),4.)
        scan[j]=[dist,v]
    return depth,scan,np.array([ref,ok],np.float32),self_hits,total_rays

def generate(out,group,conf):
    import mujoco
    seeds=conf["groups"][group];scenario="stress" if group.endswith("stress") else "nominal";sc=conf[scenario]
    out.mkdir(parents=True,exist_ok=False);local_all=[];receipts=[]
    for seed in seeds:
        rng,half,hole,blocks=scene_spec(seed)
        occ=rng.random()<sc["occluder_probability"];occxy=[rng.uniform(.27,.33),rng.choice([-1,1])*rng.uniform(.055,.11)]
        m,d,selfid=make_model(half,hole,blocks,occ,occxy)
        local=[];attempt=0
        while len(local)<conf["frames_per_scene"]:
            attempt+=1
            if attempt>conf["frames_per_scene"]*1000:raise RuntimeError("pose rejection exhausted")
            mode=len(local)%4
            if mode==0:
                pos=rng.uniform(-half+.23,half-.23);yaw=rng.uniform(-np.pi,np.pi)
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
            height=.34+rng.uniform(-sc["sensor_height_jitter_m"],sc["sensor_height_jitter_m"])
            roll,pitch=np.deg2rad(rng.uniform(-sc["roll_pitch_deg"],sc["roll_pitch_deg"],2))
            dep,lidar,ref,self_hits,total=sensor(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc)
            local.append({"depth":dep,"lidar":lidar,"reference":ref,"label":y,"scene":seed,"attitude":np.array([roll,pitch],np.float32),"self_hits":self_hits,"total_rays":total})
        local_all+=local
        r={"seed":seed,"frames":len(local),"labels":np.bincount(np.concatenate([v["label"] for v in local]),minlength=3).tolist(),
           "occluder_installed":bool(occ),"self_hits":int(sum(v["self_hits"] for v in local)),"total_rays":int(sum(v["total_rays"] for v in local)),
           "depth_valid_fraction":float(np.stack([v["depth"][...,1] for v in local]).mean())}
        receipts.append(r);print(group,r,flush=True)
    target=out/"data.npz";np.savez_compressed(target,**{k:np.stack([r[k] for r in local_all]) for k in local_all[0]})
    manifest={"group":group,"scenario":sc,"mujoco":mujoco.__version__,"scope":"static virtual sensor, native raycast self-occlusion, no hardware or locomotion",
        "frames":len(local_all),"labels":np.bincount(np.concatenate([r["label"] for r in local_all]),minlength=3).tolist(),"sha256":sha(target),"scenes":receipts}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

def features(z):return robust_features(z["depth"],z["lidar"],z["reference"])
def gate_stats(z):
    d=z["depth"];v=d[...,1]>0;h=d[...,0];coverage=v.mean(axis=(-2,-1))
    positive=((h>.055)&v).sum(axis=(-2,-1));negative=((h<-.075)&v).sum(axis=(-2,-1))
    ref=np.broadcast_to(z["reference"][:,1,None]>0,(len(d),3))
    return np.stack([coverage,positive,negative,ref],axis=-1)
# Gates are fixed candidate family; calibration chooses only one. The geometry
# veto operates entirely on measured hits; no label/scene data at inference.
GATES=[{"name":"confidence_only","coverage":0.,"positive":1000,"negative":1000,"reference":False}]
for cov in (.65,.77):
    for hi in (2,5,10,1000):
        for lo in (4,12,1000):
            GATES.append({"name":"measured_gate","coverage":cov,"positive":hi,"negative":lo,"reference":True})

def gate_mask(gstats,g):
    return (gstats[...,0]>=g["coverage"])&(gstats[...,1]<g["positive"])&(gstats[...,2]<g["negative"])&((gstats[...,3]>0)|not_bool(g["reference"]))
def not_bool(x):return not x

def gated_probs(p,gstats,g):
    out=p.copy()
    mask=gate_mask(gstats,g)
    # A blocked support decision is remapped to unknown. Set supported
    # probability to zero; preserve raw unsafe indication.
    out[...,1]=np.where(mask,out[...,1],0.)
    out[...,2]=np.where(mask,out[...,2],np.maximum(out[...,2],p[...,1]))
    return out

def network():return torch.nn.Sequential(torch.nn.Linear(DIMS,64),torch.nn.ReLU(),torch.nn.Dropout(.14),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Dropout(.14),torch.nn.Linear(32,3))
def load_group(data,name):
    with np.load(data/name/"data.npz",allow_pickle=False) as z:
        return features(z),z["label"],z["scene"],gate_stats(z)
def predict(model,x,mean,std):
    model.eval()
    with torch.no_grad():
        return model((torch.from_numpy(x.reshape(-1,DIMS))-mean)/std).softmax(-1).numpy().reshape(*x.shape[:-1],3)
def wilson(k,n):
    if n<=0:return [0.,1.]
    z=1.95996398454;p=k/n;den=1+z*z/n;mid=(p+z*z/2/n)/den;delta=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [float(max(0.,mid-delta)),float(min(1.,mid+delta))]
def with_ci(y,p,t,scene,bootstrap=4000):
    q=metrics(y,p,t);mat=np.array(q["confusion"]);q["wilson_naive_95"]={"unsafe_false_supported":wilson(mat[0,1],mat[0].sum()),"unknown_false_supported":wilson(mat[2,1],mat[2].sum()),"supported_recall":wilson(mat[1,1],mat[1].sum())}
    rows=[np.array(metrics(y[scene==s],p[scene==s],t)["confusion"]) for s in np.unique(scene)]
    rng=np.random.default_rng(303);arr=np.stack(rows);idx=rng.integers(0,len(rows),(bootstrap,len(rows)));m=arr[idx].sum(axis=1)
    ratio=m[:,:,1]/np.maximum(1,m.sum(axis=2))
    q["scene_cluster_bootstrap_95"]={name:np.percentile(ratio[:,k],[2.5,97.5]).tolist() for k,name in enumerate(["unsafe_false_supported","supported_recall","unknown_false_supported"])}
    q["per_scene"]={str(s):metrics(y[scene==s],p[scene==s],t) for s in np.unique(scene)}
    return q

def select(cal,prob,conf):
    # Efficient vectorized calibration over class/scene masks, threshold grid.
    grid=np.r_[np.arange(.50,1.,.01),.999,.9999,1.01]
    best=None;results=[]
    for g in GATES:
        scores=[np.where(gate_mask(c[3],g),p[...,1],0.) for c,p in zip(cal,prob)]
        r=[];ok_all=np.ones(len(grid),bool)
        for c,score in zip(cal,scores):
            y=c[1];s=c[2];k=score.ravel()[:,None]>=grid[None,:];yy=y.ravel()
            counts=np.stack([k[yy==i].sum(0) for i in range(3)]);den=np.array([(yy==i).sum() for i in range(3)])
            rates=counts/np.maximum(1,den[:,None]);ok=(rates[0]<=conf["max_false_supported"])&(rates[2]<=conf["max_false_supported"])
            # Constrain each calibration scene, not only pooled error rate.
            for sid in np.unique(s):
                mask=np.repeat(s==sid,3);ys=yy[mask];ks=k[mask]
                for cl in (0,2):ok&=ks[ys==cl].sum(0)/max(1,(ys==cl).sum())<=conf["cal_scene_limit"]
            # Conservative pooled Wilson upper for unsafe/unknown per regime.
            for cl in (0,2):
                upper=np.array([wilson(n,den[cl])[1] for n in counts[cl]])
                ok&=upper<=conf["max_false_supported"]
            ok_all&=ok;r.append(rates[1])
        for i in np.flatnonzero(ok_all):
            score=(min(r[0][i],r[1][i]),(r[0][i]+r[1][i])/2,-grid[i])
            if best is None or score>best[0]:best=(score,g,float(grid[i]))
    if best is None:raise RuntimeError("no feasible gate including abstention")
    score,g,t=best
    summary={name:with_ci(c[1],gated_probs(p,c[3],g),t,c[2],conf["bootstrap_samples"]) for name,c,p in zip(["nominal","stress"],cal,prob)}
    return score,g,t,summary

def train(data,out,conf):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(conf["seed"]);rng=np.random.default_rng(conf["seed"])
    tr=[load_group(data,n) for n in ("train_nominal","train_stress")];x=np.concatenate([r[0] for r in tr]);y=np.concatenate([r[1] for r in tr])
    xt=torch.from_numpy(x.reshape(-1,DIMS));yt=torch.from_numpy(y.ravel());mean=xt.mean(0);std=xt.std(0).clamp_min(.025);xt=(xt-mean)/std
    cal=[load_group(data,n) for n in ("cal_nominal","cal_stress")];model=network();opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.004)
    weights=torch.tensor([2.4,1.,1.5]);curve=[];best=None
    for ep in range(conf["epochs"]):
        model.train();losses=[]
        for ix in np.array_split(rng.permutation(len(yt)),max(1,len(yt)//160)):
            loss=torch.nn.functional.cross_entropy(model(xt[ix]),yt[ix],weight=weights);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
        if ep in (30,45):opt.param_groups[0]["lr"]*=.5
        e={"epoch":ep+1,"train_loss":float(np.mean(losses))}
        if (ep+1)%conf["checkpoint_every"]==0:
            pp=[predict(model,c[0],mean,std) for c in cal];score,g,t,summary=select(cal,pp,conf)
            e.update({"gate":g,"threshold":t,"calibration":summary})
            print("epoch",ep+1,"minrec",score[0],"threshold",t,"gate",g,flush=True)
            if best is None or score>best:
                best=score;chosen=e.copy()
                np.savez_compressed(out/"support_v03_weights.npz",mean=mean.numpy(),std=std.numpy(),**{k:v.detach().numpy() for k,v in model.state_dict().items()})
        curve.append(e)
    report={"config":conf,"feature_dim":DIMS,"gate_grid":GATES,"selection":"maximize worst-regime recall subject to pooled empirical+Wilson upper <=2.5% and each calibration scene empirical <=2.5% false support by unsafe and unknown class; checkpoint and threshold selected solely on calibration","selected":chosen,"curve":curve,
        "train_cal_receipts":{name:json.loads((data/name/"manifest.json").read_text()) for name in ("train_nominal","train_stress","cal_nominal","cal_stress")},"weights_sha256":sha(out/"support_v03_weights.npz")}
    (out/"selected.json").write_text(json.dumps(report,indent=2)+"\n")

def load_weights(path):
    model=network();sd=model.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(sd)|{"mean","std"}:raise ValueError("unexpected keys")
        mean=z["mean"];std=z["std"]
        if mean.shape!=(DIMS,) or std.shape!=(DIMS,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):raise ValueError("bad normalizer")
        for k,v in sd.items():
            a=z[k]
            if a.dtype!=v.numpy().dtype or a.shape!=tuple(v.shape) or not np.isfinite(a).all():raise ValueError("bad tensor")
            sd[k]=torch.from_numpy(a.copy())
        model.load_state_dict(sd)
    return model.eval(),torch.from_numpy(mean.copy()),torch.from_numpy(std.copy())

def evaluate(data,out,conf):
    from training_public.support_v02_robust_inference import classify as classify_robust,load_weights as load_robust
    from training_public.support_v02_inference import classify as classify_depth,load_support
    torch.set_num_threads(2);report=json.loads((out/"selected.json").read_text())
    model,mean,std=load_weights(out/"support_v03_weights.npz");sel=report["selected"];g=sel["gate"];t=sel["threshold"]
    old_robust=load_robust(ROOT/"models/support_v02_robust_weights.npz");old_depth=load_support(ROOT/"models/support_v02_depth_weights.npz")
    oldt=json.loads((ROOT/"evidence/support_v02_robust_results.json").read_text())["selected"]["calibration_nominal"]["threshold"]
    oldt2=json.loads((ROOT/"evidence/support_v02_results.json").read_text())["models"]["depth"]["calibration"]["threshold"]
    report["tests"]={}
    for name in ("test_nominal","test_stress"):
        with np.load(data/name/"data.npz",allow_pickle=False) as z:
            y,s=z["label"],z["scene"];p=predict(model,features(z),mean,std)
            _,pold=classify_robust(old_robust,z["depth"],z["lidar"],z["reference"],oldt)
            _,pold2=classify_depth(old_depth,z["depth"],z["lidar"],z["reference"],oldt2)
            result={"manifest":json.loads((data/name/"manifest.json").read_text()),"v03_gated":with_ci(y,gated_probs(p,gate_stats(z),g),t,s,conf["bootstrap_samples"]),
            "v03_confidence_only_same_threshold":with_ci(y,p,t,s,conf["bootstrap_samples"]),"v03_raw_argmax":with_ci(y,p,None,s,conf["bootstrap_samples"]),
            "v02_robust":with_ci(y,pold,oldt,s,conf["bootstrap_samples"]),"v02_depth":with_ci(y,pold2.numpy(),oldt2,s,conf["bootstrap_samples"])}
            report["tests"][name]=result
            print(name,{k:{a:v[a] for a in ("supported_recall","unsafe_false_supported_rate","unknown_false_supported_rate")} for k,v in result.items() if k!="manifest"},flush=True)
    (out/"support_v03_results.json").write_text(json.dumps(report,indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate_fit","train","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();c=cfg()
    groups=[s for g in c["groups"].values() for s in g]
    if len(set(groups))!=len(groups):raise ValueError("group overlap")
    if a.mode=="generate_fit":
        for g in ("train_nominal","train_stress","cal_nominal","cal_stress"):generate(a.data/g,g,c)
    elif a.mode=="train":train(a.data,a.output,c)
    elif a.mode=="generate_test":
        for g in ("test_nominal","test_stress"):generate(a.data/g,g,c)
    else:evaluate(a.data,a.output,c)
if __name__=="__main__":main()
