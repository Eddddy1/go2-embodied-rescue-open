# SPDX-License-Identifier: Apache-2.0
"""Generate and train support classifier on procedural native MuJoCo snapshots."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/"training_public/support_v01.json"
OFFSETS=np.array([-.48,0.,.48])
LABELS=["unsafe","supported","unknown"]

def labels(pos,yaw,half,blocks):
    # Conservative swept cross-section grid. Unsupported floor is unknown.
    out=[]
    for theta in yaw+OFFSETS:
        t,s=np.meshgrid(np.linspace(.25,.9,14),np.linspace(-.16,.16,7))
        x=pos[0]+t*np.cos(theta)-s*np.sin(theta)
        y=pos[1]+t*np.sin(theta)+s*np.cos(theta)
        unsafe=any(np.any((np.abs(x-cx)<=hx+.015)&(np.abs(y-cy)<=hy+.015)) for cx,cy,hx,hy,h in blocks)
        out.append(0 if unsafe else 2 if np.any((np.abs(x)>half[0])|(np.abs(y)>half[1])) else 1)
    return np.array(out,np.int64)

def scene_spec(seed):
    rng=np.random.default_rng(seed)
    half=rng.uniform(2.0,2.6,2)
    blocks=[]
    for _ in range(11):
        c=rng.uniform(-half+.28,half-.28)
        h=rng.uniform(.07,.30,2)
        z=rng.choice([rng.uniform(.08,.25),rng.uniform(.45,.95)])
        blocks.append((*c,*h,z))
    return rng,half,blocks

def generate(output,cache,cfg):
    import mujoco
    from benchmark.physics_benchmark import DEFAULT,NAMES
    from benchmark.fetch_assets import ensure_assets
    cache=ensure_assets(cache)
    output.mkdir(parents=True,exist_ok=False)
    work=output/"xml";work.mkdir()
    # Absolute asset refs are restricted to local temporary derived XML, not committed.
    mesh=(cache/"go2/assets").resolve()
    xml=(cache/"go2/go2.xml").read_text().replace('meshdir="assets"',f'meshdir="{mesh}"')
    marker='<site name="imu" pos="-0.02557 0 0.04232"/>'
    if marker not in xml:raise RuntimeError("unexpected robot asset revision")
    (work/"robot.xml").write_text(xml.replace(marker,marker+'<camera name="ego" pos="0.25 0 0.055" xyaxes="0 -1 0 0 0 1" fovy="75"/>'))
    manifest={"scope":"static geometry-supervised sensor snapshots; not navigation trajectories","mujoco":mujoco.__version__,"splits":{}}
    for split,seeds in cfg["scene_seeds"].items():
        frames=[];receipts=[]
        for seed in seeds:
            rng,half,blocks=scene_spec(seed)
            color=" ".join(map(str,rng.uniform(.24,.60,3)))
            geoms=[]
            for i,(x,y,hx,hy,z) in enumerate(blocks):
                rgb=" ".join(map(str,rng.uniform(.20,.75,3)))
                geoms.append(f'<geom name="ob_{i}" type="box" pos="{x} {y} {z/2}" size="{hx} {hy} {z/2}" rgba="{rgb} 1"/>')
            doc=f'''<mujoco model="support_{seed}"><include file="robot.xml"/>
            <visual><global offwidth="64" offheight="64"/><headlight diffuse=".75 .75 .75" ambient=".35 .35 .35"/></visual>
            <worldbody><light pos="1 1 4" dir="0 0 -1" directional="true"/>
            <geom name="platform" type="box" pos="0 0 -.1" size="{half[0]} {half[1]} .1" rgba="{color} 1"/>
            <geom name="lower_floor" type="plane" pos="0 0 -1" size="10 10 .1" rgba=".08 .09 .10 1"/>
            {''.join(geoms)}</worldbody></mujoco>'''
            (work/"scene.xml").write_text(doc)
            m=mujoco.MjModel.from_xml_path(str(work/"scene.xml"));d=mujoco.MjData(m)
            base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base")
            qadr=[m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in NAMES]
            renderer=mujoco.Renderer(m,height=64,width=64);local=[]
            try:
                count=cfg["frames_per_scene"]; attempt=0
                while len(local)<count:
                    attempt+=1
                    if attempt>count*500:raise RuntimeError("sampling exhausted")
                    # Sample near edges, obstacles, and arbitrary interior poses.
                    mode=len(local)%3
                    if mode==0:
                        pos=rng.uniform(-half+.24,half-.24); yaw=rng.uniform(-np.pi,np.pi)
                    elif mode==1:
                        b=blocks[rng.integers(len(blocks))]
                        a=rng.uniform(-np.pi,np.pi);dist=rng.uniform(.37,1.05)+max(b[2:4])
                        pos=np.array(b[:2])+dist*np.array([np.cos(a),np.sin(a)])
                        yaw=a+np.pi+rng.uniform(-.6,.6)
                    else:
                        axis=rng.integers(2);sign=rng.choice([-1,1]);pos=rng.uniform(-half+.24,half-.24)
                        pos[axis]=sign*(half[axis]-rng.uniform(.28,.92))
                        yaw=(0 if axis==0 else np.pi/2)+(0 if sign==1 else np.pi)+rng.uniform(-.6,.6)
                    if np.any(np.abs(pos)>half-.22):continue
                    if any(abs(pos[0]-x)<hx+.28 and abs(pos[1]-y)<hy+.28 for x,y,hx,hy,z in blocks):continue
                    y=labels(pos,yaw,half,blocks)
                    # Stratify poses but keep validation/test groups unshared and same sampling contract.
                    if mode==0 and not np.any(y==1):continue
                    if mode==1 and not np.any(y==0):continue
                    if mode==2 and not np.any(y==2):continue
                    d.qpos[:3]=[*pos,rng.uniform(.32,.36)];d.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)];d.qpos[qadr]=DEFAULT
                    mujoco.mj_forward(m,d)
                    R=d.xmat[base].reshape(3,3);origin=d.qpos[:3]+R@np.array([.24,0,.02])
                    sensor=np.full(72,4,dtype=np.float32);valid=np.zeros(72,np.float32)
                    groups=np.array([1,0,0,0,0,0],np.uint8);gid=np.array([-1],np.int32)
                    for j in range(72):
                        a=yaw+2*np.pi*j/72
                        dist=mujoco.mj_ray(m,d,origin,np.array([np.cos(a),np.sin(a),0.]),groups,True,base,gid)
                        if 0<=dist<=4: sensor[j]=dist;valid[j]=1.
                    renderer.update_scene(d,camera="ego");rgb=renderer.render().transpose(2,0,1).copy()
                    local.append(dict(rgb=rgb,lidar=sensor,valid=valid,gravity=R.T@np.array([0.,0.,-1.]),label=y,scene=seed))
            finally:renderer.close()
            frames.extend(local);receipts.append({"seed":seed,"frames":len(local),"labels":np.bincount(np.concatenate([r["label"] for r in local]),minlength=3).tolist()})
            print(split,receipts[-1],flush=True)
        np.savez_compressed(output/(split+".npz"),**{k:np.stack([r[k] for r in frames]) for k in frames[0]})
        manifest["splits"][split]=receipts
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

def load(path):
    import torch
    z=np.load(path,allow_pickle=False);obs=np.zeros((len(z["label"]),189),np.float32)
    obs[:,45:117]=z["lidar"];obs[:,117:189]=z["valid"];obs[:,3:6]=z["gravity"]
    return torch.from_numpy(obs),torch.from_numpy(z["rgb"]).float()/255.,torch.from_numpy(z["label"]),z["scene"]

def measure(y,p,threshold):
    raw=np.argmax(p,axis=-1);safe=(raw==1) if threshold is None else p[:,:,1]>=threshold
    # Abstention maps a rejected supported argmax to unknown, never unsafe acceptance.
    pred=np.where(safe,1,np.where(raw==0,0,2))
    mat=np.zeros((3,3),int);np.add.at(mat,(y.ravel(),pred.ravel()),1)
    total=mat.sum(axis=1);called=int(mat[:,1].sum())
    return {"threshold":None if threshold is None else float(threshold),"confusion_true_rows_pred_columns":mat.tolist(),"class_counts":total.tolist(),
    "accuracy":float(mat.trace()/mat.sum()),"supported_recall":float(mat[1,1]/max(total[1],1)),
    "supported_precision":float(mat[1,1]/max(called,1)),"unsafe_false_supported_count":int(mat[0,1]),
    "unsafe_false_supported_rate":float(mat[0,1]/max(total[0],1)),"unknown_false_supported_count":int(mat[2,1]),
    "unknown_false_supported_rate":float(mat[2,1]/max(total[2],1))}

def train(data,out,cfg):
    import torch
    from sim.v12.support_perception import SupportPerception
    torch.set_num_threads(2);torch.manual_seed(cfg["training_seed"])
    rng=np.random.default_rng(cfg["training_seed"]);model=SupportPerception()
    x,r,y,_=load(data/"train.npz");cx,cr,cy,cs=load(data/"calibration.npz")
    optim=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    weights=torch.tensor([1.35,1.,1.25]);curve=[]
    for ep in range(cfg["epochs"]):
        model.train();losses=[]
        for idx in np.array_split(rng.permutation(len(y)),max(1,len(y)//64)):
            logits=model(x[idx],r[idx]).reshape(-1,3)
            loss=torch.nn.functional.cross_entropy(logits,y[idx].flatten(),weight=weights)
            optim.zero_grad();loss.backward();optim.step();losses.append(float(loss))
        if ep in (15,30):optim.param_groups[0]["lr"]*=.5
        curve.append({"epoch":ep+1,"train_loss":float(np.mean(losses))})
        if ep%5==0:print(curve[-1],flush=True)
    model.eval()
    def probs(x,r):
        with torch.no_grad():return torch.cat([model(xi,ri).reshape(-1,3,3).softmax(-1) for xi,ri in zip(x.split(128),r.split(128))]).numpy()
    calp=probs(cx,cr);cy=cy.numpy()
    # Selection uses only calibration. Threshold 1.01 guarantees an abstain-all fallback.
    candidates=[measure(cy,calp,t) for t in np.r_[np.arange(.50,1,.0025),.999,.9999,1.01]]
    valid=[q for q in candidates if q["unsafe_false_supported_rate"]<=cfg["max_calibration_false_support"] and q["unknown_false_supported_rate"]<=cfg["max_calibration_false_support"]]
    choice=max(valid,key=lambda q:(q["supported_recall"],-q["threshold"]))
    tx,tr,ty,ts=load(data/"test.npz");testp=probs(tx,tr);ty=ty.numpy()
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"support_v01_weights.npz",**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    report={"scope":"static snapshot classification, no physical traversal or hardware claim","config":cfg,"manifest":json.loads((data/"manifest.json").read_text()),
        "torch":torch.__version__,"numpy":np.__version__,"dataset_sha256":{name:hashlib.sha256((data/(name+".npz")).read_bytes()).hexdigest() for name in cfg["scene_seeds"]},"weights_sha256":hashlib.sha256((out/"support_v01_weights.npz").read_bytes()).hexdigest(),"curve":curve,"calibration":choice,"test":measure(ty,testp,choice["threshold"]),
        "test_uncalibrated_argmax":measure(ty,testp,None),"test_half_probability":measure(ty,testp,.50),"test_by_scene":{str(s):measure(ty[ts==s],testp[ts==s],choice["threshold"]) for s in np.unique(ts)}}
    (out/"support_v01_results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"calibration":choice,"test":report["test"]}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate","train"])
    p.add_argument("--data",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,default=ROOT/"support_run")
    a=p.parse_args();cfg=json.loads(CFG.read_text())
    if a.mode=="generate":generate(a.data,a.cache,cfg)
    else:train(a.data,a.output,cfg)
if __name__=="__main__":main()
