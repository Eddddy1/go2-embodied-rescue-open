# SPDX-License-Identifier: Apache-2.0
"""v55-57 native multi-view disagreement features and risk-constrained calibration.
All scene IDs disjoint. Static rays only; no locomotion or real safety claim.
"""
import argparse,json,hashlib,io
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch
from training_public import support_v03 as v3
from training_public.support_v03_dual import fuse
from training_public.support_v02 import T,S,TT,SS,OFFSETS,labels,scene_spec
ROOT=Path(__file__).resolve().parents[1]
GROUPS={g:list(range(b,b+n)) for g,b,n in [('train_nominal',55000,10),('train_stress',55100,10),('cal_nominal',55200,8),('cal_stress',55300,8),('test_nominal',57000,8),('test_stress',57100,8),('test_extreme',57200,8)]}
CONF=dict(groups=GROUPS,frames_per_scene=100,nominal=dict(range_noise_std_m=.004,depth_dropout_probability=.03,sensor_height_jitter_m=.025,roll_pitch_deg=5,occluder_probability=.35),
 stress=dict(range_noise_std_m=.012,depth_dropout_probability=.15,sensor_height_jitter_m=.055,roll_pitch_deg=12,occluder_probability=.85),
 extreme=dict(range_noise_std_m=.020,depth_dropout_probability=.25,sensor_height_jitter_m=.070,roll_pitch_deg=16,occluder_probability=.95),
 epochs=35,batch=160,seed=5502,max_false_supported=.025,cal_scene_limit=.025,bootstrap_samples=4000)
def sensor_detail(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc):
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
    return fused,lidar,np.array([ref,ref_ok],np.float32),single,ref_single,sh0,n0,self_hits,total,views,np.array([len(ref_samples),np.ptp(ref_samples) if ref_samples else 1.],np.float32)

def generate_scene(out,group,conf):
    import mujoco
    seeds=conf["groups"][group];sc=conf[group.split("_")[-1]]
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
            dep,lidar,ref,single,oldref,sh0,n0,sh,n,views,ref_detail=sensor_detail(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc)
            local.append({"depth":dep,"views":views,"ref_detail":ref_detail,"lidar":lidar,"reference":ref,"depth_single":single,"reference_single":oldref,"label":y,"scene":seed,"attitude":np.array([roll,pitch],np.float32),"self_hits_single":sh0,"total_single":n0,"self_hits_dual":sh,"total_dual":n})
        allframes+=local;receipt={"seed":seed,"frames":len(local),"labels":np.bincount(np.concatenate([v["label"] for v in local]),minlength=3).tolist(),"occluder_installed":bool(occ),
         "self_hits_single":int(sum(v["self_hits_single"] for v in local)),"total_rays_single":int(sum(v["total_single"] for v in local)),
         "self_hits_dual":int(sum(v["self_hits_dual"] for v in local)),"total_rays_dual":int(sum(v["total_dual"] for v in local)),
         "single_valid_fraction":float(np.stack([v["depth_single"][...,1] for v in local]).mean()),
         "fused_valid_fraction":float(np.stack([v["depth"][...,1] for v in local]).mean()),
         "single_reference_valid_fraction":float(np.stack([v["reference_single"][1] for v in local]).mean()),
         "dual_reference_valid_fraction":float(np.stack([v["reference"][1] for v in local]).mean())}
        receipts.append(receipt);print(group,receipt,flush=True)
    path=out/"data.npz";arr={k:np.stack([r[k] for r in allframes]) for k in allframes[0]};np.savez_compressed(path,**arr)
    manifest={"group":group,"scenario":sc,"mujoco":mujoco.__version__,"scope":"native static multi-view with raw paired returns, measured reference disagreement and matched frozen dual",
      "frames":len(allframes),"labels":np.bincount(np.concatenate([v["label"] for v in allframes]),minlength=3).tolist(),"sha256":v3.sha(path),"scenes":receipts}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

def enhanced(z):
    """Measured features only; no scene ID, label, pose or true height."""
    base=v3.features(z);v=z['views'][...,1]>0;h=z['views'][...,0]
    out=[]
    for i in range(2):
        vv=v[:,i];hh=h[:,i];den=vv.sum(axis=(-2,-1)).clip(1)
        out.extend([vv.mean(axis=(-2,-1)),((hh>.055)&vv).sum(axis=(-2,-1))/den,
            ((hh<-.075)&vv).sum(axis=(-2,-1))/den,((np.abs(hh)<.035)&vv).sum(axis=(-2,-1))/den])
    both=v[:,0]&v[:,1];only=v[:,0]^v[:,1];diff=np.abs(h[:,0]-h[:,1]);den=both.sum(axis=(-2,-1)).clip(1)
    out.extend([both.mean(axis=(-2,-1)),only.mean(axis=(-2,-1)),
        (diff*both).sum(axis=(-2,-1))/den,((diff>.05)&both).sum(axis=(-2,-1))/den,
        (((h[:,0]>.055)&(h[:,1]<.035)&both)|((h[:,1]>.055)&(h[:,0]<.035)&both)).sum(axis=(-2,-1))/den])
    out.extend([np.broadcast_to(z['ref_detail'][:,i,None],base.shape[:2]) for i in range(2)])
    return np.concatenate([base,np.stack(out,axis=-1).astype(np.float32)],axis=-1)
def collect(task):
    dest,group,seed=task;out=dest/str(seed)
    conf=dict(CONF,groups={group:[seed]})
    generate_scene(out,group,conf)
    with np.load(out/'data.npz',allow_pickle=False) as z:
        a=dict(x=v3.features(z),extra=enhanced(z),labels=z['label'],scene=z['scene'],gstats=v3.gate_stats(z),
               baseline_depth=z['depth'],baseline_lidar=z['lidar'],baseline_reference=z['reference'])
        return seed,a,json.loads((out/'manifest.json').read_text())
def group_data(raw,out,groups,workers):
    out.mkdir(parents=True,exist_ok=True);raw.mkdir(parents=True,exist_ok=True)
    tasks=[(raw,g,s) for g in groups for s in GROUPS[g]]
    with ProcessPoolExecutor(max_workers=workers) as pool:r=list(pool.map(collect,tasks))
    for g in groups:
        a=[x[1] for x in r if x[0] in GROUPS[g]]
        merged={k:np.concatenate([q[k] for q in a]) for k in a[0]}
        d=out/g;d.mkdir(exist_ok=True);np.savez_compressed(d/'features.npz',**{k:merged[k] for k in ('x','extra','labels','scene','gstats')})
        np.savez_compressed(raw/(g+'.npz'),**{k:merged[k] for k in ('baseline_depth','baseline_lidar','baseline_reference','labels','scene','gstats')})
        (d/'manifest.json').write_text(json.dumps(dict(group=g,scene_receipts=[x[2] for x in r if x[0] in GROUPS[g]],features_sha256=v3.sha(d/'features.npz')),indent=2))
def read(out,g):
    d=out/g;p=d/'features.npz';b=p.read_bytes() if p.exists() else b''.join(x.read_bytes() for x in sorted(d.glob('features.npz.part*')))
    expected=json.loads((d/'manifest.json').read_text())['features_sha256']
    if hashlib.sha256(b).hexdigest()!=expected:raise ValueError('feature digest mismatch')
    with np.load(io.BytesIO(b),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def pack(out):
    for g in GROUPS:
        p=out/g/'features.npz'
        if not p.exists():continue
        b=p.read_bytes()
        for i in range(0,len(b),700000):(p.parent/f'features.npz.part{i//700000:02d}').write_bytes(b[i:i+700000])
        p.unlink()
        read(out,g)
def net(d):return torch.nn.Sequential(torch.nn.Linear(d,64),torch.nn.ReLU(),torch.nn.Dropout(.14),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Dropout(.14),torch.nn.Linear(32,3))
def predict(m,x,mean,std):
    m.eval()
    with torch.no_grad():return m((torch.from_numpy(x.reshape(-1,x.shape[-1]))-mean)/std).softmax(-1).numpy().reshape(*x.shape[:-1],3)
def train(out):
    torch.set_num_threads(2)
    tr=[read(out,g) for g in ('train_nominal','train_stress')];ca=[read(out,g) for g in ('cal_nominal','cal_stress')]
    result={}
    for mode in ('x','extra'):
        torch.manual_seed(CONF['seed']);rng=np.random.default_rng(CONF['seed'])
        x=np.concatenate([q[mode] for q in tr]);y=np.concatenate([q['labels'] for q in tr]);D=x.shape[-1]
        xt=torch.from_numpy(x.reshape(-1,D));yt=torch.from_numpy(y.ravel());mean=xt.mean(0);std=xt.std(0).clamp_min(.025);xt=(xt-mean)/std
        m=net(D);opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.004);w=torch.tensor([2.4,1.,1.5]);curve=[];updates=0
        for ep in range(CONF['epochs']):
            m.train();loss=[]
            for ix in np.array_split(rng.permutation(len(yt)),max(1,len(yt)//CONF['batch'])):
                v=torch.nn.functional.cross_entropy(m(xt[ix]),yt[ix],weight=w);opt.zero_grad();v.backward();opt.step();updates+=1;loss.append(float(v.detach()))
            if ep==24:opt.param_groups[0]['lr']*=.5
            curve.append(float(np.mean(loss)))
        p=[predict(m,q[mode],mean,std) for q in ca];cal=[(q[mode],q['labels'],q['scene'],q['gstats']) for q in ca]
        score,g,t,summary=v3.select(cal,p,CONF)
        path=out/(mode+'_weights.npz');np.savez_compressed(path,mean=mean.numpy(),std=std.numpy(),**{k:v.detach().numpy() for k,v in m.state_dict().items()})
        result[mode]=dict(D=D,updates=updates,epochs=CONF['epochs'],curve=curve,gate=g,threshold=t,calibration=summary,score=list(score),sha256=v3.sha(path))
        print(mode,result[mode]['updates'],score,g,t,flush=True)
    (out/'selection.json').write_text(json.dumps(result,indent=2))
def load(path,D):
    m=net(D);sd=m.state_dict()
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)==set(sd)|{'mean','std'}
        mean=z['mean'];std=z['std'];assert mean.shape==(D,) and std.shape==(D,) and np.all(std>0) and np.isfinite(mean).all() and np.isfinite(std).all()
        for k,v in sd.items():
            a=z[k];assert tuple(a.shape)==tuple(v.shape) and np.isfinite(a).all();sd[k]=torch.from_numpy(a.copy())
        m.load_state_dict(sd);return m.eval(),torch.from_numpy(mean.copy()),torch.from_numpy(std.copy())
def evaluate(out,raw):
    sel=json.loads((out/'selection.json').read_text());base=json.loads((ROOT/'evidence/support_v03_dual_results.json').read_text())['selected'];bm,bmn,bsd=v3.load_weights(ROOT/'models/support_v03_dual_weights.npz')
    r=dict(config=CONF,selection=sel,tests={},promoted=False)
    for g in ('test_nominal','test_stress','test_extreme'):
        q=read(out,g);y=q['labels'];scene=q['scene'];stats=q['gstats'];preds={}
        p=v3.predict(bm,q['x'],bmn,bsd);probs=v3.gated_probs(p,stats,base['gate']);preds['frozen_v03_dual']=v3.with_ci(y,probs,base['threshold'],scene,CONF['bootstrap_samples'])
        records={'label':y,'scene':scene,'frozen_prob':p,'gate_stats':stats}
        for mode in ('x','extra'):
            a=sel[mode];m,mn,sd=load(out/(mode+'_weights.npz'),a['D']);p=predict(m,q[mode],mn,sd);records[mode+'_prob']=p
            preds[mode]=v3.with_ci(y,v3.gated_probs(p,stats,a['gate']),a['threshold'],scene,CONF['bootstrap_samples'])
        np.savez_compressed(out/g/'predictions.npz',**records)
        r['tests'][g]=preds
        print(g,{k:{f:v[f] for f in ('supported_recall','unsafe_false_supported_rate','unknown_false_supported_rate')} for k,v in preds.items()},flush=True)
    def pass_gate(q):
        return all(q['tests'][g]['extra']['wilson_naive_95'][k][1]<=.025 and max(m[k+'_rate'] for m in q['tests'][g]['extra']['per_scene'].values())<=.025
                   for g in q['tests'] for k in ('unsafe_false_supported','unknown_false_supported')) and all(q['tests'][g]['extra']['supported_recall']>=q['tests'][g]['frozen_v03_dual']['supported_recall'] for g in q['tests'])
    r['gate']=pass_gate(r)
    (out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    group_data(a.raw,a.out,('train_nominal','train_stress','cal_nominal','cal_stress'),a.workers)
    train(a.out)
    group_data(a.raw,a.out,('test_nominal','test_stress','test_extreme'),a.workers)
    evaluate(a.out,a.raw)
    pack(a.out)
