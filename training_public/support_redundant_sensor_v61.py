# SPDX-License-Identifier: Apache-2.0
"""Independent paired static-ray sensor design ablation (not hardware trials).

The original v55 sampling sequence is retained. Extra ray calls have separate
deterministic RNGs and don't change the base scene/pose/measurement stream.
The frozen v03 model, geometry gate, and threshold are identical for all arms.
"""
import argparse,hashlib,io,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import support_v03 as v3
from training_public import support_view_uncertainty_v55 as v55
from training_public.support_v03_dual import fuse
from training_public.support_v02 import T,S,TT,SS,OFFSETS
from training_public.support_residual_v58 import gate_pass
ROOT=v55.ROOT
GROUPS={g:list(range(b,b+n)) for g,b,n in [('diagnostic_nominal',61000,4),('diagnostic_stress',61100,4),('cal_nominal',61200,8),('cal_stress',61300,8),('test_nominal',63000,8),('test_stress',63100,8),('test_extreme',63200,8)]}
CONF=dict(v55.CONF,groups=GROUPS,reference_grid=[[-.12,0.,.12],[-.08,0.,.08]],reference_min=5,reference_mad_max_m=.04,extra_mount=[.26,0.,.23])
MODES=('frozen_dual','reference_only','third_view_only','reference_and_view')
DIAG=('diagnostic_nominal','diagnostic_stress')
CAL=('cal_nominal','cal_stress')
TEST=('test_nominal','test_stress','test_extreme')
def additional(m,d,selfid,pos,yaw,height,roll,pitch,sc,oldref,seed,frame):
    import mujoco
    R=v3.rz(yaw);bodyR=R@v3.ry(pitch)@v3.rx(roll);p=np.r_[pos,height]
    gid=np.array([-1],np.int32);groups=np.array([1,1,0,0,0,0],np.uint8)
    counts=np.zeros((2,2),np.int32)
    def ray(origin,direction,maxrange,stream):
        counts[stream,0]+=1
        dist=mujoco.mj_ray(m,d,p+R@origin,R@direction,groups,True,-1,gid)
        if gid[0]==selfid:counts[stream,1]+=1;return maxrange,False
        rng=rngs[stream]
        if dist<0 or dist>maxrange or rng.random()<sc['depth_dropout_probability']:return maxrange,False
        return max(0.,dist+rng.normal(0,sc['range_noise_std_m'])),True
    rngs=[np.random.default_rng([seed,frame,611]),np.random.default_rng([seed,frame,612])]
    vals=[]
    for x in CONF['reference_grid'][0]:
        for y in CONF['reference_grid'][1]:
            origin=R.T@bodyR@np.array([x,y,0.]);dist,ok=ray(origin,np.array([0.,0.,-1.]),1.5,0)
            if ok:vals.append(dist-origin[2])
    med=np.median(vals) if vals else .34;mad=float(np.median(np.abs(np.asarray(vals)-med))) if vals else 1.
    ok=len(vals)>=CONF['reference_min'] and mad<=CONF['reference_mad_max_m']
    newref=np.array([np.clip(med,.24,.45),ok],np.float32)
    # Aim the added fan at exactly the same target coordinates as original
    # view rays. Reference-only ablation re-centres existing measured returns,
    # not ray directions. This distinction prevents confounding visibility.
    origin=R.T@bodyR@np.asarray(CONF['extra_mount']);third=np.zeros((3,len(T),len(S),2),np.float32)
    for k,a in enumerate(OFFSETS):
        x=TT*np.cos(a)-SS*np.sin(a);y=TT*np.sin(a)+SS*np.cos(a)
        target=np.stack((x,y,np.full_like(x,-oldref[0])),axis=-1);vec=target-origin;vec/=np.linalg.norm(vec,axis=-1,keepdims=True)
        for i in range(len(T)):
            for j in range(len(S)):
                direction=vec[i,j];dist,valid=ray(origin,direction,2.5,1)
                third[k,i,j]=[np.clip(origin[2]+direction[2]*dist+oldref[0],-.8,.6),valid]
    return newref,third,np.array([len(vals),mad],np.float32),counts
def shifted(views,delta):
    q=views.copy();q[...,0]=np.where(q[...,1]>0,np.clip(q[...,0]+delta,-.8,.6),0)
    return q
def arms(views,ref,newref,third):
    chosen=newref if newref[1]>0 else ref
    delta=float(chosen[0]-ref[0]);allviews=np.concatenate([views,third[None]],axis=0)
    return ((fuse(views),ref),(fuse(shifted(views,delta)),chosen),(fuse(allviews),ref),(fuse(shifted(allviews,delta)),chosen))
def collect(task):
    seed,group,raw=task;rows=[];truth=[];detail=[];counts=[]
    orig=v55.sensor_detail
    def wrapper(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc):
        base=orig(m,d,selfid,pos,yaw,height,roll,pitch,rng,sc)
        fused,lidar,ref,_,_,_,_,_,_,views,_=base
        newref,third,det,counts0=additional(m,d,selfid,pos,yaw,height,roll,pitch,sc,ref,seed,len(rows))
        a=arms(views,ref,newref,third)
        np.testing.assert_array_equal(a[0][0],fused)
        rows.append((np.stack([e[0] for e in a]),np.stack([e[1] for e in a]),lidar))
        truth.append(height);detail.append(np.r_[newref,det]);counts.append(counts0)
        return base
    v55.sensor_detail=wrapper
    try:v55.generate_scene(raw/str(seed),group,dict(CONF,groups={group:[seed]}))
    finally:v55.sensor_detail=orig
    with np.load(raw/str(seed)/'data.npz',allow_pickle=False) as z:
        assert np.array_equal(z['depth'],np.stack([r[0][0] for r in rows]))
        assert np.array_equal(z['reference'],np.stack([r[1][0] for r in rows]))
        arr=dict(labels=z['label'],scene=z['scene'],truth=np.array(truth,np.float32),detail=np.stack(detail),counts=np.stack(counts),ref=np.stack([r[1] for r in rows]))
        depth=np.stack([r[0] for r in rows]);lidar=z['lidar']
        for i,mode in enumerate(MODES):
            q=dict(depth=depth[:,i],reference=arr['ref'][:,i],lidar=lidar)
            arr[mode+'_x']=v3.features(q);arr[mode+'_stats']=v3.gate_stats(q)
    receipt=json.loads((raw/str(seed)/'manifest.json').read_text())
    receipt.update(extra_rays_by_stream=np.stack(counts).sum(axis=0).tolist())
    return seed,arr,receipt
def pack_npz(path,arr):
    b=io.BytesIO();np.savez_compressed(b,**arr);content=b.getvalue()
    for i in range(0,len(content),700000):(path/f'evidence.npz.part{i//700000:02d}').write_bytes(content[i:i+700000])
    return hashlib.sha256(content).hexdigest()
def read(path):
    b=b''.join(p.read_bytes() for p in sorted(path.glob('evidence.npz.part*')))
    if hashlib.sha256(b).hexdigest()!=json.loads((path/'manifest.json').read_text())['sha256']:raise ValueError('evidence digest mismatch')
    with np.load(io.BytesIO(b),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def collect_groups(raw,out,groups,workers):
    raw.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    tasks=[(seed,g,raw) for g in groups for seed in GROUPS[g]]
    with ProcessPoolExecutor(max_workers=workers) as pool:allrows=list(pool.map(collect,tasks))
    model,mn,sd=v3.load_weights(ROOT/'models/support_v03_dual_weights.npz')
    for g in groups:
        rows=[r for r in allrows if r[0] in GROUPS[g]]
        a={k:np.concatenate([r[1][k] for r in rows]) for k in rows[0][1]}
        # Full per-frame observations used by frozen inference plus predictions
        # are hashed as separate shards; truth is exclusively diagnostics.
        for mode in MODES:a[mode+'_prob']=v3.predict(model,a[mode+'_x'],mn,sd)
        d=out/g;d.mkdir()
        # Archive predictions/stats and stratified first eight feature rows per
        # scene; full native features regenerate deterministically from seeds.
        audit=np.concatenate([np.flatnonzero(a['scene']==s)[:8] for s in GROUPS[g]])
        receipt=dict(group=g,scene_receipts=[r[2] for r in rows],feature_sha256={mode:hashlib.sha256(a[mode+'_x'].tobytes()).hexdigest() for mode in MODES},audit_indices=audit.tolist())
        for mode in MODES:a[mode+'_x']=a[mode+'_x'][audit]
        receipt['sha256']=pack_npz(d,a)
        (d/'manifest.json').write_text(json.dumps(receipt,indent=2)+'\n');read(d)
def evaluate(out,groups):
    config=json.loads((ROOT/'evidence/support_v03_dual_results.json').read_text())['selected'];result={}
    for g in groups:
        q=read(out/g);r={}
        for i,mode in enumerate(MODES):
            rf=q['ref'][:,i];err=np.abs(rf[:,0]-q['truth'])
            s=q[mode+'_stats'];p=q[mode+'_prob']
            metrics=v3.with_ci(q['labels'],v3.gated_probs(p,s,config['gate']),config['threshold'],q['scene'],CONF['bootstrap_samples'])
            r[mode]=dict(reference_valid_fraction=float(rf[:,1].mean()),reference_mae_m=float(err.mean()),reference_valid_mae_m=float(err[rf[:,1]>0].mean()),coverage=float(s[...,0].mean()),gate_accept_fraction=float(v3.gate_mask(s,config['gate']).mean()),metrics=metrics)
        r['_reference_extra']=dict(valid_fraction=float(q['detail'][:,1].mean()),mean_valid_rays=float(q['detail'][:,2].mean()),mean_mad_m=float(q['detail'][:,3].mean()),counts=q['counts'].sum(axis=0).tolist())
        result[g]=r
        print(g,{k:[round(v['reference_valid_fraction'],4),round(v['reference_mae_m'],4),round(v['coverage'],4),round(v['metrics']['supported_recall'],4)] for k,v in r.items() if k in MODES},flush=True)
    return result
def qualified(groups,mode):
    return all(gate_pass(t[mode]['metrics']) and t[mode]['metrics']['supported_recall']>=t['frozen_dual']['metrics']['supported_recall'] for t in groups.values())
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    torch.set_num_threads(2)
    collect_groups(a.raw,a.out,DIAG+CAL,a.workers)
    diagnostic=evaluate(a.out,DIAG);cal=evaluate(a.out,CAL)
    # All intervention settings predetermined, selection frozen before test.
    options=[m for m in MODES[1:] if qualified(cal,m)]
    choice=max(options,key=lambda m:min(t[m]['metrics']['supported_recall'] for t in cal.values())) if options else None
    selection=dict(config=CONF,diagnostic=diagnostic,calibration=cal,selected=choice,qualified_calibration={m:qualified(cal,m) for m in MODES})
    (a.out/'selection.json').write_text(json.dumps(selection,indent=2,allow_nan=False))
    collect_groups(a.raw,a.out,TEST,a.workers)
    tests=evaluate(a.out,TEST);passed={m:qualified(tests,m) for m in MODES}
    summary=dict(**selection,tests=tests,qualified_test=passed,eligible=bool(choice and passed[choice]),promoted=False)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':main()
