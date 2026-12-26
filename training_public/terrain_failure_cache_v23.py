# SPDX-License-Identifier: Apache-2.0
"""Native failed-state DAgger, equal branch attempts uniform vs Thompson.
No ideal-state reset in heldout. Exact integration snapshots restored only
for train corrective teacher branches. All actual transitions are retained.
"""
import argparse,fcntl,gzip,json,hashlib,copy
from pathlib import Path
from collections import Counter
import numpy as np,mujoco,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,STEP
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_direct_distill_v20 import AuditProbe,DistilledController,SCALE,DIM,Net,load_actor,export_net,teacher_action
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public import terrain_direct_gait_v20 as v20
from training_public.terrain_origin_gap_v13 import TARGET_X
STATE=mujoco.mjtState.mjSTATE_INTEGRATION
ARMS=('uniform','thompson')
CATS=('tilt','edge','stall','tracking')
TRAIN=[list(range(23000,23012)),list(range(23020,23032))]
VAL=list(range(23100,23112));TEST=list(range(23200,23216))
H=8;BUDGET=40;UPDATES=800;MAX=340
RISK=('FALL','CONTACT','BODY_CLEARANCE_EXIT','NUMERICAL')
STATUS=('RUNNING','SUCCESS','TIMEOUT','NO_SUPPORT',*RISK)
CTRL_KEYS=('phase','prev','k','cycles','active','in_air','start_foot','air_forward','unloads','recontacts','step_pairs','previous_loaded','start_x')
class Controller(DistilledController):
    def __init__(self,e,actor=None,flat=False):
        super().__init__(e,actor,table=e.table,center=0. if flat else -.47);self.flat=flat;self.goal=float(e.data.qpos[0]+.55 if flat else TARGET_X)
        self.stable=0
    def state(self):
        e=self.e;d=e.data;psi=yaw(e)
        # Fixed finite first-gap objective; flat diagnosis only on separate
        # domains. Slower until actual lane capture, then finite zero stop.
        remaining=self.goal-d.qpos[0]
        speed=0. if remaining<=0. else .30
        if not self.flat and d.qpos[0]<.65:speed*=float(np.clip(1.2-abs(self.center-d.qpos[1])*1.35,.20,1.))
        if not self.flat and d.qpos[0]>.60 and abs(self.center-d.qpos[1])>.09 and remaining>.55:speed=.05
        w=np.array([speed,np.clip(2.2*(self.center-d.qpos[1])-.20*d.qvel[1],-.20,.20)])
        if remaining<=0:w[:]=0.
        e.cmd=np.r_[rot(psi).T@w,np.clip(-2*psi,-.6,.6)]
        o=e.reference_observation();f,_=e.foot_info();p=v20.phases(self.phase)
        x=np.r_[o,f[:,0]/40.,f[:,1],f[:,3]/.13,np.sin(2*np.pi*p),np.cos(2*np.pi*p),(self.center-d.qpos[1])*3.]
        assert x.shape==(DIM,) and np.isfinite(x).all()
        return np.clip(x,-10,10).astype(np.float32)
def new_probe(cache,path):
    with (Path(cache)/'.v13_gap_build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);return AuditProbe(cache,'fixed',path)
def domain(e,seed,flat):
    """Normal reset, no pose assignment; geometry/domain assigned before steps."""
    m,d=e.model,e.data;e.mode='fixed' if flat or seed%2==0 else 'irregular';e.randomize=e.mode!='fixed'
    m.body_mass[:]=e.base_mass;m.body_inertia[:]=e.base_inertia;m.geom_friction[:]=e.base_friction
    e.reset(seed=seed);e.substeps=0;e.max_edge=0.;e.peak_force=0.;e.max_normal=0.;e.warning_count=0;e.audited_substeps=0;e.active=False
    rng=np.random.default_rng(seed+2300000)
    if flat:m.geom_pos[e.terrain_ids,2]=-1.;mass=fric=1.
    else:
        mass=float(rng.uniform(.90,1.10));fric=float(rng.uniform(.75,1.20));m.body_mass[1:]*=mass;m.body_inertia[1:]*=mass;m.geom_friction[e.ground_ids,0]*=fric
    # Preserve ordinary reset pose when constants recomputed before time zero.
    qp=d.qpos.copy();qv=d.qvel.copy();mujoco.mj_setConst(m,d);d.qpos[:]=qp;d.qvel[:]=qv;mujoco.mj_forward(m,d)
    e.reference_last[:]=0;e.last[:]=0;e.cmd=np.zeros(3);e.t=0
    return dict(seed=seed,flat=flat,mass_scale=mass,friction_scale=fric,terrain=e.mode)
def settle(e,seed,flat,actor):
    dom=domain(e,seed,flat);stable=0
    # Native stand torque from normal origin; no placement or state assignment
    # after first native physical step.
    for _ in range(60):
        st=e.motor(v20.NEUTRAL)
        if st!='RUNNING':return None,st,dom
        f,_=e.foot_info();good=np.sum(f[:,0]>5)>=3 and e.data.xmat[e.base,8]>.90 and np.linalg.norm(e.data.qvel[:2])<.18
        stable=stable+1 if good else 0
        if stable>=4:
            c=Controller(e,actor,flat);assert c.start();return c,'SUPPORT',dom
    return None,'NO_SUPPORT',dom
def integration(e):
    a=np.empty(mujoco.mj_stateSize(e.model,STATE));mujoco.mj_getState(e.model,e.data,a,STATE);return a
def snap(e,c,seed,flat,domain_id,episode,step,cat):
    return dict(seed=seed,flat=flat,domain_id=domain_id,episode=episode,step=step,cat=cat,integration=integration(e),
       reference_last=e.reference_last.copy(),last=e.last.copy(),cmd=e.cmd.copy(),t=e.t,substeps=e.substeps,max_edge=e.max_edge,peak_force=e.peak_force,max_normal=e.max_normal,warning_count=e.warning_count,audited_substeps=e.audited_substeps,
       ctrl={k:copy.deepcopy(getattr(c,k)) for k in CTRL_KEYS},goal=c.goal,stable=c.stable)
def restore(e,s,actor):
    domain(e,s['seed'],s['flat']);mujoco.mj_setState(e.model,e.data,s['integration'],STATE);mujoco.mj_forward(e.model,e.data)
    assert np.array_equal(integration(e),s['integration']),'native carried state restore'
    for k in ('reference_last','last','cmd','t','substeps','max_edge','peak_force','max_normal','warning_count','audited_substeps'):setattr(e,k,copy.deepcopy(s[k]))
    c=Controller(e,actor,s['flat']);c.goal=s['goal'];c.stable=s['stable']
    for k,val in s['ctrl'].items():setattr(c,k,copy.deepcopy(val))
    return c
def measure(e,c,o):
    f,nf=e.foot_info();lo,hi=e.envelope.bounds(e.data)
    return dict(obs=o.copy(),integration=integration(e),qpos=e.data.qpos.copy(),qvel=e.data.qvel.copy(),reference_last=e.reference_last.copy(),last=e.last.copy(),cmd=e.cmd.copy(),phase=np.float32(c.phase),prev_action=c.prev.copy(),foot=f.astype(np.float32),body_bounds=np.r_[lo,hi],nonfoot=np.float32(nf),upright=np.float32(e.data.xmat[e.base,8]),normal_max=np.float32(e.max_normal),peak_edge=np.float32(e.max_edge),warning_count=np.int32(e.warning_count),time=np.float64(e.data.time))
def category(e,c):
    d=e.data;lo,hi=e.envelope.bounds(d)
    if d.xmat[e.base,8]<.90 or abs(d.qvel[3])+abs(d.qvel[4])>2.:return 'tilt'
    if max(abs(lo[1]),abs(hi[1]))>.68:return 'edge'
    if c.k>20 and d.qvel[0]<.08:return 'stall'
    return 'tracking'
def step(e,c,o,a,status_goal=True):
    before=measure(e,c,o);target=c.target(a);start=e.substeps;st=e.motor(target);c.observe()
    # No further inference on invalid physics. Guard precedes all normal cases.
    if st=='NUMERICAL':o2=np.zeros(DIM,np.float32)
    else:o2=c.state()
    if st=='RUNNING' and status_goal:
        d=e.data;good=d.qpos[0]>=c.goal and np.linalg.norm(d.qvel[:2])<.12 and abs(yaw(e))<.20 and d.xmat[e.base,8]>.92 and c.step_pairs>=4
        c.stable=c.stable+1 if good else 0
        if c.stable>=15:st='SUCCESS'
    after=measure(e,c,o2);row={**before,**{'next_'+k:v for k,v in after.items()},'action':np.asarray(a,np.float32),'q_target':target.astype(np.float64),'status':np.int8(STATUS.index(st)),'native_substeps':np.int16(e.substeps-start)}
    return o2,st,row
def domain_record(e,dom,domain_id):
    m=e.model
    return dict(domain_id=domain_id,seed=dom['seed'],flat=dom['flat'],mass_scale=dom['mass_scale'],friction_scale=dom['friction_scale'],terrain_geom=np.c_[m.geom_pos[e.terrain_ids],m.geom_size[e.terrain_ids],m.geom_quat[e.terrain_ids]],body_mass=m.body_mass.copy(),body_inertia=m.body_inertia.copy(),geom_friction=m.geom_friction.copy())
def metadata(row,domain_id,seed,arm,round_,episode,control,source,branch=-1,safe=0):
    row.update(domain_id=np.int32(domain_id),seed=np.int32(seed),arm=np.int8(arm),round=np.int8(round_),episode=np.int32(episode),control=np.int16(control),source=np.int8(source),branch=np.int16(branch),safe_label=np.int8(safe));return row
def rollout(e,seed,flat,actor,arm,round_,episode,domain_id,retain=True,teacher=False):
    c,st,dom=settle(e,seed,flat,actor);rec=domain_record(e,dom,domain_id);rows=[];cache=[];trace=[];origin=e.data.qpos[:2].copy();start=e.substeps
    if c is None:return dict(seed=seed,flat=flat,onset=False,status=st,success=False,progress_m=0.,step_pairs=0,native_substeps=e.substeps,max_normal_force_N=e.max_normal,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,warning_count=e.warning_count),rows,cache,rec
    o=c.state();st='TIMEOUT'
    for k in range(MAX if not flat else 180):
        cat=category(e,c)
        # Periodic measured snapshots plus dense pre-risk caches. Never
        # cache already terminal state; all come from learner's own rollout.
        if retain and (k%8==0 or (cat in ('tilt','edge') and k%4==0)):
            cache.append(snap(e,c,seed,flat,domain_id,episode,k,cat))
        a=teacher_action(e) if teacher else actor(o)
        o,ss,row=step(e,c,o,a)
        if retain:rows.append(metadata(row,domain_id,seed,arm,round_,episode,k,0))
        if k%10==0 or ss!='RUNNING':trace.append([k,*e.data.qpos[:3].tolist(),*e.data.qvel[:2].tolist(),float(e.data.xmat[e.base,8]),e.max_edge,e.max_normal])
        if ss!='RUNNING':st=ss;break
    for s in cache:s['outcome']=st
    info=dict(seed=seed,flat=flat,onset=True,status=st,success=st=='SUCCESS',progress_m=float(e.data.qpos[0]-origin[0]),final_xy=e.data.qpos[:2].tolist(),step_pairs=c.step_pairs,unloads=c.unloads,recontacts=c.recontacts,native_substeps=e.substeps,post_support_substeps=e.substeps-start,max_normal_force_N=e.max_normal,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,warning_count=e.warning_count,cache_states=len(cache),trace=trace)
    return info,rows,cache,rec
def branch(e,s,actor,arm,round_,bid):
    c=restore(e,s,actor);o=c.state();start=e.substeps;x0=float(e.data.qpos[0]);up0=float(e.data.xmat[e.base,8]);rows=[];st='RUNNING';minup=up0;edge=0.
    for k in range(H):
        a=teacher_action(e);o,st,row=step(e,c,o,a,status_goal=False)
        rows.append(metadata(row,s['domain_id'],s['seed'],arm,round_,s['episode'],s['step']+k,1,bid))
        minup=min(minup,float(e.data.xmat[e.base,8]));lo,hi=e.envelope.bounds(e.data);edge=max(edge,abs(lo[1]),abs(hi[1]))
        if st!='RUNNING':break
    finalup=float(e.data.xmat[e.base,8]);dx=float(e.data.qpos[0]-x0)
    # Whole actual horizon must remain guard-safe and retain upright margin;
    # abstain if teacher cannot provide physically safe correction.
    valid=st=='RUNNING' and len(rows)==H and minup>.75 and finalup>.85 and finalup>=up0-.10 and edge<.78
    useful=valid and (dx>.012 or finalup>up0+.025)
    for r in rows:r['safe_label']=np.int8(valid)
    return dict(seed=s['seed'],episode=s['episode'],step=s['step'],category=s['cat'],learner_outcome=s['outcome'],accepted=bool(valid),useful=bool(useful),status=st,branch_controls=len(rows),native_substeps=e.substeps-start,progress_m=dx,min_upright=minup,final_upright=finalup,edge_m=edge),rows
def write_shards(out,prefix,rows,index):
    """Lossless numeric shards, dynamic split <900000 bytes."""
    if not rows:return
    def rec(rs):
        a={k:np.asarray([r[k] for r in rs]) for k in rs[0]}
        path=out/f'{prefix}_{len(index):03d}.npz';np.savez_compressed(path,**a);n=path.stat().st_size
        if n>=900000:
            path.unlink();mid=len(rs)//2;assert mid>0;rec(rs[:mid]);rec(rs[mid:]);return
        b=path.read_bytes();index.append(dict(file=path.name,rows=len(rs),bytes=n,sha256=hashlib.sha256(b).hexdigest()))
    for i in range(0,len(rows),320):rec(rows[i:i+320])
def model_from(p):
    with np.load(p,allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    n=Net();ls=[l for l in n.net if isinstance(l,torch.nn.Linear)]
    with torch.no_grad():
        for i,l in enumerate(ls):l.weight.copy_(torch.from_numpy(w[f'w{i}']));l.bias.copy_(torch.from_numpy(w[f'b{i}']))
    return n
def base_labels():
    xs=[];ys=[]
    for i in range(4):
        with np.load(ROOT/f'evidence/terrain_direct_distill_labels_v20_{i}.npz',allow_pickle=False) as z:xs.append(z['x']);ys.append(z['action'])
    return np.concatenate(xs),np.concatenate(ys)
def fit(p,out,labels,base,seed):
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed);n=model_from(p);op=torch.optim.AdamW(n.parameters(),lr=.00025,weight_decay=.0001)
    x0,y0=base;X=torch.from_numpy(x0.astype(np.float32));Y=torch.from_numpy(y0.astype(np.float32));x=np.asarray([r['obs'] for r in labels],np.float32);y=np.asarray([r['action'] for r in labels],np.float32)
    if len(x):xx=torch.from_numpy(x);yy=torch.from_numpy(y)
    curve=[]
    for i in range(UPDATES):
        ib=rng.integers(len(X),size=64 if len(x) else 128);loss=torch.nn.functional.smooth_l1_loss(n(X[ib]),Y[ib],beta=.10)
        if len(x):
            ia=rng.integers(len(x),size=64);loss=.5*loss+.5*torch.nn.functional.smooth_l1_loss(n(xx[ia]),yy[ia],beta=.10)
        op.zero_grad();loss.backward();op.step()
        if i%100==0 or i==UPDATES-1:curve.append([i+1,float(loss.detach())])
    export_net(n,out);return curve
def metrics(rows):
    def f(rr):return dict(n=len(rr),onset=sum(r['onset'] for r in rr),success=sum(r['success'] for r in rr),risk=sum(r['status'] in RISK for r in rr),mean_progress_m=float(np.mean([r['progress_m'] for r in rr])),pairs=sum(r['step_pairs'] for r in rr),statuses=dict(Counter(r['status'] for r in rr)))
    return {'all':f(rows),'flat':f([r for r in rows if r['flat']]),'original':f([r for r in rows if not r['flat']])}
def gate(a,b):
    return a['all']['success']>b['all']['success'] and all(a[d]['success']>=b[d]['success'] and all(a[d]['statuses'].get(k,0)<=b[d]['statuses'].get(k,0) for k in RISK) for d in ('flat','original'))
def run(cache,path,out):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);data=out/'data';data.mkdir();e=new_probe(cache,path)
    initial=ROOT/'models/terrain_direct_distill_v20.npz';base=base_labels();index=[];domains=[];domain_id=0
    rep=dict(scope='native normal-origin direct learner DAgger failed-state cache, branch teacher corrections only train, uniform vs Thompson matched branch attempts and updates. Flat and original first gap. No route claim',train=TRAIN,validation=VAL,test=TEST,branch_horizon=H,budget=BUDGET,updates=UPDATES,status_enum=STATUS,arm_enum=ARMS,category_enum=CATS,arms={})
    for ai,arm in enumerate(ARMS):
        p=initial;labels=[];posterior={k:[1.,1.] for k in CATS};rr=[];rng=np.random.default_rng(23023)
        for ri,seeds in enumerate(TRAIN):
            actor=load_actor(p);cases=[];pool=[];trans=[]
            for ep,s in enumerate(seeds):
                flat=(ep%4)<2;info,rows,ss,dom=rollout(e,s,flat,actor,ai,ri,ep,domain_id,True);domain_id+=1;cases.append(info);pool.extend(ss);trans.extend(rows);domains.append(dom)
            if not pool:raise RuntimeError('no actual failed-state cache')
            # Prefer failed episodes only; if all passed keep tracking states
            # as explicit fallback. Uniform and Thompson same candidate pool policy.
            failed=[s for s in pool if s['outcome']!='SUCCESS'];eligible=failed or pool
            br=[];bc=[];remaining=list(range(len(eligible)))
            for j in range(BUDGET):
                if not remaining:remaining=list(range(len(eligible)))
                if arm=='uniform':idx=int(rng.choice(remaining))
                else:
                    available=[k for k in CATS if any(eligible[ii]['cat']==k for ii in remaining)]
                    cat=max(available,key=lambda k:rng.beta(*posterior[k]));idx=int(rng.choice([ii for ii in remaining if eligible[ii]['cat']==cat]))
                remaining.remove(idx);info,rows=branch(e,eligible[idx],actor,ai,ri,j);br.append(info);bc.extend(rows)
                k=info['category'];posterior[k][0]+=int(info['useful']);posterior[k][1]+=int(not info['useful'])
                labels.extend(r for r in rows if r['safe_label'])
            write_shards(data,f'{arm}_r{ri}',trans+bc,index)
            dp=data/'domains.npz';np.savez_compressed(dp,**{k:np.asarray([r[k] for r in domains]) for k in domains[0]})
            (data/'index.json').write_text(json.dumps(dict(shards=index,total_rows=sum(x['rows'] for x in index),domain_file=dp.name,domain_sha256=hashlib.sha256(dp.read_bytes()).hexdigest(),domains=len(domains),source_enum={'0':'on_policy_learner','1':'actual_teacher_branch'},safe_label='whole branch safe acceptance; all unsafe retained for dynamics',foot_columns=['load_N','slip_m_s','nonfoot_N','clearance_m','ahead_rise_m','foot_vx_m_s','foot_vz_m_s','foot_relative_x_m']),indent=2))
            new=out/f'{arm}_r{ri}.npz';curve=fit(p,new,labels,base,230230+ri);p=new
            q=dict(round=ri,rollout=metrics(cases),rollout_cases=cases,cache_states=len(pool),eligible_states=len(eligible),candidate_categories=dict(Counter(s['cat'] for s in eligible)),branch_cases=br,branch_attempts=len(br),accepted=sum(x['accepted'] for x in br),abstain=sum(not x['accepted'] for x in br),useful=sum(x['useful'] for x in br),teacher_native_substeps=sum(x['native_substeps'] for x in br),learner_transitions=len(trans),branch_transitions=len(bc),cumulative_safe_labels=len(labels),posterior=copy.deepcopy(posterior),curve=curve)
            rr.append(q);print(arm,ri,{k:q[k] for k in ('rollout','cache_states','accepted','abstain','useful','cumulative_safe_labels')},flush=True)
        rep['arms'][arm]=rr;(out/f'{arm}_final.npz').write_bytes(p.read_bytes())
        (out/'report.json').write_text(json.dumps(rep,indent=2))
    domp=data/'domains.npz';np.savez_compressed(domp,**{k:np.asarray([r[k] for r in domains]) for k in domains[0]})
    rep['dataset']=dict(shards=index,total_rows=sum(x['rows'] for x in index),domain_file=domp.name,domain_sha256=hashlib.sha256(domp.read_bytes()).hexdigest(),domains=len(domains),source_enum={'0':'on_policy_learner','1':'actual_teacher_branch'},safe_label='whole branch safe acceptance; all unsafe retained for dynamics',foot_columns=['load_N','slip_m_s','nonfoot_N','clearance_m','ahead_rise_m','foot_vx_m_s','foot_vz_m_s','foot_relative_x_m'])
    (data/'index.json').write_text(json.dumps(rep['dataset'],indent=2))
    for split,seeds in [('validation',VAL),('test',TEST)]:
        rep[split]={}
        for arm,p in [('initial',initial)]+[(a,out/f'{a}_final.npz') for a in ARMS]:
            actor=load_actor(p);rs=[]
            for ep,s in enumerate(seeds):
                # Matched domains independent of terrain parity on original:
                # two flat, two original cycling, each family represented.
                flat=(ep%4)<2;info,_,_,_=rollout(e,s,flat,actor,-1,-1,ep,-1,False);rs.append(info)
            rep[split][arm]=dict(summary=metrics(rs),trials=rs);print(split,arm,metrics(rs),flush=True)
            (out/'report.json').write_text(json.dumps(rep,indent=2))
        rep[split+'_gate']=gate(rep[split]['thompson']['summary'],rep[split]['uniform']['summary']) and gate(rep[split]['thompson']['summary'],rep[split]['initial']['summary'])
    rep['qualified']=rep['validation_gate'] and rep['test_gate'];rep['route_promotion']=False
    (out/'report.json').write_text(json.dumps(rep,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output)
