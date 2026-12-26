# SPDX-License-Identifier: Apache-2.0
"""Contact-stratified response identification on native carried states.
v25 frozen base + bounded physics residual head. Train v24 train windows
and fresh actual paired train responses only; heldout collected after freeze.
"""
import argparse,hashlib,io,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch,mujoco
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public import terrain_world_screen_v24 as w24
from training_public import terrain_residual_world_v25 as v25
from training_public import terrain_goal_course_v21 as v21
from training_public.terrain_world_screen_pack_v24 import unpack
H=8;DELTA=.04;UPDATES=900
SEEDS={sp:{d:list(range(base+20*i,base+20*i+2)) for i,d in enumerate(v21.DOMAINS)} for sp,base in [('train',28000),('test',28200)]}
ARMS=('baseline','v18')
VARIANTS=('state_only','response')
class ResponseWorld(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base
        for p in base.parameters():p.requires_grad_(False)
        self.head=nn.Sequential(nn.Linear(98,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,39))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('vel_cap',torch.tensor([.055,.055,.055,.16,.16,.16]+[.40]*12))
        self.register_buffer('foot_cap',torch.tensor([.25,.08,.25,.015,.02]*4+[.25]))
    def forward(self,s,a,c):
        b,l=self.base(s,a,c)
        # Explicit observed load gate and current target error, not future
        # contact labels. Base inference remains frozen but differentiable in s.
        loaded=torch.sigmoid(2*(s[...,42:62:5]-np.log(6.)))
        e=(a-s[...,7:19])/.20
        h=torch.tanh(self.head(torch.cat(((s-self.base.xm)/self.base.xs,(a-self.base.am)/self.base.as_,(c-self.base.cm)/self.base.cs,e,loaded),-1)))
        vv=b[...,19:37]+self.vel_cap*h[...,:18]
        p=v25.integ(s,vv);pb=v25.integ(s,b[...,19:37]);bounds=p[...,37:41]+b[...,37:41]-pb[...,37:41]
        bounds=torch.stack((torch.minimum(bounds[...,0],bounds[...,1]),torch.maximum(bounds[...,0],bounds[...,1]),torch.minimum(bounds[...,2],bounds[...,3]),torch.maximum(bounds[...,2],bounds[...,3])),-1)
        f=b[...,42:]+self.foot_cap*h[...,18:39];f=torch.where(self.base.nonneg>0,torch.clamp(f,min=0.),f)
        return torch.cat((p[...,:37],bounds,p[...,41:42],f),-1),l
    def predict(self,s,a,c):
        with torch.no_grad():
            z,l=self(torch.as_tensor(s,dtype=torch.float32),torch.as_tensor(a,dtype=torch.float32),torch.as_tensor(c,dtype=torch.float32))
        return z.numpy(),torch.sigmoid(l).numpy()
def load_model(path):
    base=v25.load_model(ROOT/'models/terrain_residual_world_v25.npz');m=ResponseWorld(base)
    with np.load(path,allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    if not all(np.isfinite(a).all() for a in w.values()):raise ValueError('nonfinite response checkpoint')
    m.head.load_state_dict({k:torch.from_numpy(a) for k,a in w.items()});m.eval();return m
class DenseRecorder(w24.Recorder):
    def __init__(self,*a,**k):super().__init__(*a,**k);self.snaps=[]
    def domain_reset(self,seed,domain):
        s=super().domain_reset(seed,domain);self.snaps=[];return s
    def advance(self):
        k=len(self.actions)
        if self.ready and k>=16 and (k-16)%20==0:
            a=np.empty(mujoco.mj_stateSize(self.model,v25.STATE));mujoco.mj_getState(self.model,self.data,a,v25.STATE)
            self.snaps.append(dict(control=k,integration=a,reference_last=self.reference_last.copy(),last=self.last.copy(),cmd=self.cmd.copy(),x=float(self.data.qpos[0])))
        return super().advance()
def motor(e,target):
    m,d=e.model,e.data;peak=0.;edge=0.;n=0;status='RUNNING';sat=0;warnings=int(sum(q.number for q in d.warning))
    for _ in range(DECIMATION):
        vv=d.qvel[e.va];tau=25*(target-d.qpos[e.qa])-.5*vv;eff=RC['actuator_effort_limit_Nm'];lim=RC['actuator_velocity_limit_rad_s']
        lo=np.clip(-eff*(1+vv/lim),-eff,0.);hi=np.clip(eff*(1-vv/lim),0.,eff)
        applied=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[e.aids,0],m.actuator_ctrlrange[e.aids,1]);sat+=int(np.sum(np.abs(applied-tau)>1e-8));d.ctrl[e.aids]=applied
        mujoco.mj_step(m,d);mujoco.mj_kinematics(m,d);n+=1
        lb,ub=e.envelope.bounds(d);edge=max(edge,abs(lb[1]),abs(ub[1]));total=0.;hit=False
        for j,c in enumerate(d.contact[:d.ncon]):
            f=np.zeros(6);mujoco.mj_contactForce(m,d,j,f);total+=max(0.,float(f[0]));a,b=int(c.geom1),int(c.geom2)
            if (a in e.obs_ids)^(b in e.obs_ids) and m.geom_bodyid[b if a in e.obs_ids else a]!=0:hit|=f[0]>1.
        peak=max(peak,total)
        if total>10000 or int(sum(q.number for q in d.warning))>warnings or not np.isfinite(np.r_[d.qpos,d.qvel,d.qacc,total]).all():status='NUMERICAL'
        elif hit:status='CONTACT'
        elif edge>.8:status='BODY_CLEARANCE_EXIT'
        elif d.xmat[e.base,8]<.55 or d.qpos[2]<.19:status='FALL'
        if status!='RUNNING':break
    return status,n,float(peak),float(edge),sat
def pair(e,s,acts,cond,leg,loaded,transition):
    ix=3*leg+1;branches=[]
    for sign in (-1,1):
        v25.restore(e,s);initial=w24.features(e);actions=[];requested=[];states=[initial];elapsed=[];statuses=[];normal=[];edge=[];saturation=[];clipped=[]
        for a in acts:
            q=np.asarray(a,float).copy();q[ix]+=sign*DELTA;target=np.clip(q,e.lo_lim,e.hi_lim)
            st,n,p,b,sat=motor(e,target);requested.append(q);actions.append(target);states.append(w24.features(e));elapsed.append(n);statuses.append(st);normal.append(p);edge.append(b);saturation.append(sat);clipped.append(int(np.sum(abs(q-target)>1e-10)))
            if st!='RUNNING':break
        branches.append(dict(state=np.asarray(states,np.float32),action=np.asarray(actions,np.float64),requested=np.asarray(requested,np.float64),elapsed=np.asarray(elapsed,np.int16),statuses=statuses,normal_N=np.asarray(normal),edge_m=np.asarray(edge),torque_saturation_count=np.asarray(saturation,np.int16),target_clip_count=np.asarray(clipped,np.int8)))
    assert np.array_equal(branches[0]['state'][0],branches[1]['state'][0])
    return dict(control=s['control'],x=s['x'],leg=leg,joint=ix,loaded=loaded,transition=transition,condition=cond,integration=s['integration'],reference_last=s['reference_last'],last=s['last'],cmd=s['cmd'],minus=branches[0],plus=branches[1])
def select_bins(e,snaps,a,elapsed,states):
    bins={(l,t):[] for l in (False,True) for t in (False,True)}
    for s in snaps:
        k=s['control']
        if k+H>len(a) or not np.all(elapsed[k:k+H]==DECIMATION):continue
        v25.restore(e,s);f,_=e.foot_info();load=f[:,0]>5.
        future=states[k+1:k+H+1,42:62:5]>np.log(6.)
        # At most one candidate per (load,transition) per snapshot. Hard
        # transition labels are from known native baseline path only, never
        # learned prediction or perturbation outcome. Strata predeclared.
        for l,t in bins:
            ix=[i for i in range(4) if bool(load[i])==l and bool(np.any(future[:,i]!=load[i]))==t]
            if ix:bins[l,t].append((s,int(ix[0])))
    result=[]
    for (l,t),r in bins.items():
        # Up to 3 distinct time locations, give one preference to original
        # strip region; deterministic schedule, independent of pair outcomes.
        if not r:continue
        near=[i for i,(s,j) in enumerate(r) if 1.55<=s['x']<=2.40]
        chosen=[near[len(near)//2]] if near else []
        for i in np.linspace(0,len(r)-1,min(3,len(r))).round().astype(int):
            if i not in chosen:chosen.append(int(i))
        for i in chosen[:3]:s,j=r[i];result.append((s,j,l,t))
    return result
def collect_one(item):
    cache,path,seed,domain,arm=item;torch.set_num_threads(1);holder=[];old=v21.CourseProbe
    class R(DenseRecorder):
        def __init__(self,*a,**k):super().__init__(*a,**k);holder.append(self)
    v21.CourseProbe=R
    try:r=v21.worker(item)
    finally:v21.CourseProbe=old
    e=holder[0];s=np.asarray(e.record_states,np.float32);a=np.asarray(e.actions,np.float32);elapsed=np.asarray(e.elapsed,np.int16);risk=np.asarray(e.internal,np.int8);setup=r['setup'];gid=e.terrain_ids[2]
    assert len(s)>0 and np.array_equal(s[:-1,1],s[1:,0]) and sum(elapsed)==r['native_substeps']
    cond=np.array([setup['friction_scale'],setup['mass_scale'],setup['strip_height_scale'],*e.model.geom_pos[gid,:2],*e.model.geom_size[gid,:2]],np.float32)
    states=np.concatenate([s[:,0],s[-1:,1]]);data=dict(state=states,action=a,elapsed=elapsed,risk=risk,cmd=np.asarray(e.commands,np.float32),condition=cond);pairs=[]
    if r['numeric_valid']:
        for snap,j,l,t in select_bins(e,e.snaps,a,elapsed,states):pairs.append(pair(e,snap,a[snap['control']:snap['control']+H],cond,j,l,t))
    return r,data,pairs
def collect(cache,path,out,split,workers):
    out.mkdir(parents=True,exist_ok=False);records={};eps=[];pairs=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[(cache,path,s,d,a) for d,ss in SEEDS[split].items() for s in ss for a in ARMS]
        for r,z,pp in pool.map(collect_one,tasks):
            key=f'{split}_{r["seed"]}_{r["arm"]}';p=out/(key+'.npz');np.savez_compressed(p,**z);records[key]=dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),receipt=r);eps.append((key,r,z))
            for q in pp:q['episode']=key
            pairs.extend(pp);print(split,key,r['status'],len(pp),flush=True)
    (out/'index.json').write_text(json.dumps(records,separators=(',',':')))
    return eps,pairs
def complete(p):
    return all(len(p[a]['action'])==H and np.all(p[a]['elapsed']==DECIMATION) and all(s=='RUNNING' for s in p[a]['statuses']) for a in ('minus','plus'))
def fit(base,eps,pairs,variant,out):
    torch.set_num_threads(1);torch.manual_seed(2801);rng=np.random.default_rng(2801);m=ResponseWorld(base);opt=torch.optim.AdamW(m.head.parameters(),lr=.0005,weight_decay=.0001)
    windows=[]
    for _,r,z in eps:
        if not r['numeric_valid']:continue
        for i in range(len(z['action'])-3):
            if np.all(z['elapsed'][i:i+4]==DECIMATION):windows.append((z,i))
    pp=[p for p in pairs if complete(p)]
    # Equal pair strata sampling in both variants with same RNG seed.
    bins={(l,t):[i for i,p in enumerate(pp) if p['loaded']==l and p['transition']==t] for l in (False,True) for t in (False,True)}
    if not all(bins.values()):raise RuntimeError('missing actual train contact response stratum')
    tt=lambda q:torch.as_tensor(np.asarray(q),dtype=torch.float32)
    scale=base.xs;curve=[];w=torch.ones(63);w[:3]=3.;w[7:19]=2.;w[19:37]=1.5
    def state_loss(pred,truth):return nn.functional.smooth_l1_loss((pred-truth)/scale*w,torch.zeros_like(pred))
    for k in range(UPDATES):
        zz=[windows[i] for i in rng.integers(len(windows),size=64)]
        s=tt([z['state'][i:i+5] for z,i in zz]);a=tt([z['action'][i:i+4] for z,i in zz]);co=tt([z['condition'] for z,i in zz]);pred=s[:,0];orig=s[:,0];loss=0.
        for j in range(4):
            pred,_=m(pred,a[:,j],co)
            with torch.no_grad():orig,_=base(orig,a[:,j],co)
            loss+=state_loss(pred,s[:,j+1])+.5*state_loss(pred,orig)
        loss=loss/4
        ix=np.concatenate([rng.choice(v,8,replace=True) for v in bins.values()]);q=[pp[i] for i in ix];co=tt([p['condition'] for p in q]);sm=tt([p['minus']['state'][0] for p in q]);sp=sm.clone();am=tt([p['minus']['action'] for p in q]);ap=tt([p['plus']['action'] for p in q]);tm=tt([p['minus']['state'][1:] for p in q]);tp=tt([p['plus']['state'][1:] for p in q]);ji=torch.tensor([7+p['joint'] for p in q]);row=torch.arange(len(q));pl=0.;rl=0.
        for h in range(8):
            sm,_=m(sm,am[:,h],co);sp,_=m(sp,ap[:,h],co)
            if h in (0,3,7):
                pl+=.5*(state_loss(sm,tm[:,h])+state_loss(sp,tp[:,h]))
                if h in (3,7):
                    true=(tp[:,h]-tm[:,h])[row,ji];pred=(sp-sm)[row,ji]
                    den=.025 if h==3 else .045
                    rl+=nn.functional.smooth_l1_loss((pred-true)/den,torch.zeros_like(pred))
                    xy=(sp-sm)[:,:2]-(tp[:,h]-tm[:,h])[:,:2];rl+=.15*nn.functional.smooth_l1_loss(xy/.0015,torch.zeros_like(xy))
        loss+=.35*pl/3
        if variant=='response':loss+=1.25*rl/2
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.head.parameters(),1.);opt.step()
        if k%100==0 or k==UPDATES-1:curve.append([k+1,float(loss.detach()),float(pl.detach()/3),float(rl.detach()/2)]);print('fit',variant,curve[-1],flush=True)
    p=out/f'terrain_response_{variant}_v28.npz';np.savez_compressed(p,**{k:v.detach().numpy() for k,v in m.head.state_dict().items()})
    return m,dict(updates=UPDATES,windows_4=len(windows),complete_pairs=len(pp),strata={f'{int(l)}_{int(t)}':len(a) for (l,t),a in bins.items()},curve=curve,checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def metrics(base,old,oldnorm,heads,eps,pairs):
    mods=v25.models(base,old,oldnorm);mods['v25']=mods.pop('structured');mods.update({k:(lambda s,a,c,m=m:m.predict(s,a,c)[0]) for k,m in heads.items()})
    state=v25.evaluate(eps,mods);response=v25.pair_metrics(pairs,mods)
    strata={k:v25.pair_metrics([p for p in pairs if p['transition']==t],mods) for k,t in [('transition',True),('stable',False)]}
    return state,response,strata
def save_pairs(out,pairs):
    groups=[];entries=[];cur=[];size=0
    def flush():
        nonlocal cur,size
        if not cur:return
        p=out/f'pairs_{len(groups):02}.bin.xz';raw=b''.join(b for _,b in cur);z=lzma.compress(raw,preset=6);assert len(z)<900000;p.write_bytes(z);off=0
        groups.append(dict(file=p.name,sha256=hashlib.sha256(z).hexdigest(),raw_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(z)))
        for i,b in cur:entries[i].update(part=p.name,offset=off,length=len(b),sha256=hashlib.sha256(b).hexdigest());off+=len(b)
        cur=[];size=0
    for i,p in enumerate(pairs):
        d={k:p[k] for k in ('condition','integration','reference_last','last','cmd')}
        for a in ('minus','plus'):
            for k in ('state','action','requested','elapsed','normal_N','edge_m','torque_saturation_count','target_clip_count'):d[a+'_'+k]=p[a][k]
        buf=io.BytesIO();np.savez_compressed(buf,**d);b=buf.getvalue()
        if size+len(b)>840000:flush()
        entries.append({k:p[k] for k in ('episode','control','x','leg','joint','loaded','transition')}|{a:{'statuses':p[a]['statuses']} for a in ('minus','plus')});cur.append((i,b));size+=len(b)
    flush();(out/'pairs_index.json').write_text(json.dumps(dict(parts=groups,entries=entries),indent=2))
def counts(eps,p):
    return dict(courses=len(eps),numeric_valid=sum(r['numeric_valid'] for _,r,z in eps),native_substeps=sum(r['native_substeps'] for _,r,z in eps),pairs=len(p),complete_pairs=sum(complete(q) for q in p),loaded=sum(q['loaded'] for q in p),transition=sum(q['transition'] for q in p),
      branch_substeps=sum(int(np.sum(q[a]['elapsed'])) for q in p for a in ('minus','plus')),branch_stops={s:sum(q[a]['statuses'][-1]==s for q in p for a in ('minus','plus')) for s in ('RUNNING','NUMERICAL','CONTACT','BODY_CLEARANCE_EXIT','FALL')},
      torque_saturation_count=sum(int(np.sum(q[a]['torque_saturation_count'])) for q in p for a in ('minus','plus')),target_clip_count=sum(int(np.sum(q[a]['target_clip_count'])) for q in p for a in ('minus','plus')),peak_normal_N=max(float(np.max(q[a]['normal_N'])) for q in p for a in ('minus','plus')))
def run(cache,path,out,workers):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);raw=out/'v24_raw';unpack(ROOT/'evidence/world_screen_v24',raw);idx=json.loads((raw/'index.json').read_text());eps24=w24.episodes(raw,'train',idx)
    base=v25.load_model(ROOT/'models/terrain_residual_world_v25.npz');old,norm=w24.load_world(ROOT/'models/terrain_world_screen_v24.npz')
    tr,p=collect(cache,path,out/'train', 'train',workers);save_pairs(out/'train',p)
    heads={};train={}
    for a in VARIANTS:heads[a],train[a]=fit(base,eps24,p,a,out)
    # All candidates finalized before collecting test.
    te,q=collect(cache,path,out/'test','test',workers);save_pairs(out/'test',q)
    st,re,strata=metrics(base,old,norm,heads,te,q)
    # Predeclared state retention plus improvement beyond legacy/CV, and all
    # loaded/unloaded response gates at 4/8. No heldout candidate selection.
    gstate=all(st['response'][str(h)][k]<=min(1.05*st['v25'][str(h)][k],st['cv'][str(h)][k],st['v24'][str(h)][k]) for h in (1,4,8) for k in ('xy_mae_m','joint_mae_rad','orientation_mae_deg'))
    gres=all(re['response'][f'{h}_{i}'].get('n',0)>0 and re['response'][f'{h}_{i}']['response_joint_mae_rad']<re['v24'][f'{h}_{i}']['response_joint_mae_rad'] and (re['response'][f'{h}_{i}']['sign_accuracy'] or 0.)>=.65 for h in (4,8) for i in (0,1))
    numeric=all(r['numeric_valid'] for _,r,z in te) and not any(x[a]['statuses'][-1]=='NUMERICAL' for x in q for a in ('minus','plus'))
    report=dict(scope='frozen v25 base + bounded explicit contact/action residual, train-only actual response pairs, matched compute state-only/response, frozen before fresh heldout; no actor BPTT or intervention',seeds=SEEDS,perturbation_rad=DELTA,train_native=counts(tr,p),test_native=counts(te,q),training=train,test_state=st,test_response=re,test_response_strata=strata,state_gate=gstate,action_response_gate=gres,numeric_gate=numeric,qualified=gstate and gres and numeric,route_promotion=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2));print('final',report['train_native'],report['test_native'],gstate,gres,numeric,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.out,a.workers)
