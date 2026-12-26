# SPDX-License-Identifier: Apache-2.0
"""Structured residual world model: physical velocity integration and explicit PD prior.
Fit only original v24 train episodes; fresh native heldout course and actual
bounded +/- joint-target response branches from identical integration states.
No policy optimization or online intervention.
"""
import argparse,fcntl,gzip,json,hashlib,lzma,io,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch,mujoco
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,STEP
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public import terrain_world_screen_v24 as w24
from training_public import terrain_goal_course_v21 as v21
from training_public.terrain_world_screen_pack_v24 import unpack
N=63;DT=.02;A=12;C=7;H=8
FRESH={d:list(range(25000+20*i,25002+20*i)) for i,d in enumerate(v21.DOMAINS)}
STATE=mujoco.mjtState.mjSTATE_INTEGRATION
DELTA=.04
MODELS=('persistence','cv','pd_prior','v24','structured')
def qmul(q,r):
    w,x,y,z=q.unbind(-1);a,b,c,d=r.unbind(-1)
    return torch.stack((w*a-x*b-y*c-z*d,w*b+x*a+y*d-z*c,w*c-x*d+y*a+z*b,w*d+x*c-y*b+z*a),-1)
def quat_step(q,ang):
    q=nn.functional.normalize(q,dim=-1);theta=torch.linalg.vector_norm(ang,dim=-1,keepdim=True)*DT
    # sin(theta/2)/norm(ang), stable at zero; MuJoCo free angular velocity local.
    coeff=.5*DT*torch.sinc(theta/(2*math.pi))
    dq=torch.cat((torch.cos(theta*.5),ang*coeff),-1)
    return nn.functional.normalize(qmul(q,dq),dim=-1)
def integ(s,vnext):
    v0=s[...,19:37];avg=.5*(v0+vnext)
    xyz=s[...,:3]+DT*avg[...,:3];q=quat_step(s[...,3:7],avg[...,3:6]);j=s[...,7:19]+DT*avg[...,6:]
    shift=xyz[...,:2]-s[...,:2]
    bounds=s[...,37:41]+torch.stack((shift[...,0],shift[...,0],shift[...,1],shift[...,1]),-1)
    upright=1.-2.*(q[...,1:2]**2+q[...,2:3]**2)
    return torch.cat((xyz,q,j,vnext,bounds,upright,s[...,42:]),-1)
def pd_velocity(s,a,kp,kd):
    v=s[...,19:37];dj=kp*(a-s[...,7:19])-kd*v[...,6:]
    return torch.cat((v[...,:6],v[...,6:]+dj),-1)
def fit_prior(x,a,y):
    v=x[:,25:37];dv=y[:,25:37]-v;kp=[];kd=[]
    for i in range(12):
        X=np.c_[a[:,i]-x[:,7+i],-v[:,i]]
        c=np.linalg.solve(X.T@X+np.eye(2)*.1,X.T@dv[:,i]);kp.append(np.clip(c[0],0,4));kd.append(np.clip(c[1],0,1.))
    return np.asarray(kp,np.float32),np.asarray(kd,np.float32)
class ResidualWorld(nn.Module):
    def __init__(self,norm):
        super().__init__()
        for k,val in norm.items():self.register_buffer(k,torch.as_tensor(val,dtype=torch.float32))
        self.net=nn.Sequential(nn.Linear(N+A+C,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,44))
    def forward(self,s,a,c):
        z=self.net(torch.cat(((s-self.xm)/self.xs,(a-self.am)/self.as_,(c-self.cm)/self.cs),-1))
        v=pd_velocity(s,a,self.kp,self.kd)+self.dvscale*torch.tanh(z[...,:18])
        k=integ(s,v);bounds=k[...,37:41]+self.auxscale[:4]*torch.tanh(z[...,18:22])
        # Preserve ordered body AABB coordinates in predictions.
        bx=torch.stack((torch.minimum(bounds[...,0],bounds[...,1]),torch.maximum(bounds[...,0],bounds[...,1]),torch.minimum(bounds[...,2],bounds[...,3]),torch.maximum(bounds[...,2],bounds[...,3])),-1)
        f=k[...,42:]+self.auxscale[4:]*torch.tanh(z[...,22:43])
        # Physical nonnegativity of log normal load, tangential slip and snag.
        mask=self.nonneg
        f=torch.where(mask>0,torch.clamp(f,min=0.),f)
        return torch.cat((k[...,:37],bx,k[...,41:42],f),-1),z[...,43]
    def predict(self,s,a,c):
        with torch.no_grad():
            ss,l=self(torch.as_tensor(s,dtype=torch.float32),torch.as_tensor(a,dtype=torch.float32),torch.as_tensor(c,dtype=torch.float32))
        return ss.numpy(),torch.sigmoid(l).numpy()
def fit(eps,out,updates=1400):
    torch.set_num_threads(1);torch.manual_seed(2501);rng=np.random.default_rng(2501)
    valid=[z for _,r,z in eps if r['numeric_valid']]
    x=np.concatenate([z['state'][:-1][z['elapsed']==DECIMATION] for z in valid]);y=np.concatenate([z['state'][1:][z['elapsed']==DECIMATION] for z in valid]);a=np.concatenate([z['action'][z['elapsed']==DECIMATION] for z in valid]);c=np.concatenate([np.repeat(z['condition'][None],sum(z['elapsed']==DECIMATION),axis=0) for z in valid])
    kp,kd=fit_prior(x,a,y);tt=lambda q:torch.as_tensor(q,dtype=torch.float32)
    prior=pd_velocity(tt(x),tt(a),tt(kp),tt(kd));base=integ(tt(x),prior).numpy()
    norm={'kp':kp,'kd':kd,'xm':x.mean(0),'xs':np.maximum(x.std(0),.02),'am':a.mean(0),'as_':np.maximum(a.std(0),.02),'cm':c.mean(0),'cs':np.maximum(c.std(0),.02),
          'dvscale':np.maximum((y[:,19:37]-prior.numpy()).std(0)*3.,.04),
          'auxscale':np.maximum(np.c_[y[:,37:41]-base[:,37:41],y[:,42:]-base[:,42:]].std(0)*3.,.02),'nonneg':np.r_[np.tile([1,1,1,0,0],4),1].astype(np.float32)}
    net=ResidualWorld(norm);opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.0001)
    win=[];risks=[]
    for z in valid:
        for i in range(len(z['action'])-3):
            if np.all(z['elapsed'][i:i+4]==DECIMATION):win.append((z,i));risks.append(int(np.any(z['risk'][i:i+8]>0)))
    pos=np.flatnonzero(risks);neg=np.flatnonzero(np.asarray(risks)==0);scale=tt(norm['xs']);curve=[]
    # Stronger measured root/joint/velocity error weighting to avoid all-feature
    # loss being dominated by rare contact magnitude outliers.
    weights=torch.ones(N);weights[:3]=3.;weights[7:19]=2.;weights[19:37]=1.5
    for k in range(updates):
        ix=np.r_[rng.choice(neg,96),rng.choice(pos,32)] if len(pos) else rng.integers(len(win),size=128)
        zz=[win[i] for i in ix];s=tt([z['state'][j:j+5] for z,j in zz]);act=tt([z['action'][j:j+4] for z,j in zz]);co=tt([z['condition'] for z,j in zz]);yr=tt([risks[i] for i in ix]);pred=s[:,0];loss=0;logits=[]
        for j in range(4):
            pred,l=net(pred,act[:,j],co);err=(pred-s[:,j+1])/scale
            # Training states use continuous native quaternion representation;
            # geodesic sign-invariant angle is evaluated separately.
            loss+=nn.functional.smooth_l1_loss(err*weights,torch.zeros_like(err));logits.append(l)
        loss=loss/4+.20*nn.functional.binary_cross_entropy_with_logits(torch.max(torch.stack(logits),0).values,yr)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if k%100==0 or k==updates-1:curve.append([k+1,float(loss.detach())]);print('fit',curve[-1],flush=True)
    p=out/'terrain_residual_world_v25.npz';np.savez_compressed(p,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
    return net,dict(updates=updates,train_episodes=len(valid),native_full_controls=len(x),windows_4=len(win),unsafe_windows=len(pos),loss=curve,kp=kp.tolist(),kd=kd.tolist(),checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def load_model(path):
    with np.load(path,allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    norm={k:w[k] for k in ('kp','kd','xm','xs','am','as_','cm','cs','dvscale','auxscale','nonneg')}
    m=ResidualWorld(norm);m.load_state_dict({k:torch.from_numpy(a) for k,a in w.items()});m.eval()
    if not all(np.isfinite(a).all() for a in w.values()):raise ValueError('nonfinite checkpoint')
    return m
def models(new,old,oldnorm):
    def tt(x):return torch.as_tensor(x,dtype=torch.float32)
    def cv(s,a,c):return integ(tt(s),tt(s)[...,19:37]).numpy()
    def pd(s,a,c):return integ(tt(s),pd_velocity(tt(s),tt(a),new.kp,new.kd)).numpy()
    def legacy(s,a,c):
        with torch.no_grad():q,l=old(tt((s-oldnorm['xm'])/oldnorm['xs']),tt((a-oldnorm['am'])/oldnorm['as']),tt((c-oldnorm['cm'])/oldnorm['cs']))
        return q.numpy()*oldnorm['xs']+oldnorm['xm']
    return {'persistence':lambda s,a,c:s.copy(),'cv':cv,'pd_prior':pd,'v24':legacy,'structured':lambda s,a,c:new.predict(s,a,c)[0]}
def qerr(a,b):
    a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12);b=b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-12)
    return np.degrees(2*np.arccos(np.clip(np.abs(np.sum(a*b,axis=-1)),0,1)))
def evaluate(eps,mods):
    x=[];actions=[];conds=[];truth=[]
    for _,r,z in eps:
        if not r['numeric_valid']:continue
        for i in range(0,len(z['action'])-7,4):
            if np.all(z['elapsed'][i:i+8]==DECIMATION):x.append(z['state'][i]);actions.append(z['action'][i:i+8]);conds.append(z['condition']);truth.append(z['state'][i+1:i+9])
    x=np.asarray(x,np.float32);actions=np.asarray(actions,np.float32);conds=np.asarray(conds,np.float32);truth=np.asarray(truth,np.float32);contact=x[:,42:62:5]>np.log(6.);jmask=np.repeat(contact,3,axis=1);out={}
    for name,fn in mods.items():
        s=x.copy();q={}
        for i in range(8):
            s=fn(s,actions[:,i],conds)
            if i+1 in (1,4,8):
                t=truth[:,i];err=np.abs(s-t);j=err[:,7:19];loads=s[:,42:62:5]>np.log(6.);true=t[:,42:62:5]>np.log(6.)
                q[str(i+1)]=dict(n=len(s),xy_mae_m=float(err[:,:2].mean()),z_mae_m=float(err[:,2].mean()),joint_mae_rad=float(j.mean()),contact_joint_mae_rad=float(j[jmask].mean()),swing_joint_mae_rad=float(j[~jmask].mean()),orientation_mae_deg=float(qerr(s[:,3:7],t[:,3:7]).mean()),velocity_mae=float(err[:,19:37].mean()),log_load_mae=float(err[:,42:62:5].mean()),contact_accuracy=float(np.mean(loads==true)),contact_recall=float(np.sum(loads&true)/max(1,np.sum(true))),contact_precision=float(np.sum(loads&true)/max(1,np.sum(loads))))
        out[name]=q
    return out
class Recorder(w24.Recorder):
    def __init__(self,*a,**k):super().__init__(*a,**k);self.snaps=[]
    def domain_reset(self,seed,domain):
        s=super().domain_reset(seed,domain);self.snaps=[];return s
    def advance(self):
        if self.ready and len(self.actions)>=20 and (len(self.actions)-20)%75==0 and len(self.snaps)<5:
            a=np.empty(mujoco.mj_stateSize(self.model,STATE));mujoco.mj_getState(self.model,self.data,a,STATE)
            self.snaps.append(dict(control=len(self.actions),integration=a,reference_last=self.reference_last.copy(),last=self.last.copy(),cmd=self.cmd.copy()))
        return super().advance()
def restore(e,s):
    mujoco.mj_setState(e.model,e.data,s['integration'],STATE);mujoco.mj_forward(e.model,e.data)
    a=np.empty_like(s['integration']);mujoco.mj_getState(e.model,e.data,a,STATE)
    assert np.array_equal(a,s['integration'])
    e.reference_last=s['reference_last'].copy();e.last=s['last'].copy();e.cmd=s['cmd'].copy()
def motor(e,target):
    m,d=e.model,e.data;peak=0.;edge=0.;n=0;status='RUNNING';warnings=int(sum(q.number for q in d.warning))
    for _ in range(DECIMATION):
        v=d.qvel[e.va];tau=25*(target-d.qpos[e.qa])-.5*v;eff=RC['actuator_effort_limit_Nm'];lim=RC['actuator_velocity_limit_rad_s']
        lo=np.clip(-eff*(1+v/lim),-eff,0.);hi=np.clip(eff*(1-v/lim),0.,eff)
        d.ctrl[e.aids]=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[e.aids,0],m.actuator_ctrlrange[e.aids,1])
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
    return status,n,float(peak),float(edge)
def pair(e,s,acts,cond,leg,loaded):
    ix=3*leg+1;branches=[]
    for sign in (-1,1):
        restore(e,s);initial=w24.features(e);actions=[];states=[initial];elapsed=[];statuses=[];peak=0.;edge=0.
        for a in acts:
            target=np.asarray(a,float).copy();target[ix]+=sign*DELTA;target=np.clip(target,e.lo_lim,e.hi_lim)
            st,n,p,q=motor(e,target);actions.append(target.copy());states.append(w24.features(e));elapsed.append(n);statuses.append(st);peak=max(peak,p);edge=max(edge,q)
            if st!='RUNNING':break
        branches.append(dict(state=np.asarray(states,np.float32),action=np.asarray(actions,np.float64),elapsed=np.asarray(elapsed,np.int16),statuses=statuses,peak_normal_N=peak,peak_edge_m=edge))
    assert np.array_equal(branches[0]['state'][0],branches[1]['state'][0])
    return dict(control=s['control'],leg=leg,joint=ix,loaded=loaded,condition=cond,integration=s['integration'],reference_last=s['reference_last'],last=s['last'],cmd=s['cmd'],minus=branches[0],plus=branches[1])
def collect_one(item):
    cache,path,seed,domain,arm=item;torch.set_num_threads(1);holder=[];orig=v21.CourseProbe
    class R(Recorder):
        def __init__(self,*a,**k):super().__init__(*a,**k);holder.append(self)
    v21.CourseProbe=R
    try:r=v21.worker(item)
    finally:v21.CourseProbe=orig
    e=holder[0];s=np.asarray(e.record_states,np.float32);a=np.asarray(e.actions,np.float32);elapsed=np.asarray(e.elapsed,np.int16);err=np.asarray(e.internal,np.int8);setup=r['setup'];gid=e.terrain_ids[2]
    assert len(s)>0 and np.array_equal(s[:-1,1],s[1:,0]) and sum(elapsed)==r['native_substeps']
    cond=np.array([setup['friction_scale'],setup['mass_scale'],setup['strip_height_scale'],*e.model.geom_pos[gid,:2],*e.model.geom_size[gid,:2]],np.float32)
    data=dict(state=np.concatenate([s[:,0],s[-1:,1]]),action=a,elapsed=elapsed,risk=err,cmd=np.asarray(e.commands,np.float32),condition=cond);pairs=[]
    if r['numeric_valid']:
        for snap in e.snaps:
            k=snap['control']
            if k+H>len(a) or not np.all(elapsed[k:k+H]==DECIMATION):continue
            restore(e,snap);f,_=e.foot_info();loads=f[:,0]>5.
            # Deterministic target leg by actual loaded/unloaded state; no
            # outcome-based selection. Both branches retain all actual stops.
            for loaded in (True,False):
                ix=np.flatnonzero(loads==loaded)
                if len(ix):pairs.append(pair(e,snap,a[k:k+H],cond,int(ix[0]),loaded))
    return r,data,pairs
def pair_metrics(pairs,mods):
    result={}
    for name,fn in mods.items():
        q={}
        for h in (1,4,8):
            for loaded in (True,False):
                valid=[p for p in pairs if p['loaded']==loaded and len(p['minus']['action'])>=h and len(p['plus']['action'])>=h and np.all(p['minus']['elapsed'][:h]==DECIMATION) and np.all(p['plus']['elapsed'][:h]==DECIMATION)]
                if not valid:q[f'{h}_{int(loaded)}']=dict(n=0);continue
                x=np.array([p['minus']['state'][0] for p in valid]);c=np.array([p['condition'] for p in valid]);am=np.array([p['minus']['action'][:h] for p in valid],np.float32);ap=np.array([p['plus']['action'][:h] for p in valid],np.float32);sm=x.copy();sp=x.copy()
                for k in range(h):sm=fn(sm,am[:,k],c);sp=fn(sp,ap[:,k],c)
                tm=np.array([p['minus']['state'][h] for p in valid]);tp=np.array([p['plus']['state'][h] for p in valid]);ix=np.array([7+p['joint'] for p in valid]);rr=np.arange(len(ix));actual=(tp-tm)[rr,ix];pred=(sp-sm)[rr,ix];eligible=np.abs(actual)>1e-4
                q[f'{h}_{int(loaded)}']=dict(n=len(valid),response_joint_mae_rad=float(np.mean(np.abs(pred-actual))),response_xy_mae_m=float(np.mean(np.abs((sp-sm)[:,:2]-(tp-tm)[:,:2]))),sign_eligible=int(sum(eligible)),sign_accuracy=float(np.mean(np.sign(pred[eligible])==np.sign(actual[eligible]))) if np.any(eligible) else None,mean_actual_abs_response_rad=float(np.mean(np.abs(actual))),mean_pred_abs_response_rad=float(np.mean(np.abs(pred))))
        result[name]=q
    return result
def save_pairs(out,pairs):
    # Exact native per-pair arrays, variable terminal lengths retained in
    # individually indexed NPZ entries grouped in XZ shards.
    groups=[];entries=[];current=[];size=0
    def flush():
        nonlocal current,size
        if not current:return
        p=out/f'pairs_{len(groups):02}.bin.xz';raw=b''.join(b for _,b in current);z=lzma.compress(raw,preset=6);assert len(z)<900000;p.write_bytes(z);off=0
        groups.append(dict(file=p.name,sha256=hashlib.sha256(z).hexdigest(),raw_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(z)))
        for i,b in current:entries[i].update(part=p.name,offset=off,length=len(b),sha256=hashlib.sha256(b).hexdigest());off+=len(b)
        current=[];size=0
    for i,p in enumerate(pairs):
        d={k:p[k] for k in ('condition','integration','reference_last','last','cmd')}
        for arm in ('minus','plus'):
            for k in ('state','action','elapsed'):d[arm+'_'+k]=p[arm][k]
        buf=io.BytesIO();np.savez_compressed(buf,**d);b=buf.getvalue()
        if size+len(b)>840000:flush()
        entries.append({k:p[k] for k in ('episode','control','leg','joint','loaded')}|{arm:{k:p[arm][k] for k in ('statuses','peak_normal_N','peak_edge_m')} for arm in ('minus','plus')})
        current.append((i,b));size+=len(b)
    flush();(out/'pairs_index.json').write_text(json.dumps(dict(parts=groups,entries=entries),indent=2))
def run(cache,path,out,workers):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);raw=out/'v24_raw';unpack(ROOT/'evidence/world_screen_v24',raw);index=json.loads((raw/'index.json').read_text());train=w24.episodes(raw,'train',index)
    new,train_stats=fit(train,out);old,norm=w24.load_world(ROOT/'models/terrain_world_screen_v24.npz');mods=models(new,old,norm)
    report=dict(scope='physics-structured known-action native world dynamics; v24 heldout diagnostic already seen; fresh course/response holdout frozen before collection; no actor BPTT or online intervention',train=train_stats,fresh_seeds=FRESH,perturbation_rad=DELTA,models=MODELS,diagnostic={s:evaluate(w24.episodes(raw,s,index),mods) for s in ('validation','test')})
    fresh=out/'fresh';fresh.mkdir();records={};pairs=[];eps=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[(cache,path,s,d,a) for d,ss in FRESH.items() for s in ss for a in ('baseline','v18')]
        for r,z,pp in pool.map(collect_one,tasks):
            key=f"fresh_{r['seed']}_{r['arm']}";p=fresh/(key+'.npz');np.savez_compressed(p,**z);records[key]=dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),receipt=r);eps.append((key,r,z))
            for q in pp:q['episode']=key
            pairs.extend(pp);print('fresh',key,r['status'],len(z['action']),len(pp),flush=True)
    (fresh/'index.json').write_text(json.dumps(records,separators=(',',':')))
    report['fresh']=evaluate(eps,mods);report['pair_response']=pair_metrics(pairs,mods)
    report['native']=dict(courses=len(eps),numeric_valid=sum(r['numeric_valid'] for _,r,z in eps),native_substeps=sum(r['native_substeps'] for _,r,z in eps),pair_count=len(pairs),pair_substeps=sum(int(np.sum(p[arm]['elapsed'])) for p in pairs for arm in ('minus','plus')),pair_stops={k:sum(p[arm]['statuses'][-1]==k for p in pairs for arm in ('minus','plus')) for k in ('RUNNING','NUMERICAL','CONTACT','BODY_CLEARANCE_EXIT','FALL')},loaded_pairs=sum(p['loaded'] for p in pairs))
    # Strict qualification: better or equal state/response error than
    # kinematic and legacy on every stated horizon/contact stratum.
    x=report['fresh'];p=report['pair_response'];gstate=all(x['structured'][str(h)][k]<=min(x['cv'][str(h)][k],x['v24'][str(h)][k]) for h in (1,4,8) for k in ('xy_mae_m','joint_mae_rad','orientation_mae_deg'))
    gres=all(p['structured'][f'{h}_{i}'].get('n',0)>0 and p['structured'][f'{h}_{i}']['response_joint_mae_rad']<min(p['persistence'][f'{h}_{i}']['response_joint_mae_rad'],p['v24'][f'{h}_{i}']['response_joint_mae_rad']) and (p['structured'][f'{h}_{i}']['sign_accuracy'] or 0.)>=.65 for h in (4,8) for i in (0,1))
    report['state_gate']=gstate;report['action_response_gate']=gres;report['qualified']=gstate and gres;report['route_promotion']=False
    save_pairs(out,pairs);(out/'summary.json').write_text(json.dumps(report,indent=2));print('final',report['native'],report['state_gate'],report['action_response_gate'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.out,a.workers)
