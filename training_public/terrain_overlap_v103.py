# SPDX-License-Identifier: Apache-2.0
"""Native first-box overlap diagnostics, held-out short-horizon prediction,
and conditional matched full-course evaluation. Simulation only. No changes
to default policy, original course geometry, budgets or physical constraints.
Observational regression does not identify causal effects of commands.
"""
import argparse,json,lzma
from pathlib import Path
import numpy as np,torch
from training_public import terrain_entry_v100 as t
from training_public.terrain_motion_model_v11 import yaw,rot,LO,HI
v30,v27,v37,v32,v14=t.v30,t.v27,t.v37,t.v32,t.v14
H=5; DT=.02
SEEDS={split:{d:list(range(start+20*i,start+20*i+n)) for i,d in enumerate(t.DOMAINS)}
       for split,start,n in [('fit',103000,6),('validation',104000,4),('test',105000,8)]}
FIELDS=('time','x','y','yaw','vx','vy','yawrate','up','lo_x','hi_x','outer','inner','loaded','slip','nonfoot','cmd_x','cmd_y','cmd_yaw','prev_vy','prev_w','prev_cmd_y','prev_cmd_w','active')
F={k:i for i,k in enumerate(FIELDS)}
FEATURES=('vx','vy','yawrate','up','yaw','outer','inner','loaded','slip','nonfoot','cmd_x','cmd_y','cmd_yaw','prev_vy','prev_w','prev_cmd_y','prev_cmd_w')
STATE_FEATURES=tuple(k for k in FEATURES if 'cmd' not in k and k not in ('loaded','slip','nonfoot'))
C={'ridge':1.,'max_lateral_delta':.055,'risk_threshold':.025,'opposite_margin':.065,'min_upright':.9,'max_nonfoot':8.,'min_loaded':2,'max_slip':.35}
def eligible(z):
    return z[F['hi_x']]>=v30.FACE_X and z[F['lo_x']]<=v30.FACE_REAR and z[F['cmd_x']]>.30
def measure(e,c,prior):
    d=e.data;lo,hi,_,_=v30.state(e);psi=yaw(e);world=rot(psi)@c[:2]
    f,sl,nf,_=e.contact_probe.sample();load=f>5.
    z=[float(d.time),float(d.qpos[0]),float(d.qpos[1]),float(psi),float(d.qvel[0]),float(d.qvel[1]),float(d.qvel[5]),float(d.xmat[e.base,8]),float(lo[0]),float(hi[0]),float(lo[1]-v30.LANE[0]),float(v30.LANE[1]-hi[1]),int(load.sum()),float(max(sl[load],default=0.)),float(nf),float(world[0]),float(world[1]),float(c[2])]
    z+=([z[F['vy']],z[F['yawrate']],z[F['cmd_y']],z[F['cmd_yaw']]] if prior is None else [prior[F[k]] for k in ('vy','yawrate','cmd_y','cmd_yaw')])
    return z+[0]
def feature(z,names):
    return np.asarray(z)[[F[k] for k in names]]
def persist(z):
    # Constant root lateral velocity and conservative yaw expansion.
    vy,w=z[F['vy']],z[F['yawrate']]
    expansion=.5*(z[F['hi_x']]-z[F['lo_x']])*abs(np.sin(w*H*DT))
    return np.array([vy*H*DT-expansion,-vy*H*DT-expansion])
def predict(z,model):
    x=feature(z,model['features']);a=(x-model['mean'])/model['scale']
    return np.r_[1.,np.clip(a,-6,6)]@np.asarray(model['coef'])
def correction(c,z,model):
    if model is None or not eligible(z):return c.copy()
    if z[F['loaded']]<C['min_loaded'] or z[F['up']]<C['min_upright'] or z[F['nonfoot']]>C['max_nonfoot'] or z[F['slip']]>C['max_slip']:return c.copy()
    m=np.asarray(z)[[F['outer'],F['inner']]];p=m+predict(z,model)
    side=int(np.argmin(p));sign=1. if side==0 else -1.
    # Risk must agree with measured outward motion and existing inward demand.
    # No inference of action sensitivity from observational coefficients.
    if p[side]>=C['risk_threshold'] or m[1-side]<C['opposite_margin'] or sign*z[F['vy']]>=-.025 or sign*z[F['cmd_y']]<=0:return c.copy()
    world=rot(z[F['yaw']])@c[:2];delta=sign*C['max_lateral_delta']*float(np.clip((C['risk_threshold']-p[side])/.04,0,1))
    world[1]+=delta
    return np.clip(np.r_[rot(z[F['yaw']]).T@world,c[2]],LO,HI)
class Observer:
    def __init__(self,model):self.model=model;self.trace=[];self.prev=None
    def wrap(self,e,c,n,move):
        if n!=1:return move(e,c,n)
        z=measure(e,c,self.prev);new=correction(np.asarray(c),z,self.model);z[-1]=int(np.max(np.abs(c-new))>1e-12)
        self.trace.append(z);self.prev=z
        return move(e,new,n)
    def receipt(self):
        return dict(controls=len(self.trace),active=sum(z[-1] for z in self.trace),overlap=sum(eligible(z) for z in self.trace),trace=self.trace)
def worker(task):
    cache,ref,seed,domain,arm,split,model=task;torch.set_num_threads(1);obs=Observer(model if arm=='predictive' else None);actor=v32.load_actor(v37.WEIGHT)
    if split=='test':
        r=v37.worker((cache,ref,seed,domain,'recovery'),first_arm=lambda e:t.prefix(e,actor,obs))
    else:
        e,setup=v27.make_course(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.;start=e.data.qpos[:2].copy();st,trace,cmd=t.prefix(e,actor,obs)
        r=dict(seed=seed,domain=domain,terrain='fixed' if seed%2==0 else 'irregular',setup=setup,initial_xy=start.tolist(),first_status=st,status=st,success=st=='SUCCESS',numeric_valid=not e.numeric_invalid,native_substeps=e.substeps,final_xy=e.data.qpos[:2].tolist(),peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,peak_total_normal_N=e.sample_peak_total_force,first_feedback=e.first_v30_diag,first_trace=trace)
    r.update(arm=arm,split=split,entry=obs.receipt());return r
def samples(rows):
    out=[]
    for r in rows:
        if not r['numeric_valid'] or r['arm']!='frozen':continue
        tr=r['entry']['trace']
        for i,z in enumerate(tr[:-H]):
            if not eligible(z):continue
            future=tr[i+H]
            if abs(future[0]-z[0]-H*DT)>1e-6:continue
            target=np.asarray(future)[[F['outer'],F['inner']]]-np.asarray(z)[[F['outer'],F['inner']]]
            out.append((r['seed'],r['domain'],z,target))
    return out
def fit(rows,names):
    s=samples(rows);X=np.asarray([feature(z,names) for _,_,z,_ in s]);Y=np.asarray([y for *_,y in s]);mean=X.mean(0);scale=np.maximum(X.std(0),1e-5)
    X=np.c_[np.ones(len(X)),(X-mean)/scale];pen=np.eye(X.shape[1])*C['ridge'];pen[0,0]=0
    coef=np.linalg.solve(X.T@X+pen,X.T@Y)
    return dict(features=names,mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),samples=len(X),scenes=len({s[0] for s in s}))
def metrics(rows,models):
    s=samples(rows)
    def group(data):
        if not data:return {}
        y=np.asarray([y for *_,y in data]);m=np.asarray([[z[F['outer']],z[F['inner']]] for _,_,z,_ in data]);risk=np.min(y+m,axis=1)<C['risk_threshold'];out={}
        for name,model in models.items():
            p=np.asarray([persist(z) if model is None else predict(z,model) for _,_,z,_ in data]);prisk=np.min(p+m,axis=1)<C['risk_threshold'];err=np.abs(p-y)
            out[name]=dict(mae_m=err.mean(0).tolist(),scene_balanced_mae_m=float(np.mean([err[[x[0]==k for x in data]].mean() for k in set(x[0] for x in data)])),risk_tp=int((risk&prisk).sum()),risk_fp=int((~risk&prisk).sum()),risk_n=int(risk.sum()),samples=len(y),scenes=len(set(x[0] for x in data)))
        return out
    return {'all':group(s),**{d:group([x for x in s if x[1]==d]) for d in t.DOMAINS}}
def diagnosis(rows):
    out={}
    for d in t.DOMAINS:
        per=[]
        for r in rows:
            if r['domain']!=d or not r['numeric_valid'] or r['arm']!='frozen':continue
            a=np.asarray([z for z in r['entry']['trace'] if eligible(z)])
            if not len(a):continue
            v=a[:,F['vy']];c=a[:,F['cmd_y']];active=np.abs(c)>.04
            per.append(dict(seed=r['seed'],first_status=r['first_status'],overlap_controls=len(a),tracking_mae_mps=float(np.mean(abs(v-c))),opposite_sign_fraction=float(np.mean(v[active]*c[active]<0)) if active.any() else None,peak_slip_mps=float(np.max(a[:,F['slip']])),mean_loaded_slip_mps=float(np.mean(a[:,F['slip']])),max_yawrate_error=float(np.max(abs(a[:,F['yawrate']]-a[:,F['cmd_yaw']])))))
        out[d]=per
    return out
def qualify(m):
    a=m['all'];base=a['persistence'];full=a['full'];state=a['state']
    # Require held-out scene-balanced advantage over both baselines and no
    # aggregate loss in hazard true positives. No use of test in selection.
    return bool(full['scene_balanced_mae_m']<.95*min(base['scene_balanced_mae_m'],state['scene_balanced_mae_m']) and full['risk_tp']>=base['risk_tp'] and full['risk_fp']<=base['risk_fp'] and all(m[d] and m[d]['full']['scene_balanced_mae_m']<=1.10*m[d]['persistence']['scene_balanced_mae_m'] for d in t.DOMAINS))
def write(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def save(out,stage,rows):
    for i in range(0,len(rows),6):
        p=out/f'{stage}_{i//6:03d}.json.xz';p.write_bytes(lzma.compress(json.dumps(rows[i:i+6],separators=(',',':'),allow_nan=False).encode(),preset=3));assert p.stat().st_size<900000
    write(out/f'{stage}_summary.json',dict(n=len(rows),steps=sum(r['native_substeps'] for r in rows),valid=sum(r['numeric_valid'] for r in rows),diagnosis=diagnosis(rows),arms={a:t.metric([r for r in rows if r['arm']==a]) for a in sorted(set(r['arm'] for r in rows))}))
def tasks(cache,ref,split,arms,model=None):
    return [(cache,ref,s,d,a,split,model) for d,ss in SEEDS[split].items() for s in ss for a in arms]
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    fit_rows=t.batch(worker,tasks(cache,ref,'fit',('frozen',)),workers);save(out,'v103',fit_rows)
    models={'persistence':None,'state':fit(fit_rows,STATE_FEATURES),'full':fit(fit_rows,FEATURES)};write(out/'predictors.json',models)
    val=t.batch(worker,tasks(cache,ref,'validation',('frozen',)),workers);save(out,'v104',val)
    m=metrics(val,models);qualified=qualify(m);write(out/'v104_validation.json',dict(metrics=m,qualified=qualified))
    arms=('frozen','predictive') if qualified else ('frozen',)
    test=t.batch(worker,tasks(cache,ref,'test',arms,models['full']),workers);save(out,'v105',test)
    write(out/'v105_test.json',dict(metrics=metrics(test,models),candidate_admitted=qualified,decision=t.decision(test,'predictive') if qualified else None,promoted=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=t.ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=6);a=p.parse_args();cache=t.ensure_assets(a.cache);ref=t.fetch_reference(cache/'rough_reference_v04');run(cache,ref,a.out,a.workers)
