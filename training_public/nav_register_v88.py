# SPDX-License-Identifier: Apache-2.0
"""Bounded observation-only local scan registration experiment."""
import argparse,gzip,json,math
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_drift_v85 as v85,nav_censor_v82 as v82
from training_public import nav_v01 as old,nav_v03 as v3,nav_memory_v64 as v64,nav_clearance_v70 as v70
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session

GROUPS={'development':list(range(88000,88008)),'test':list(range(90000,90016))+[90102,90106,90110,90114]}
DOMAINS=v85.DOMAINS
MODES=('frozen','registered')
CONF={'interval_ticks':10,'keyframes':3,'max_range':3.68,'max_gap_m':.35,'min_segment_m':.045,'max_match_m':.22,'min_points':12,'min_eigenvalue':.035,'max_condition':60.,'huber_m':.06,'max_translation_m':.08,'max_rotation_rad':.04,'prior_weight':.08,'gain':.65,'min_improvement_m':.001,'max_rms_m':.12}
def rot(yaw):
    c,s=math.cos(yaw),math.sin(yaw);return np.array([[c,-s],[s,c]])
def points(scan):
    d=np.asarray(scan);angles=old.ANG if len(d)==72 else np.arange(len(d))*2*np.pi/len(d);p=np.stack([np.cos(angles)*d+old.CFG['sensor_origin_forward_m'],np.sin(angles)*d],axis=1)
    valid=np.isfinite(d)&(d>.009)&(d<CONF['max_range'])
    return p,valid
def segments(scan,pos,yaw):
    p,valid=points(scan);p=p@rot(yaw).T+pos
    q=np.roll(p,-1,axis=0);length=np.linalg.norm(q-p,axis=1)
    good=valid&np.roll(valid,-1)&(length>=CONF['min_segment_m'])&(length<=CONF['max_gap_m'])
    return np.stack([p[good],q[good]],axis=1)
def register(scan,pos,yaw,ref,projected=False):
    """One robust point-to-line step, with unobservable/poor matches rejected."""
    if not len(ref):return np.zeros(3),dict(reason='no_reference',n=0)
    p,v=points(scan);z=p[v]@rot(yaw).T;world=z+pos
    if len(world)<CONF['min_points']:return np.zeros(3),dict(reason='few_points',n=len(world))
    a=ref[:,0];edge=ref[:,1]-a;l2=np.sum(edge*edge,axis=1)
    diff=world[:,None,:]-a[None,:,:]
    t=np.clip(np.sum(diff*edge,axis=2)/l2,0.,1.)
    proj=a[None,:,:]+t[:,:,None]*edge[None,:,:]
    ds=np.sum((world[:,None,:]-proj)**2,axis=2);ix=ds.argmin(axis=1)
    d=np.sqrt(ds[np.arange(len(world)),ix]);u=t[np.arange(len(world)),ix]
    ok=(d<=CONF['max_match_m'])&(u>.03)&(u<.97)
    n=int(ok.sum())
    if n<CONF['min_points']:return np.zeros(3),dict(reason='few_correspondences',n=n)
    ix=ix[ok];z=z[ok];w=world[ok];e=edge[ix];normal=np.stack([-e[:,1],e[:,0]],axis=1)/np.sqrt(l2[ix])[:,None]
    residual=np.sum((w-a[ix])*normal,axis=1)
    J=np.c_[normal,np.sum(np.stack([-z[:,1],z[:,0]],axis=1)*normal,axis=1)]
    weight=np.minimum(1.,CONF['huber_m']/np.maximum(np.abs(residual),1e-8))
    H=J.T@(weight[:,None]*J)/n;g=J.T@(weight*residual)/n
    vals=np.linalg.eigvalsh(H);rms=float(np.sqrt(np.mean(residual**2)));record=dict(n=n,rms_before=rms,eigenvalues=vals.tolist())
    if projected:
        # Restrict corrections to the well-conditioned eigenspace under the
        # same thresholds as the original all-axis gate. Weak increments
        # retain the odometry prior instead of estimating unobservable motion.
        eig,vec=np.linalg.eigh(H)
        strong=eig>=max(CONF['min_eigenvalue'],float(eig[-1])/CONF['max_condition'])
        basis=vec[:,strong];rank=int(strong.sum())
        record.update(observable_rank=rank,observability_threshold=float(max(CONF['min_eigenvalue'],float(eig[-1])/CONF['max_condition'])))
        if rank==0:return np.zeros(3),dict(record,reason='degenerate')
    elif vals[0]<CONF['min_eigenvalue'] or vals[-1]/max(vals[0],1e-12)>CONF['max_condition']:
        return np.zeros(3),dict(record,reason='degenerate')
    if rms>CONF['max_rms_m']:return np.zeros(3),dict(record,reason='high_residual')
    if projected and rank<3:
        delta=-(basis@((basis.T@g)/(eig[strong]+CONF['prior_weight'])))*CONF['gain']
        record['weak_component_norm']=float(np.linalg.norm(vec[:,~strong].T@delta))
    else:
        delta=-np.linalg.solve(H+CONF['prior_weight']*np.eye(3),g)*CONF['gain']
        if projected:record['weak_component_norm']=0.
    if np.linalg.norm(delta[:2])>CONF['max_translation_m'] or abs(delta[2])>CONF['max_rotation_rad']:
        return np.zeros(3),dict(record,reason='unbounded',proposal=delta.tolist())
    new=(z@rot(delta[2]).T+pos+delta[:2]-a[ix])*normal
    after=float(np.sqrt(np.mean(np.sum(new,axis=1)**2)))
    record.update(rms_after=after,proposal=delta.tolist())
    if rms-after<CONF['min_improvement_m']:return np.zeros(3),dict(record,reason='no_improvement')
    return delta,dict(record,reason='accepted')
class Localizer:
    def __init__(self,tracker,enabled):
        self.tracker=tracker;self.enabled=enabled;self.tick=0;self.prev=None;self.prev_yaw=None
        self.pos=None;self.yaw=None;self.frames=deque(maxlen=CONF['keyframes']);self.receipt=[];self.samples=[];self.register_fn=register
    def __call__(self,scan,pos,yaw,goal,proposal):
        if self.prev is None:self.pos=pos.copy();self.yaw=yaw
        elif self.enabled:
            self.pos+=rot(old.wrap(self.yaw-self.prev_yaw))@(pos-self.prev)
            self.yaw=float(old.wrap(self.yaw+old.wrap(yaw-self.prev_yaw)))
        else:self.pos=pos.copy();self.yaw=yaw
        if self.tick%CONF['interval_ticks']==0:
            delta=np.zeros(3)
            if self.enabled and self.frames:
                delta,record=self.register_fn(scan,self.pos,self.yaw,np.concatenate(list(self.frames),axis=0))
                self.pos+=delta[:2];self.yaw=float(old.wrap(self.yaw+delta[2]))
            else:record=dict(reason='initial' if self.enabled else 'disabled',n=0)
            self.receipt.append(dict(tick=self.tick,**record,applied=delta.tolist()))
            if self.enabled:self.frames.append(segments(scan,self.pos,self.yaw))
        self.samples.append([self.tick,pos.tolist(),yaw,self.pos.tolist(),self.yaw])
        self.prev=pos.copy();self.prev_yaw=yaw;self.tick+=1
        return self.tracker(scan,self.pos.copy(),self.yaw,goal,proposal)
class Audit:
    """Only diagnostics; never shared with the localizer or controller."""
    def __init__(self):self.samples=[]
    def __call__(self,clean,noisy,drop,pos,yaw):self.samples.append([pos.tolist(),yaw])
def family(seed):
    boxes,goal=v64.family(seed);boxes=boxes.copy()
    if seed>=90100:
        boxes[:,3]=.40
        return boxes,goal,'feasible_stagger_control'
    return boxes,goal,('compact','U','stagger','L')[seed%4]
def native(job):
    cache,ls,rs,domain,mode=job;torch.set_num_threads(1)
    boxes,goal,kind=family(ls);name=f'v88_{domain}_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal)
    tracker=v82.CensorTracker('censor');loc=Localizer(tracker,mode=='registered')
    noise,drop,drift=DOMAINS[domain];wrapper=v85.Drift(loc,drift,v85.drift_sign(ls));audit=Audit();receipt={}
    row=old.rollout(m,policy_session(Path(cache)),None,name,rs,'heuristic',goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=wrapper,physics_receipt=receipt,range_observer=audit)
    assert len(audit.samples)==len(loc.samples)
    # Offline, compare against unperturbed integrated odometry, not physical truth.
    raw=np.array([np.linalg.norm(np.array(s[1])-a[0]) for s,a in zip(loc.samples,audit.samples)])
    corrected=np.array([np.linalg.norm(np.array(s[3])-a[0]) for s,a in zip(loc.samples,audit.samples)])
    yr=np.array([abs(old.wrap(s[2]-a[1])) for s,a in zip(loc.samples,audit.samples)])
    yc=np.array([abs(old.wrap(s[4]-a[1])) for s,a in zip(loc.samples,audit.samples)])
    row.update(mode=mode,domain=domain,layout_seed=ls,family=kind,range_noise_m=noise,range_dropout=drop,drift_enabled=drift,drift_sign=wrapper.sign,**receipt,offline_clearance_path_m=v70.offline_path(boxes,goal,v64.start_pose(rs),v70.CONF['hard_radius_m']))
    row['localizer']=dict(raw_terminal_m=float(raw[-1]),corrected_terminal_m=float(corrected[-1]),raw_mean_m=float(raw.mean()),corrected_mean_m=float(corrected.mean()),raw_terminal_yaw=float(yr[-1]),corrected_terminal_yaw=float(yc[-1]),decisions=dict(Counter(x['reason'] for x in loc.receipt)),attempts=loc.receipt,samples=loc.samples,original_estimate=audit.samples)
    row['planner']=dict(executed=dict(tracker.executed),geometry=v82.geometry_audit(tracker.map_samples,boxes),plans=tracker.plans,no_path=tracker.no_path)
    print(domain,mode,ls,row['status'],row['native_steps'],row['localizer']['decisions'],flush=True);return row
def summarize(rows):
    out={}
    for d in DOMAINS:
        sub=[x for x in rows if x['domain']==d];stats={}
        for m in MODES:
            r=[x for x in sub if x['mode']==m];c=Counter();g=Counter();decision=Counter()
            for x in r:c.update(x['planner']['executed']);g.update(x['planner']['geometry']);decision.update(x['localizer']['decisions'])
            stats[m]=dict(n=len(r),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),status=dict(Counter(x['status'] for x in r)),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),goal_by_family={f:sum(x['success'] for x in r if x['family']==f) for f in sorted(set(x['family'] for x in r))},goal_stop_timeouts=sum(x['status']=='TIMEOUT' and x['planner']['executed'].get('goal_stop',0)>0 for x in r),mean_goal_error=float(np.mean([x['goal_error_m'] for x in r])),executed=dict(c),geometry=dict(g),registration=dict(decision),**{key:float(np.mean([x['localizer'][key] for x in r])) for key in ('raw_terminal_m','corrected_terminal_m','raw_mean_m','corrected_mean_m','raw_terminal_yaw','corrected_terminal_yaw')})
        a={x['layout_seed']:x for x in sub if x['mode']=='frozen'};b={x['layout_seed']:x for x in sub if x['mode']=='registered'}
        stats['paired_wins']=[s for s in sorted(a) if b[s]['success'] and not a[s]['success']]
        stats['paired_losses']=[s for s in sorted(a) if a[s]['success'] and not b[s]['success']]
        out[d]=stats
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--group',choices=GROUPS,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    seeds=GROUPS[a.group];jobs=[(str(cache),ls,ls+1200,d,m) for d in DOMAINS for ls in seeds for m in MODES]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    for d in DOMAINS:
        for i in range(0,len(seeds),5):
            sub=[x for x in rows if x['domain']==d and x['layout_seed'] in seeds[i:i+5]]
            (a.out/f'{a.group}_{d}_{i//5}.json.gz').write_bytes(gzip.compress((json.dumps(sub,separators=(',',':'),allow_nan=False)+'\n').encode(),mtime=0))
    (a.out/f'{a.group}_summary.json').write_text(json.dumps(dict(config=CONF,domains=DOMAINS,seeds=seeds,results=summarize(rows),promoted=False),indent=2)+'\n')
if __name__=='__main__':main()
