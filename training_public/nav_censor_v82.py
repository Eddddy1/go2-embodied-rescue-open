# SPDX-License-Identifier: Apache-2.0
"""Censored range-map evidence, simulation audit and paired route verification."""
import argparse,gzip,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_clearance_v70 as v70,nav_throughput_v76 as v76
from training_public import nav_memory_v64 as v64
from training_public import nav_v01 as old,nav_v03 as v3
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
GROUPS={'development':list(range(82000,82008)),'validation':list(range(83000,83008)),'test':list(range(84000,84016))+[84102,84106,84110,84114]}
DOMAINS={'nominal':(.025,.025),'extreme':(.08,.20)}
MODES=('frozen','censor','censor_unknown')
CONF={'old_cap_m':3.85,'new_cap_m':3.68,'sentinel_m':4.,'map_far_proxy_m':.20,'sample_every':20,'unchanged_guard_m':.48,'unchanged_map_radius_m':.55}
def family(seed):
    boxes,goal=v64.family(seed);boxes=boxes.copy()
    if seed>=84100:
        boxes[:,3]=.40
        return boxes,goal,'feasible_stagger_control'
    return boxes,goal,('compact','U','stagger','L')[seed%4]
class RayAudit:
    """Receives independent copies for offline accounting; never passed to controller."""
    def __init__(self):
        self.counts=Counter();self.samples=[];self.tick=0
    def __call__(self,clean,noisy,drop,pos,yaw):
        self.tick+=1;sent=clean>=3.999999;actual=~sent;near=clean<3.;a=(noisy<CONF['old_cap_m'])&(noisy>.009);b=(noisy<CONF['new_cap_m'])&(noisy>.009)
        d={'rays':len(clean),'sentinel':int(sent.sum()),'dropped':int(drop.sum()),'true_hit':int(actual.sum()),'true_near_hit':int(near.sum()),'sentinel_old_hit':int((sent&a).sum()),'sentinel_new_hit':int((sent&b).sum()),'true_old_hit':int((actual&a).sum()),'true_new_hit':int((actual&b).sum()),'near_old_hit':int((near&a).sum()),'near_new_hit':int((near&b).sum())}
        self.counts.update(d)
        if self.tick<=2 or self.tick%CONF['sample_every']==0:self.samples.append(dict(tick=self.tick,clean=clean.tolist(),noisy=noisy.tolist(),drop=drop.astype(int).tolist(),xy=pos.tolist(),yaw=yaw,counts=d))
class CensorTracker(v76.Throughput):
    def __init__(self,mode):
        super().__init__(True,True);self.mode=mode;self.map_samples=[]
    def update(self,scan,pos,yaw):
        if self.mode=='frozen':super().update(scan,pos,yaw)
        elif self.mode=='censor':
            # Change only occupancy input, not raw live guard, direction, or speed guard.
            z=scan.copy();z[z>=CONF['new_cap_m']]=4.;super().update(z,pos,yaw)
        else:
            # Same occupancy machinery and hit scoring, but do not carve ambiguous beams.
            ang=old.ANG+yaw;dirs=np.stack([np.cos(ang),np.sin(ang)],axis=1);origin=pos+old.CFG['sensor_origin_forward_m']*np.array([np.cos(yaw),np.sin(yaw)])
            good=np.isfinite(scan)&(scan<CONF['new_cap_m'])&(scan>.009);dist=np.minimum(scan,4.);steps=np.arange(.05,4.,.08)
            pts=origin+dirs[:,None,:]*steps[None,:,None];cells=np.floor((pts-np.array([old.BOUNDS[0],old.BOUNDS[2]]))/old.RES).astype(int);ny,nx=self.evidence.shape
            valid=good[:,None]&(steps[None,:]<(dist-.12)[:,None])&(cells[...,0]>=0)&(cells[...,0]<nx)&(cells[...,1]>=0)&(cells[...,1]<ny)
            free=cells[valid]
            if len(free):
                free=np.unique(free,axis=0);self.evidence[free[:,1],free[:,0]]-=1
            hits=np.floor((origin+dirs[good]*dist[good,None]-np.array([old.BOUNDS[0],old.BOUNDS[2]]))/old.RES).astype(int)
            valid=(hits[:,0]>=0)&(hits[:,0]<nx)&(hits[:,1]>=0)&(hits[:,1]<ny);hit=hits[valid]
            if len(hit):
                hit=np.unique(hit,axis=0);self.evidence[hit[:,1],hit[:,0]]+=3
            np.clip(self.evidence,-5,10,out=self.evidence)
        if self.tick<=2 or self.tick%CONF['sample_every']==0:self.map_samples.append(dict(tick=self.tick,cells=np.argwhere(self.evidence>=v64.CONF['hit_threshold']).tolist(),known_free=int((self.evidence<0).sum()),unknown=int((self.evidence==0).sum())))
def geometry_audit(samples,boxes):
    # Only after rollout: nearest rectangle distance in estimated map coordinates;
    # odometry/ray/quantization errors all contribute to this proxy.
    occ=far=0
    for s in samples:
        c=np.array(s['cells'],int).reshape(-1,2);n=len(c);occ+=n
        if not n: s['far_proxy']=0;continue
        x=v70.X[c[:,0],c[:,1]];y=v70.Y[c[:,0],c[:,1]]
        distance=np.min(np.stack([np.hypot(np.maximum(np.abs(x-b[0])-b[2],0),np.maximum(np.abs(y-b[1])-b[3],0)) for b in boxes]),axis=0)
        s['far_proxy']=int((distance>CONF['map_far_proxy_m']).sum());far+=s['far_proxy']
    return dict(cell_samples=occ,far_proxy_cell_samples=far)
def native(job):
    cache,ls,rs,domain,mode=job;torch.set_num_threads(1);boxes,goal,kind=family(ls);name=f'v82_{domain}_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal);ppo=policy_session(Path(cache));receipt={}
    tracker=CensorTracker(mode);audit=RayAudit();noise,drop=DOMAINS[domain]
    row=old.rollout(m,ppo,None,name,rs,'heuristic',goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=tracker,physics_receipt=receipt,range_observer=audit)
    start=v64.start_pose(rs);row.update(mode=mode,layout_seed=ls,family=kind,domain=domain,range_noise_m=noise,range_dropout=drop,**receipt,goal=goal.tolist(),oracle_grid_path_m=v64.feasible(boxes,goal,[start])[0],offline_clearance_path_m=v70.offline_path(boxes,goal,start,v70.CONF['hard_radius_m']))
    geom=geometry_audit(tracker.map_samples,boxes)
    row['rays']=dict(counts=dict(audit.counts),samples=audit.samples)
    row['planner']=dict(plans=tracker.plans,no_path=tracker.no_path,trace=tracker.trace,executed=dict(tracker.executed),interventions=dict(tracker.interventions),speed_counts=dict(tracker.speed_counts),map_samples=tracker.map_samples,geometry=geom)
    print(domain,mode,ls,row['status'],row['native_steps'],flush=True);return row
def summarize(rows):
    out={}
    for d in DOMAINS:
        out[d]={}
        for mode in MODES:
            r=[x for x in rows if x['mode']==mode and x['domain']==d];c=Counter();m=Counter();g=Counter()
            for x in r:
                c.update(x['rays']['counts']);m.update(x['planner']['executed']);g.update(x['planner']['geometry'])
            out[d][mode]=dict(n=len(r),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),status=dict(Counter(x['status'] for x in r)),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),mean_travel_m=float(np.mean([x['travel_m'] for x in r])),goals_by_family={f:sum(x['success'] for x in r if x['family']==f) for f in sorted(set(x['family'] for x in r))},offline_clearance_feasible=sum(x['offline_clearance_path_m'] is not None for x in r),rays=dict(c),executed=dict(m),map_geometry=dict(g))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);p.add_argument('--group',choices=GROUPS,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    jobs=[(str(cache),ls,ls+1200,d,m) for d in DOMAINS for ls in GROUPS[a.group] for m in MODES]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    for d in DOMAINS:
        subset=[r for r in rows if r['domain']==d]
        (a.out/(a.group+'_'+d+'.json.gz')).write_bytes(gzip.compress((json.dumps(subset,separators=(',',':'),allow_nan=False)+'\n').encode(),mtime=0))
    summary=summarize(rows);(a.out/(a.group+'_summary.json')).write_text(json.dumps(dict(config=CONF,domains=DOMAINS,seeds=GROUPS[a.group],results=summary,promoted=False),indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':main()
