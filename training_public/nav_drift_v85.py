# SPDX-License-Identifier: Apache-2.0
"""Paired frozen navigation under synthetic range and odometry stress."""
import argparse,gzip,json,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_censor_v82 as v82
from training_public import nav_memory_v64 as v64,nav_clearance_v70 as v70
from training_public import nav_v01 as old,nav_v03 as v3
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
SEEDS=list(range(85000,85016))+[85102,85106,85110,85114]
DOMAINS={'nominal':(.025,.025,False),'extreme':(.08,.20,False),'nominal_drift':(.025,.025,True),'extreme_drift':(.08,.20,True)}
MODES=('frozen','censor')
CONF={'tick_s':.1,'scale':1.02,'yaw_rate_rad_s':.01,'same_guards':True,'timeout_s':v64.TIMEOUT,'goal_tolerance_m':old.CFG['goal_tolerance_m']}
def family(seed):
    boxes,goal=v64.family(seed);boxes=boxes.copy()
    if seed>=85100:
        boxes[:,3]=.40
        return boxes,goal,'feasible_stagger_control'
    return boxes,goal,('compact','U','stagger','L')[seed%4]
def drift_sign(seed):
    # Balanced within each four-layout family; same for both controllers.
    return 1 if (seed//4)%2==0 else -1
class Drift:
    """Synthetic pose estimate transformation, no simulator truth access."""
    def __init__(self,tracker,enabled,sign):
        self.tracker=tracker;self.enabled=enabled;self.sign=sign
        self.prev=None;self.shifted=None;self.samples=[];self.tick=0
        self.peak=0.
    def __call__(self,scan,pos,yaw,goal,proposal):
        if self.prev is None:self.shifted=pos.copy()
        bias=self.sign*CONF['yaw_rate_rad_s']*CONF['tick_s']*self.tick if self.enabled else 0.
        if self.enabled and self.prev is not None:
            c,s=math.cos(bias),math.sin(bias);delta=pos-self.prev
            self.shifted+=CONF['scale']*np.array([c*delta[0]-s*delta[1],s*delta[0]+c*delta[1]])
        elif not self.enabled:self.shifted=pos.copy()
        perturbed_yaw=float(old.wrap(yaw+bias)) if self.enabled else yaw
        offset=float(np.linalg.norm(self.shifted-pos));self.peak=max(self.peak,offset)
        self.samples.append([self.tick,pos.tolist(),self.shifted.tolist(),yaw,perturbed_yaw,bias,offset])
        self.prev=pos.copy();self.tick+=1
        # This tracker ignores proposal; pass zeros to exclude original-pose advice.
        return self.tracker(scan,self.shifted.copy(),perturbed_yaw,goal,np.zeros_like(proposal))
def native(job):
    cache,ls,rs,domain,mode=job;torch.set_num_threads(1)
    boxes,goal,kind=family(ls);name=f'v85_{domain}_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal)
    tracker=v82.CensorTracker(mode);noise,drop,drift=DOMAINS[domain]
    wrapper=Drift(tracker,drift,drift_sign(ls));receipt={}
    row=old.rollout(m,policy_session(Path(cache)),None,name,rs,'heuristic',goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=wrapper,physics_receipt=receipt)
    start=v64.start_pose(rs)
    row.update(mode=mode,layout_seed=ls,family=kind,domain=domain,range_noise_m=noise,range_dropout=drop,drift_enabled=drift,drift_sign=wrapper.sign,**receipt,goal=goal.tolist(),offline_clearance_path_m=v70.offline_path(boxes,goal,start,v70.CONF['hard_radius_m']))
    row['drift']=dict(terminal_offset_m=wrapper.samples[-1][-1],peak_offset_m=wrapper.peak,terminal_yaw_bias_rad=wrapper.samples[-1][-2],samples=wrapper.samples)
    row['planner']=dict(plans=tracker.plans,no_path=tracker.no_path,trace=tracker.trace,executed=dict(tracker.executed),interventions=dict(tracker.interventions),speed_counts=dict(tracker.speed_counts),geometry=v82.geometry_audit(tracker.map_samples,boxes),map_samples=tracker.map_samples)
    print(domain,mode,ls,row['status'],row['native_steps'],flush=True);return row
def summarize(rows):
    out={}
    for domain in DOMAINS:
        sub=[x for x in rows if x['domain']==domain];result={}
        for mode in MODES:
            r=[x for x in sub if x['mode']==mode];c=Counter();geom=Counter()
            for x in r:c.update(x['planner']['executed']);geom.update(x['planner']['geometry'])
            result[mode]=dict(n=len(r),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),status=dict(Counter(x['status'] for x in r)),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),goal_by_family={f:sum(x['success'] for x in r if x['family']==f) for f in sorted(set(x['family'] for x in r))},terminal_mean_offset_m=float(np.mean([x['drift']['terminal_offset_m'] for x in r])),max_peak_offset_m=max(x['drift']['peak_offset_m'] for x in r),mean_abs_terminal_yaw_rad=float(np.mean([abs(x['drift']['terminal_yaw_bias_rad']) for x in r])),executed=dict(c),geometry=dict(geom))
        base={x['layout_seed']:x for x in sub if x['mode']=='frozen'}
        cand={x['layout_seed']:x for x in sub if x['mode']=='censor'}
        result['paired_wins']=[s for s in SEEDS if cand[s]['success'] and not base[s]['success']]
        result['paired_losses']=[s for s in SEEDS if base[s]['success'] and not cand[s]['success']]
        out[domain]=result
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    jobs=[(str(cache),ls,ls+1200,d,m) for d in DOMAINS for ls in SEEDS for m in MODES]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(native,jobs))
    # 10 matched layouts per compressed archive to keep individual blobs small.
    for d in DOMAINS:
        for i in range(2):
            sub=[x for x in rows if x['domain']==d and x['layout_seed'] in SEEDS[i*10:(i+1)*10]]
            (a.out/f'{d}_{i}.json.gz').write_bytes(gzip.compress((json.dumps(sub,separators=(',',':'),allow_nan=False)+'\n').encode(),mtime=0))
    summary=summarize(rows);(a.out/'summary.json').write_text(json.dumps(dict(config=CONF,domains=DOMAINS,seeds=SEEDS,results=summary,promoted=False),indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':main()
