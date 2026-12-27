# SPDX-License-Identifier: Apache-2.0
"""Matched 72/360 beam localization-only registration ablation."""
import argparse,gzip,json,math,hashlib
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_drift_v85 as v85,nav_censor_v82 as v82,nav_register_v88 as v88
from training_public import nav_v01 as old,nav_v03 as v3,nav_memory_v64 as v64,nav_clearance_v70 as v70
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session

GROUPS={'development':list(range(91000,91008)),'test':list(range(93000,93016))+[93102,93106,93110,93114]}
DOMAINS=v85.DOMAINS
MODES=('frozen','registered72','registered360')
CONF=dict(v88.CONF,auxiliary_beams=360,original_beams=72,extra_beams=288)
class DensityLocalizer(v88.Localizer):
    def __init__(self,tracker,mode):
        self.navigation=tracker;self.mode=mode;self.aux=None;self.aux_tick=None
        self.nav_scan=None;self.aux_receipt=[];self.sampled_scans=[]
        super().__init__(self.command,mode!='frozen')
    def command(self,scan,pos,yaw,goal,proposal):
        # Never pass dense measurements to the existing occupancy or guard.
        return self.navigation(self.nav_scan,pos,yaw,goal,proposal)
    def observe(self,tick,scan):
        assert len(scan)==360 and tick%CONF['interval_ticks']==0
        self.aux=scan.copy();self.aux_tick=tick
        # Count actual extra calls; a scan contains 72 reused and 288 new rays.
        finite=scan<CONF['max_range']
        self.aux_receipt.append(dict(tick=tick,original_finite=int(finite[::5].sum()),dense_finite=int(finite.sum()),extra_casts=288,sha256=hashlib.sha256(np.asarray(scan,dtype='<f8').tobytes()).hexdigest()))
        if tick%100==0:self.sampled_scans.append([tick,scan.tolist()])
    def __call__(self,scan,pos,yaw,goal,proposal):
        self.nav_scan=scan.copy()
        if self.tick%CONF['interval_ticks']==0:
            assert self.aux_tick==self.tick and np.array_equal(self.aux[::5],scan)
            selected=self.aux if self.mode=='registered360' else scan
        else:selected=scan
        return super().__call__(selected,pos,yaw,goal,proposal)
class Audit:
    """Only diagnostics; never shared with the localizer or controller."""
    def __init__(self):self.samples=[]
    def __call__(self,clean,noisy,drop,pos,yaw):self.samples.append([pos.tolist(),yaw])
def family(seed):
    boxes,goal=v64.family(seed);boxes=boxes.copy()
    if seed>=93100:
        boxes[:,3]=.40
        return boxes,goal,'feasible_stagger_control'
    return boxes,goal,('compact','U','stagger','L')[seed%4]
def native(job):
    cache,ls,rs,domain,mode=job;torch.set_num_threads(1)
    boxes,goal,kind=family(ls);name=f'v91_{domain}_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal)
    tracker=v82.CensorTracker('censor');loc=DensityLocalizer(tracker,mode)
    noise,drop,drift=DOMAINS[domain];wrapper=v85.Drift(loc,drift,v85.drift_sign(ls));audit=Audit();receipt={}
    row=old.rollout(m,policy_session(Path(cache)),None,name,rs,'heuristic',goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=wrapper,physics_receipt=receipt,range_observer=audit,auxiliary_scan_observer=loc.observe)
    assert len(audit.samples)==len(loc.samples)
    # Offline, compare against unperturbed integrated odometry, not physical truth.
    raw=np.array([np.linalg.norm(np.array(s[1])-a[0]) for s,a in zip(loc.samples,audit.samples)])
    corrected=np.array([np.linalg.norm(np.array(s[3])-a[0]) for s,a in zip(loc.samples,audit.samples)])
    yr=np.array([abs(old.wrap(s[2]-a[1])) for s,a in zip(loc.samples,audit.samples)])
    yc=np.array([abs(old.wrap(s[4]-a[1])) for s,a in zip(loc.samples,audit.samples)])
    row.update(mode=mode,domain=domain,layout_seed=ls,family=kind,range_noise_m=noise,range_dropout=drop,drift_enabled=drift,drift_sign=wrapper.sign,**receipt,offline_clearance_path_m=v70.offline_path(boxes,goal,v64.start_pose(rs),v70.CONF['hard_radius_m']))
    row['localizer']=dict(raw_terminal_m=float(raw[-1]),corrected_terminal_m=float(corrected[-1]),raw_mean_m=float(raw.mean()),corrected_mean_m=float(corrected.mean()),raw_terminal_yaw=float(yr[-1]),corrected_terminal_yaw=float(yc[-1]),decisions=dict(Counter(x['reason'] for x in loc.receipt)),attempts=loc.receipt,samples=loc.samples,original_estimate=audit.samples)
    row['auxiliary']=dict(frames=len(loc.aux_receipt),extra_casts=sum(x['extra_casts'] for x in loc.aux_receipt),receipts=loc.aux_receipt,sampled_scans=loc.sampled_scans)
    row['planner']=dict(executed=dict(tracker.executed),geometry=v82.geometry_audit(tracker.map_samples,boxes),plans=tracker.plans,no_path=tracker.no_path)
    print(domain,mode,ls,row['status'],row['native_steps'],row['localizer']['decisions'],flush=True);return row
def summarize(rows):
    out={}
    for d in DOMAINS:
        sub=[x for x in rows if x['domain']==d];stats={}
        for m in MODES:
            r=[x for x in sub if x['mode']==m];c=Counter();g=Counter();decision=Counter()
            for x in r:c.update(x['planner']['executed']);g.update(x['planner']['geometry']);decision.update(x['localizer']['decisions'])
            stats[m]=dict(n=len(r),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),status=dict(Counter(x['status'] for x in r)),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),goal_by_family={f:sum(x['success'] for x in r if x['family']==f) for f in sorted(set(x['family'] for x in r))},goal_stop_timeouts=sum(x['status']=='TIMEOUT' and x['planner']['executed'].get('goal_stop',0)>0 for x in r),mean_goal_error=float(np.mean([x['goal_error_m'] for x in r])),executed=dict(c),geometry=dict(g),registration=dict(decision),extra_casts=sum(x['auxiliary']['extra_casts'] for x in r),auxiliary_frames=sum(x['auxiliary']['frames'] for x in r),original_finite=sum(z['original_finite'] for x in r for z in x['auxiliary']['receipts']),dense_finite=sum(z['dense_finite'] for x in r for z in x['auxiliary']['receipts']),**{key:float(np.mean([x['localizer'][key] for x in r])) for key in ('raw_terminal_m','corrected_terminal_m','raw_mean_m','corrected_mean_m','raw_terminal_yaw','corrected_terminal_yaw')})
        a={x['layout_seed']:x for x in sub if x['mode']=='frozen'}
        for mode in MODES[1:]:
            b={x['layout_seed']:x for x in sub if x['mode']==mode}
            stats[mode]['paired_wins']=[s for s in sorted(a) if b[s]['success'] and not a[s]['success']]
            stats[mode]['paired_losses']=[s for s in sorted(a) if a[s]['success'] and not b[s]['success']]
        out[d]=stats
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--group',choices=GROUPS,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    seeds=GROUPS[a.group];jobs=[(str(cache),ls,ls+1200,d,m) for d in DOMAINS for ls in seeds for m in MODES]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    for d in DOMAINS:
        for i in range(0,len(seeds),4):
            sub=[x for x in rows if x['domain']==d and x['layout_seed'] in seeds[i:i+4]]
            (a.out/f'{a.group}_{d}_{i//4}.json.gz').write_bytes(gzip.compress((json.dumps(sub,separators=(',',':'),allow_nan=False)+'\n').encode(),mtime=0))
    (a.out/f'{a.group}_summary.json').write_text(json.dumps(dict(config=CONF,domains=DOMAINS,seeds=seeds,results=summarize(rows),promoted=False),indent=2)+'\n')
if __name__=='__main__':main()
