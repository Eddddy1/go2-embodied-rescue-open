# SPDX-License-Identifier: Apache-2.0
"""Frozen navigation controller shift benchmark with paired simulator sensor noise."""
import argparse,gzip,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_clearance_v70 as v70,nav_stall_v73 as v73,nav_throughput_v76 as v76
from training_public import nav_memory_v64 as v64
from training_public import nav_v01 as old,nav_v03 as v3
from training_public.nav_v02 import load
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
DOMAINS={'nominal':(.025,.025),'stress':(.05,.10),'extreme':(.08,.20)}
MODES=('heuristic','gru','memory_cost','align','align_speed')
FAMILIES=('compact','U','stagger','L','wide_stagger','wide_U')
SEEDS=list(range(81000,81016))+[81102,81106,81110,81114]+[81101,81105,81109,81113]
def family(seed):
    boxes,goal=v64.family(seed);boxes=boxes.copy()
    if seed<81100:return boxes,goal,FAMILIES[seed%4]
    if seed%4==2:
        # New wider variant of the same alternating barrier family; don't replace original.
        boxes[:,3]=.92
        return boxes,goal,'wide_stagger'
    if seed%4==1:
        # Move side walls apart .12m and extend the connecting wall to match.
        cy=boxes[0,1];boxes[0,3]+=.12
        for i in (1,2):boxes[i,1]+=np.sign(boxes[i,1]-cy)*.12
        return boxes,goal,'wide_U'
    raise ValueError(seed)
def native(job):
    cache,ls,rs,domain,mode=job;torch.set_num_threads(1);boxes,goal,kind=family(ls);name=f'v79_{domain}_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal);ppo=policy_session(Path(cache));receipt={}
    controller=None if mode in ('heuristic','gru') else v76.Throughput(mode!='memory_cost',mode=='align_speed')
    model=load(v3.ROOT/'models/nav_v03_dagger.npz') if mode=='gru' else None;noise,drop=DOMAINS[domain]
    # Same simulator RNG seed in all arms/domain; identical perturbation law and draw ordering
    # up to the time they diverge/end. Their actual ray returns differ with their poses.
    row=old.rollout(m,ppo,None,name,rs,'continuous_raw' if mode=='gru' else 'heuristic',continuous_model=model,goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=controller,physics_receipt=receipt)
    start=v64.start_pose(rs);row.update(mode=mode,layout_seed=ls,family=kind,domain=domain,range_noise_m=noise,range_dropout=drop,**receipt,goal=goal.tolist(),oracle_grid_path_m=v64.feasible(boxes,goal,[start])[0],offline_clearance_path_m=v70.offline_path(boxes,goal,start,v70.CONF['hard_radius_m']))
    if controller:row['planner']=dict(plans=controller.plans,no_path=controller.no_path,peak_occupied=controller.peak_occupied,trace=controller.trace,proposal_counts=dict(controller.counts),audit=dict(controller.audit),target_changes=controller.moves,interventions=dict(controller.interventions),executed=dict(controller.executed),exec_trace=controller.exec_trace,speed_counts=dict(controller.speed_counts),speed_upgrades=[z for z in controller.speed_trace if z[4]],executed_forward=dict(controller.executed_forward),fast_travel_m=controller.fast_travel,ordinary_travel_m=controller.ordinary_travel)
    print(domain,mode,ls,row['status'],row['native_steps'],flush=True);return row
def outcome(r):
    return dict(n=len(r),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),status=dict(Counter(x['status'] for x in r)),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),mean_travel_m=float(np.mean([x['travel_m'] for x in r])) if r else None)
def summarize(rows):
    out={}
    for mode in MODES:
        r=[x for x in rows if x['mode']==mode];s=outcome(r);s['family']={f:outcome([x for x in r if x['family']==f]) for f in FAMILIES};s['offline_clearance_feasible']=sum(x['offline_clearance_path_m'] is not None for x in r)
        c=Counter();i=Counter();n=0
        for x in r:
            p=x.get('planner',{});c.update(p.get('executed',{}));i.update(p.get('interventions',{}));n+=p.get('speed_counts',{}).get('upgraded',0)
        s.update(executed=dict(c),interventions=dict(i),speed_upgrades=n)
        out[mode]=s
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);p.add_argument('--domain',choices=DOMAINS,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache)
    jobs=[(str(cache),ls,ls+1200,a.domain,mode) for ls in SEEDS for mode in MODES]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    (a.out/(a.domain+'.json.gz')).write_bytes(gzip.compress((json.dumps(rows,indent=2,allow_nan=False)+'\n').encode(),mtime=0))
    summary=summarize(rows);(a.out/(a.domain+'_summary.json')).write_text(json.dumps(dict(domain=a.domain,range_noise_m=DOMAINS[a.domain][0],range_dropout=DOMAINS[a.domain][1],seeds=SEEDS,results=summary,promoted=False),indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':main()
