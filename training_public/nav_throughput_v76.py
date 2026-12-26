# SPDX-License-Identifier: Apache-2.0
"""Clearance-conditioned forward throughput; native static rescue-route ablation."""
import argparse,gzip,json,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_clearance_v70 as v70,nav_stall_v73 as v73
from training_public import nav_memory_v64 as v64,nav_motion_v67 as v67
from training_public import nav_v01 as old,nav_v03 as v3
from training_public.nav_v02 import load
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
GROUPS={'development':list(range(76000,76008)),'validation':list(range(77000,77008)),'test':list(range(78000,78016))}
MODES=('heuristic','gru','memory_cost','align','speed','align_speed')
CONF={'fast_vx_m_s':.55,'extra_segment_m':.55,'extra_live_margin_m':.60,'max_heading_rad':.15,'goal_min_m':.65,'base':v73.CONF}
def speed_gate(b,scan,pos,yaw,target,goal):
    if target is None:return 'target_missing',None,None
    d=target-pos;dist=float(np.linalg.norm(d))
    if dist<CONF['extra_segment_m'] or np.linalg.norm(goal-pos)<CONF['goal_min_m']:return 'near_target_or_goal',None,None
    theta=float(old.wrap(math.atan2(d[1],d[0])-yaw))
    if abs(theta)>CONF['max_heading_rad']:return 'heading',None,theta
    forward=np.array([math.cos(yaw),math.sin(yaw)])
    if not v67.segment_clear(b,pos,pos+forward*CONF['extra_segment_m']):return 'extra_grid',None,theta
    nearest=v70.live_distance(scan,yaw,forward,CONF['extra_segment_m'])
    if nearest is None:return 'no_finite_hit',None,theta
    if nearest<CONF['extra_live_margin_m']:return 'extra_live',nearest,theta
    return 'eligible',nearest,theta
class Throughput(v73.StallTracker):
    def __init__(self,align=False,boost=False):
        super().__init__(False,align);self.boost=boost;self.speed_counts=Counter();self.speed_trace=[];self.executed_forward=Counter();self.fast_travel=0.;self.ordinary_travel=0.;self.previous_speed_pos=None;self.previous_vx=0.
    def __call__(self,scan,pos,yaw,goal,proposal):
        if self.previous_speed_pos is not None:
            travel=float(np.linalg.norm(pos-self.previous_speed_pos))
            if self.previous_vx==CONF['fast_vx_m_s']:self.fast_travel+=travel
            elif self.previous_vx>0.:self.ordinary_travel+=travel
        self.previous_speed_pos=pos.copy()
        cmd=super().__call__(scan,pos,yaw,goal,proposal)
        if self.previous_reason=='translate' and cmd[0]==v67.CONF['forward_m_s']:
            reason,nearest,theta=speed_gate(self.blocked(),scan,pos,yaw,self.target,goal)
            self.speed_counts[reason]+=1;up=bool(self.boost and reason=='eligible')
            if up:
                cmd=cmd.copy();cmd[0]=CONF['fast_vx_m_s'];self.speed_counts['upgraded']+=1
            self.speed_trace.append([self.tick,reason,nearest,theta,up,cmd.tolist(),pos.tolist()])
        if cmd[0]>0.:self.executed_forward[str(float(cmd[0]))]+=1
        self.previous_vx=float(cmd[0])
        return cmd
def native(job):
    cache,ls,rs,mode=job;torch.set_num_threads(1);boxes,goal=v64.family(ls);name=f'v76_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal);ppo=policy_session(Path(cache));receipt={}
    controller=None if mode in ('heuristic','gru') else Throughput(mode in ('align','align_speed'),mode in ('speed','align_speed'))
    model=load(v3.ROOT/'models/nav_v03_dagger.npz') if mode=='gru' else None
    row=old.rollout(m,ppo,None,name,rs,'continuous_raw' if mode=='gru' else 'heuristic',continuous_model=model,goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=v64.CONF['noise_m'],range_dropout=v64.CONF['dropout'],navigation_override=controller,physics_receipt=receipt)
    start=v64.start_pose(rs);row.update(mode=mode,layout_seed=ls,family=ls%4,**receipt,goal=goal.tolist(),oracle_grid_path_m=v64.feasible(boxes,goal,[start])[0],offline_clearance_path_m=v70.offline_path(boxes,goal,start,v70.CONF['hard_radius_m']))
    if controller:row['planner']=dict(plans=controller.plans,no_path=controller.no_path,peak_occupied=controller.peak_occupied,trace=controller.trace,proposal_counts=dict(controller.counts),audit=dict(controller.audit),audit_trace=controller.audit_trace,target_changes=controller.moves,odom_travel_m=controller.odom_travel,turn_travel_m=controller.turn_travel,align_travel_m=controller.align_travel,interventions=dict(controller.interventions),executed=dict(controller.executed),stall_trace=controller.stall_trace,exec_trace=controller.exec_trace,speed_counts=dict(controller.speed_counts),speed_trace=controller.speed_trace,executed_forward=dict(controller.executed_forward),fast_travel_m=controller.fast_travel,ordinary_travel_m=controller.ordinary_travel)
    print(mode,ls,row['status'],row['native_steps'],flush=True);return row
def summarize(rows):
    out={}
    for mode in MODES:
        r=[x for x in rows if x['mode']==mode];failed=[x for x in r if x['status']=='TIMEOUT'];speed=Counter();interv=Counter();ft=Counter()
        for x in r:
            p=x.get('planner',{});speed.update(p.get('speed_counts',{}));interv.update(p.get('interventions',{}));ft.update(p.get('executed_forward',{}))
        out[mode]=dict(n=len(r),status=dict(Counter(x['status'] for x in r)),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),mean_travel_m=float(np.mean([x['travel_m'] for x in r])),goals_by_family=[sum(x['success'] for x in r if x['family']==j) for j in range(4)],mean_remaining_goal_m=float(np.mean([x['goal_error_m'] for x in r])),speed_counts=dict(speed),interventions=dict(interv),executed_forward=dict(ft),fast_travel_m=sum(x.get('planner',{}).get('fast_travel_m',0.) for x in r),ordinary_travel_m=sum(x.get('planner',{}).get('ordinary_travel_m',0.) for x in r),actual_upgraded_routes=sum(x.get('planner',{}).get('speed_counts',{}).get('upgraded',0)>0 for x in r))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);p.add_argument('--group',choices=GROUPS,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache);jobs=[]
    for ls in GROUPS[a.group]:
        rs=ls+1200;boxes,goal=v64.family(ls)
        if v64.feasible(boxes,goal,[v64.start_pose(rs)])[0] is None:raise ValueError(f'no baseline offline path {ls}')
        jobs.extend((str(cache),ls,rs,mode) for mode in MODES)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    (a.out/(a.group+'.json.gz')).write_bytes(gzip.compress((json.dumps(rows,indent=2,allow_nan=False)+'\n').encode(),mtime=0))
    summary=summarize(rows);(a.out/(a.group+'_summary.json')).write_text(json.dumps(dict(config=CONF,seeds=GROUPS[a.group],results=summary,promoted=False),indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':main()
