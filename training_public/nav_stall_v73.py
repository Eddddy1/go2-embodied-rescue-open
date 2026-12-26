# SPDX-License-Identifier: Apache-2.0
"""Stall-triggered waypoint reselection and heading recovery, native evaluation."""
import argparse,gzip,json,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_clearance_v70 as v70
from training_public import nav_memory_v64 as v64,nav_motion_v67 as v67
from training_public import nav_v01 as old,nav_v03 as v3
from training_public.nav_v02 import load
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
GROUPS={'development':list(range(73000,73008)),'validation':list(range(74000,74008)),'test':list(range(75000,75016))}
MODES=('heuristic','gru','memory_cost','reselect','align','combined')
CONF={'stall_ticks':10,'stall_displacement_m':.035,'reselect_cooldown_ticks':10,'target_diff_m':.12,'target_min_m':.25,'alignment_min_rad':.055,'turn_clearance_m':.60,'max_align_ticks':8,'base':v70.CONF}
def target_geometry(b,scan,pos,yaw,target):
    d=target-pos;distance=float(np.linalg.norm(d))
    if distance<1e-9:return None
    direction=d/distance;theta=float(old.wrap(math.atan2(d[1],d[0])-yaw))
    length=min(v67.CONF['advance_check_m'],max(.15,distance))
    return dict(theta=theta,length=length,grid=v67.segment_clear(b,pos,pos+direction*length),live=v67.live_clear(scan,yaw,direction,length))
def turn_clear(b,scan,pos,yaw):
    c=old.cell(pos)
    if not (0<=c[0]<b.shape[0] and 0<=c[1]<b.shape[1]) or b[c]:return False
    # Measured range-hit clearance from body centre; no empty/saturated ray certification.
    nearest=v70.live_distance(scan,yaw,np.array([1.,0.]),0.)
    return nearest is not None and nearest>=CONF['turn_clearance_m']
class StallTracker(v70.ClearanceTracker):
    def __init__(self,reselect=False,align=False):
        super().__init__(True,True,True);self.reselect=reselect;self.align=align;self.streak=0;self.anchor=None;self.cooldown=0;self.align_ticks=0;self.recovery_target=False
        self.interventions=Counter();self.executed=Counter();self.stall_trace=[];self.exec_trace=[];self.align_travel=0.
    def choose(self,b,scan,pos,yaw,goal):
        if not self.path or self.target is None:return None
        pts=np.stack([old.point(c) for c in self.path]);idx=int(np.argmin(np.linalg.norm(pts-pos,axis=1)))
        can_turn=turn_clear(b,scan,pos,yaw);forward=np.array([math.cos(yaw),math.sin(yaw)])
        candidates=[]
        for i,q in enumerate(pts[idx+1:],1):
            dist=np.linalg.norm(q-pos)
            if dist>v67.CONF['lookahead_m']:break
            if dist<CONF['target_min_m'] or np.linalg.norm(q-self.target)<CONF['target_diff_m']:continue
            if not v67.segment_clear(b,pos,q):continue
            g=target_geometry(b,scan,pos,yaw,q)
            if g is None or not(g['grid'] and g['live']):continue
            theta=abs(g['theta'])
            # A future turn must itself clear the measured turn guard.
            actual_ok=v67.segment_clear(b,pos,pos+forward*g['length']) and v67.live_clear(scan,yaw,forward,g['length'])
            if theta>v67.CONF['heading_rad']:
                if not can_turn:continue
            elif not actual_ok and not(self.align and can_turn and theta>=CONF['alignment_min_rad']):continue
            candidates.append((i-.8*theta,q.copy()))
        return max(candidates,key=lambda x:x[0])[1] if candidates else None
    def __call__(self,scan,pos,yaw,goal,proposal):
        if self.previous_reason=="align_turn" and self.last_pos is not None:self.align_travel+=float(np.linalg.norm(pos-self.last_pos))
        old_target=None if self.target is None else self.target.copy()
        cmd=super().__call__(scan,pos,yaw,goal,proposal);reason=self.previous_reason
        # Freeze reference: no interventions but collect the same bounded diagnostic.
        if self.cooldown:self.cooldown-=1
        if self.target is None or (old_target is not None and not np.array_equal(old_target,self.target)):
            self.recovery_target=False
        if reason=='blocked':
            if self.anchor is None:self.anchor=pos.copy();self.streak=0
            if np.linalg.norm(pos-self.anchor)>CONF['stall_displacement_m']:self.anchor=pos.copy();self.streak=0
            self.streak+=1
            b=self.blocked();g=target_geometry(b,scan,pos,yaw,self.target) if self.target is not None else None
            can_turn=turn_clear(b,scan,pos,yaw)
            if g is not None:
                self.stall_trace.append([self.tick,self.streak,g['theta'],g['grid'],g['live'],can_turn])
                self.interventions['target_ray_clear']+=int(g['grid'] and g['live'])
                self.interventions['target_ray_clear_turn_safe']+=int(g['grid'] and g['live'] and can_turn)
            if self.align and g is not None and g['grid'] and g['live'] and can_turn and abs(g['theta'])>=CONF['alignment_min_rad'] and self.align_ticks<CONF['max_align_ticks']:
                cmd=np.array([0.,0.,math.copysign(v67.CONF['turn_rad_s'],g['theta'])]);reason='align_turn';self.align_ticks+=1;self.interventions['align_turn']+=1
            elif self.reselect and self.streak>=CONF['stall_ticks'] and not self.cooldown:
                self.interventions['reselect_attempt']+=1;q=self.choose(b,scan,pos,yaw,goal);self.cooldown=CONF['reselect_cooldown_ticks']
                if q is not None:
                    self.target=q;self.moves+=1;self.recovery_target=True;self.align_ticks=0;self.interventions['reselect_changed']+=1;reason='reselect_hold'
                    self.streak=0;self.anchor=pos.copy()
                else:self.interventions['reselect_no_candidate']+=1
        else:
            self.streak=0;self.anchor=None;self.align_ticks=0
            if self.recovery_target and reason=='turn' and not turn_clear(self.blocked(),scan,pos,yaw):
                cmd=np.zeros(3);reason='recovery_turn_veto';self.interventions['recovery_turn_veto']+=1
        self.executed[reason]+=1;self.previous_reason=reason
        if reason in ('align_turn','reselect_hold','recovery_turn_veto'):
            self.exec_trace.append([self.tick,reason,cmd.tolist(),None if self.target is None else self.target.tolist(),pos.tolist(),yaw])
        return cmd
def native(job):
    cache,ls,rs,mode=job;torch.set_num_threads(1);boxes,goal=v64.family(ls);name=f'v73_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal);ppo=policy_session(Path(cache));receipt={}
    controller=None if mode in ('heuristic','gru') else StallTracker(mode in ('reselect','combined'),mode in ('align','combined'))
    model=load(v3.ROOT/'models/nav_v03_dagger.npz') if mode=='gru' else None
    row=old.rollout(m,ppo,None,name,rs,'continuous_raw' if mode=='gru' else 'heuristic',continuous_model=model,goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=v64.CONF['noise_m'],range_dropout=v64.CONF['dropout'],navigation_override=controller,physics_receipt=receipt)
    start=v64.start_pose(rs);row.update(mode=mode,layout_seed=ls,family=ls%4,**receipt,goal=goal.tolist(),oracle_grid_path_m=v64.feasible(boxes,goal,[start])[0],offline_clearance_path_m=v70.offline_path(boxes,goal,start,v70.CONF['hard_radius_m']))
    if controller:row['planner']=dict(plans=controller.plans,no_path=controller.no_path,peak_occupied=controller.peak_occupied,trace=controller.trace,proposal_counts=dict(controller.counts),audit=dict(controller.audit),audit_trace=controller.audit_trace,target_changes=controller.moves,odom_travel_m=controller.odom_travel,turn_travel_m=controller.turn_travel,align_travel_m=controller.align_travel,interventions=dict(controller.interventions),executed=dict(controller.executed),stall_trace=controller.stall_trace,exec_trace=controller.exec_trace)
    print(mode,ls,row['status'],row['native_steps'],flush=True);return row
def summarize(rows):
    out={}
    for mode in MODES:
        r=[x for x in rows if x['mode']==mode];failed=[x for x in r if x['status']=='TIMEOUT'];a=Counter();c=Counter();i=Counter();f=Counter()
        for x in r:i.update(x.get('planner',{}).get('interventions',{}))
        for x in failed:
            a.update(x.get('planner',{}).get('audit',{}));c.update(x.get('planner',{}).get('executed',{}));f.update(x.get('planner',{}).get('interventions',{}))
        out[mode]=dict(n=len(r),status=dict(Counter(x['status'] for x in r)),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),mean_travel_m=float(np.mean([x['travel_m'] for x in r])),goals_by_family=[sum(x['success'] for x in r if x['family']==j) for j in range(4)],timeout_guards=dict(a),timeout_executed=dict(c),interventions=dict(i),timeout_interventions=dict(f))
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
