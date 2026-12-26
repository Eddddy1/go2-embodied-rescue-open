# SPDX-License-Identifier: Apache-2.0
"""Locomotion-aware lookahead, matched native static scene experiment."""
import argparse,gzip,json,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_memory_v64 as v64
from training_public import nav_v01 as old,nav_v03 as v3
from training_public.nav_v02 import load
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
GROUPS={'development':list(range(67000,67008)),'validation':list(range(68000,68008)),'test':list(range(69000,69016))}
MODES=('heuristic','gru','memory_grid','scan_lookahead','memory_lookahead')
CONF=dict(lookahead_m=.8,minimum_clearance_m=.48,advance_check_m=.42,heading_rad=.30,forward_m_s=.48,turn_rad_s=.8,waypoint_reach_m=.16)
def segment_clear(b,start,target):
    # Dense line + diagonal corner guard, including bounds; only start cell can be relieved.
    n=max(1,int(np.ceil(np.linalg.norm(target-start)/.025)));c0=old.cell(start);last=c0
    def good(c):return 0<=c[0]<b.shape[0] and 0<=c[1]<b.shape[1] and (c==c0 or not b[c])
    for p in np.linspace(start,target,n+1):
        c=old.cell(p)
        if not good(c):return False
        if c[0]!=last[0] and c[1]!=last[1] and (not good((last[0],c[1])) or not good((c[0],last[1]))):return False
        last=c
    return True
def live_clear(scan,yaw,direction,length):
    # Only finite, non-saturated hit points count; absence is not proof of free space.
    # The inflated map provides an additional check. This is not certified braking.
    hit=np.isfinite(scan)&(scan<3.85)&(scan>.009);ang=old.ANG[hit]+yaw
    points=old.CFG['sensor_origin_forward_m']*np.array([math.cos(yaw),math.sin(yaw)])+scan[hit,None]*np.stack([np.cos(ang),np.sin(ang)],axis=1)
    projection=np.clip(points@direction,0.,length)
    return bool(np.all(np.linalg.norm(points-projection[:,None]*direction,axis=1)>=CONF['minimum_clearance_m']))
class Lookahead(v64.GridController):
    def __init__(self,memory):
        super().__init__(memory);self.target=None;self.counts=Counter()
    def __call__(self,scan,pos,yaw,goal,proposal):
        self.tick+=1;self.update(scan,pos,yaw);b=self.blocked();start=old.cell(pos)
        if self.tick%v64.CONF['replan_every']==1 or not self.path:
            c=np.where(self.evidence<0,1.,v64.CONF['unknown_cost'])
            if 0<=start[0]<b.shape[0] and 0<=start[1]<b.shape[1]:b[start]=False
            self.path=v64.pathfind(b,c,start,old.cell(goal));self.plans+=1
            if not self.path:self.no_path+=1
        if not self.path: self.target=None;self.counts['no_path']+=1;return np.zeros(3)
        # Preserve a still-clear target to avoid changing heading every 100ms.
        if self.target is None or np.linalg.norm(self.target-pos)<CONF['waypoint_reach_m'] or not segment_clear(b,pos,self.target):
            pts=np.stack([old.point(c) for c in self.path]);idx=int(np.argmin(np.linalg.norm(pts-pos,axis=1)));self.target=None
            for q in pts[idx+1:]:
                if np.linalg.norm(q-pos)>CONF['lookahead_m'] or not segment_clear(b,pos,q):break
                self.target=q
            if np.linalg.norm(goal-pos)<CONF['lookahead_m'] and segment_clear(b,pos,goal):self.target=goal.copy()
        cmd=np.zeros(3);reason='no_target'
        if self.target is not None:
            d=self.target-pos;distance=np.linalg.norm(d);theta=float(old.wrap(math.atan2(d[1],d[0])-yaw))
            if np.linalg.norm(goal-pos)<.24:reason='goal_stop'
            elif abs(theta)>CONF['heading_rad']:
                cmd[2]=math.copysign(CONF['turn_rad_s'],theta);reason='turn'
            else:
                forward=np.array([math.cos(yaw),math.sin(yaw)])
                step=min(CONF['advance_check_m'],max(.15,distance))
                if segment_clear(b,pos,pos+forward*step) and live_clear(scan,yaw,forward,step):
                    cmd[0]=CONF['forward_m_s'];cmd[2]=np.clip(theta*1.3,-.4,.4);reason='translate'
                else:reason='blocked'
        self.counts[reason]+=1
        if self.tick%5==1:self.trace.append(dict(tick=self.tick,xy=pos.tolist(),yaw=yaw,command=cmd.tolist(),target=None if self.target is None else self.target.tolist(),reason=reason,occupied=self.peak_occupied))
        return cmd
def native(job):
    cache,ls,rs,mode=job;torch.set_num_threads(1);boxes,goal=v64.family(ls);name=f'v67_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal)
    ppo=policy_session(Path(cache));controller=Lookahead(mode.startswith('memory')) if mode.endswith('_lookahead') else v64.GridController(True) if mode=='memory_grid' else None
    model=load(v3.ROOT/'models/nav_v03_dagger.npz') if mode=='gru' else None;receipt={}
    row=old.rollout(m,ppo,None,name,rs,'continuous_raw' if mode=='gru' else 'heuristic',continuous_model=model,goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=v64.CONF['noise_m'],range_dropout=v64.CONF['dropout'],navigation_override=controller,physics_receipt=receipt)
    row.update(mode=mode,layout_seed=ls,family=ls%4,**receipt,goal=goal.tolist(),oracle_grid_path_m=v64.feasible(boxes,goal,[v64.start_pose(rs)])[0])
    if controller:row['planner']=dict(plans=controller.plans,no_path=controller.no_path,peak_occupied=controller.peak_occupied,trace=controller.trace,counts=dict(getattr(controller,'counts',{})))
    print(mode,ls,row['status'],row['native_steps'],flush=True);return row
def summarize(rows):
    return {mode:dict(n=len(r),status=dict(Counter(x['status'] for x in r)),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),mean_travel_m=float(np.mean([x['travel_m'] for x in r]))) for mode in MODES for r in [[x for x in rows if x['mode']==mode]]}
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);p.add_argument('--group',choices=GROUPS,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=ensure_assets(a.cache);jobs=[]
    for ls in GROUPS[a.group]:
        rs=ls+1200;boxes,goal=v64.family(ls)
        if v64.feasible(boxes,goal,[v64.start_pose(rs)])[0] is None:raise ValueError(f'no offline path {ls}')
        jobs.extend((str(cache),ls,rs,mode) for mode in MODES)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    (a.out/(a.group+'.json.gz')).write_bytes(gzip.compress((json.dumps(rows,indent=2,allow_nan=False)+'\n').encode(),mtime=0))
    summary=summarize(rows);(a.out/(a.group+'_summary.json')).write_text(json.dumps(dict(config=CONF,seeds=GROUPS[a.group],results=summary,promoted=False),indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':main()
