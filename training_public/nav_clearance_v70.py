# SPDX-License-Identifier: Apache-2.0
"""Independent clearance-consistency experiment for civilian rescue navigation."""
import argparse,gzip,json,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_memory_v64 as v64,nav_motion_v67 as v67
from training_public import nav_v01 as old,nav_v03 as v3
from training_public.nav_v02 import load
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
GROUPS={'development':list(range(70000,70008)),'validation':list(range(71000,71008)),'test':list(range(72000,72016))}
MODES=('heuristic','gru','scan_old','memory_old','scan_consistent','memory_consistent','memory_cost')
CONF={'hard_radius_m':.55,'soft_radius_m':1.0,'soft_weight':4.,'soft_decay_m':.16,'live_guard_m':v67.CONF['minimum_clearance_m'],'tracker':v67.CONF}
def grids():
    b=old.grid(np.empty((0,5)));yy,xx=np.indices(b.shape)
    return old.BOUNDS[0]+(xx+.5)*old.RES,old.BOUNDS[2]+(yy+.5)*old.RES
X,Y=grids()
def boundary(radius):
    return (X<old.BOUNDS[0]+radius)|(X>old.BOUNDS[1]-radius)|(Y<old.BOUNDS[2]+radius)|(Y>old.BOUNDS[3]-radius)
def offline_path(boxes,goal,start,radius):
    """True boxes only for post-setup geometric admission; never runtime."""
    b=boundary(radius)
    for x,y,hx,hy,_ in boxes:
        b |= np.hypot(np.maximum(np.abs(X-x)-hx,0.),np.maximum(np.abs(Y-y)-hy,0.))<=radius
    path=v64.pathfind(b,np.ones_like(b,float),old.cell(start),old.cell(goal))
    return None if not path else float(sum(math.dist(a,b)*old.RES for a,b in zip(path,path[1:])))
def live_distance(scan,yaw,direction,length):
    hit=np.isfinite(scan)&(scan<3.85)&(scan>.009);ang=old.ANG[hit]+yaw
    points=old.CFG['sensor_origin_forward_m']*np.array([math.cos(yaw),math.sin(yaw)])+scan[hit,None]*np.stack([np.cos(ang),np.sin(ang)],axis=1)
    if not len(points):return None
    proj=np.clip(points@direction,0.,length)
    return float(np.min(np.linalg.norm(points-proj[:,None]*direction,axis=1)))
class ClearanceTracker(v67.Lookahead):
    def __init__(self,memory,consistent=False,soft=False):
        super().__init__(memory);self.consistent=consistent;self.soft=soft;self.audit=Counter();self.moves=0;self.last_pos=None;self.odom_travel=0.;self.turn_travel=0.;self.previous_reason=None;self.checked_clearances=[];self.audit_trace=[]
        if consistent:
            r=math.ceil(CONF['hard_radius_m']/old.RES)
            self.offsets=[(y,x) for y in range(-r,r+1) for x in range(-r,r+1) if math.hypot(y,x)*old.RES<=CONF['hard_radius_m']]
            self.boundary=boundary(CONF['hard_radius_m'])
    def cost(self):
        c=np.where(self.evidence<0,1.,v64.CONF['unknown_cost'])
        if not self.soft:return c
        # Distance to occupied cell centres, plus the physical workspace boundary.
        occ=np.argwhere(self.evidence>=v64.CONF['hit_threshold'])
        d=np.minimum(np.minimum(X-old.BOUNDS[0],old.BOUNDS[1]-X),np.minimum(Y-old.BOUNDS[2],old.BOUNDS[3]-Y))
        if len(occ):
            ox=old.BOUNDS[0]+(occ[:,1]+.5)*old.RES;oy=old.BOUNDS[2]+(occ[:,0]+.5)*old.RES
            d=np.minimum(d,np.sqrt(np.min((X[...,None]-ox)**2+(Y[...,None]-oy)**2,axis=2)))
        return c+np.where(d<CONF['soft_radius_m'],CONF['soft_weight']*np.exp(-np.maximum(0.,d-CONF['hard_radius_m'])/CONF['soft_decay_m']),0.)
    def plan_path(self,blocked,cost,start,goal,yaw):
        # Preserve the historical cell-only planner exactly; experiment hooks
        # may override this pure planning operation without changing guards.
        return v64.pathfind(blocked,cost,start,goal)
    def __call__(self,scan,pos,yaw,goal,proposal):
        self.tick+=1;self.update(scan,pos,yaw);b=self.blocked();start=old.cell(pos)
        if self.last_pos is not None:
            dx=float(np.linalg.norm(pos-self.last_pos));self.odom_travel+=dx
            if self.previous_reason=='turn':self.turn_travel+=dx
        self.last_pos=pos.copy()
        if self.tick%v64.CONF['replan_every']==1 or not self.path:
            c=self.cost()
            if 0<=start[0]<b.shape[0] and 0<=start[1]<b.shape[1]:b[start]=False
            self.path=self.plan_path(b,c,start,old.cell(goal),yaw);self.plans+=1
            if not self.path:self.no_path+=1
        if not self.path:
            self.target=None;self.counts['no_path']+=1;self.previous_reason='no_path';return np.zeros(3)
        if self.target is None or np.linalg.norm(self.target-pos)<v67.CONF['waypoint_reach_m'] or not v67.segment_clear(b,pos,self.target):
            previous=self.target
            pts=np.stack([old.point(c) for c in self.path]);idx=int(np.argmin(np.linalg.norm(pts-pos,axis=1)));self.target=None
            for q in pts[idx+1:]:
                if np.linalg.norm(q-pos)>v67.CONF['lookahead_m'] or not v67.segment_clear(b,pos,q):break
                self.target=q
            if np.linalg.norm(goal-pos)<v67.CONF['lookahead_m'] and v67.segment_clear(b,pos,goal):self.target=goal.copy()
            if (previous is None)!=(self.target is None) or (previous is not None and self.target is not None and not np.array_equal(previous,self.target)):self.moves+=1
        cmd=np.zeros(3);reason='no_target';grid_ok=live_ok=None;distance_hit=None;step=None
        if self.target is not None:
            d=self.target-pos;distance=np.linalg.norm(d);theta=float(old.wrap(math.atan2(d[1],d[0])-yaw))
            if np.linalg.norm(goal-pos)<.24:reason='goal_stop'
            elif abs(theta)>v67.CONF['heading_rad']:
                cmd[2]=math.copysign(v67.CONF['turn_rad_s'],theta);reason='turn'
            else:
                forward=np.array([math.cos(yaw),math.sin(yaw)])
                step=min(v67.CONF['advance_check_m'],max(.15,distance));grid_ok=v67.segment_clear(b,pos,pos+forward*step)
                live_ok=v67.live_clear(scan,yaw,forward,step);distance_hit=live_distance(scan,yaw,forward,step)
                self.audit['checks']+=1;self.audit['grid_veto']+=int(not grid_ok);self.audit['live_veto']+=int(not live_ok);self.audit['both_veto']+=int(not grid_ok and not live_ok)
                if distance_hit is not None:self.checked_clearances.append(distance_hit)
                if grid_ok and live_ok:
                    cmd[0]=v67.CONF['forward_m_s'];cmd[2]=np.clip(theta*1.3,-.4,.4);reason='translate'
                else:reason='blocked'
        self.counts[reason]+=1;self.previous_reason=reason
        # Every evaluated forward tick has the independent guard receipt.
        if grid_ok is not None:self.audit_trace.append([self.tick,grid_ok,live_ok,distance_hit,step])
        if self.tick%5==1:self.trace.append(dict(tick=self.tick,xy=pos.tolist(),yaw=yaw,command=cmd.tolist(),target=None if self.target is None else self.target.tolist(),reason=reason,occupied=self.peak_occupied))
        return cmd
def native(job):
    cache,ls,rs,mode=job;torch.set_num_threads(1);boxes,goal=v64.family(ls);name=f'v70_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal);ppo=policy_session(Path(cache));receipt={}
    controller=None if mode in ('heuristic','gru') else ClearanceTracker(mode.startswith('memory'),not mode.endswith('_old'),mode=='memory_cost')
    model=load(v3.ROOT/'models/nav_v03_dagger.npz') if mode=='gru' else None
    row=old.rollout(m,ppo,None,name,rs,'continuous_raw' if mode=='gru' else 'heuristic',continuous_model=model,goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=v64.TIMEOUT,range_noise_m=v64.CONF['noise_m'],range_dropout=v64.CONF['dropout'],navigation_override=controller,physics_receipt=receipt)
    start=v64.start_pose(rs);row.update(mode=mode,layout_seed=ls,family=ls%4,**receipt,goal=goal.tolist(),oracle_grid_path_m=v64.feasible(boxes,goal,[start])[0],offline_clearance_path_m=offline_path(boxes,goal,start,CONF['hard_radius_m']))
    if controller:row['planner']=dict(plans=controller.plans,no_path=controller.no_path,peak_occupied=controller.peak_occupied,trace=controller.trace,counts=dict(controller.counts),audit=dict(controller.audit),audit_trace=controller.audit_trace,target_changes=controller.moves,odom_travel_m=controller.odom_travel,turn_travel_m=controller.turn_travel)
    print(mode,ls,row['status'],row['native_steps'],flush=True);return row
def summarize(rows):
    out={}
    for mode in MODES:
        r=[x for x in rows if x['mode']==mode];failed=[x for x in r if x['status']=='TIMEOUT'];a=Counter();c=Counter()
        for x in failed:
            a.update(x.get('planner',{}).get('audit',{}));c.update(x.get('planner',{}).get('counts',{}))
        out[mode]=dict(n=len(r),status=dict(Counter(x['status'] for x in r)),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r),mean_travel_m=float(np.mean([x['travel_m'] for x in r])),offline_clearance_feasible=sum(x['offline_clearance_path_m'] is not None for x in r),goals_by_family=[sum(x['success'] for x in r if x['family']==i) for i in range(4)],timeout_guards=dict(a),timeout_decisions=dict(c))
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
