# SPDX-License-Identifier: Apache-2.0
"""New static concave/barrier navigation, measured occupancy versus same controller without memory.
No known obstacle geometry at inference, no hardware claim, no learned updates.
"""
import argparse,gzip,heapq,json,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_v01 as old
from training_public import nav_v03 as v3
from training_public.nav_v02 import load
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
ROOT=v3.ROOT
GROUPS={'development':list(range(64000,64008)),'validation':list(range(65000,65008)),'test':list(range(66000,66016))}
MODES=('heuristic','gru','scan_grid','memory_grid')
TIMEOUT=38.
CONF=dict(resolution_m=old.RES,inflation_m=.43,unknown_cost=2.,lookahead_m=.45,replan_every=4,hit_threshold=2,velocity_max=.48,heading_turn_rad=.7,noise_m=.025,dropout=.025)
def family(seed):
    rng=np.random.default_rng(seed);kind=seed%4;goal=np.array([3.8+rng.uniform(-.08,.16),rng.uniform(-.25,.25)])
    if kind==0: # familiar retention control
        boxes=[[1.6,rng.uniform(-.23,.23),.15,.60,.25]]
    elif kind==1: # concave U opening toward start rear, not goal
        y=rng.uniform(-.07,.07);front=rng.uniform(1.35,1.55);rear=rng.uniform(-.30,-.18);w=rng.uniform(.94,1.08)
        boxes=[[front,y,.12,w+.12,.25],[(front+rear)/2,y+w,(front-rear)/2,.12,.25],[(front+rear)/2,y-w,(front-rear)/2,.12,.25]]
    elif kind==2: # staggered tall barriers, alternate open sides
        side=rng.choice([-1,1]);boxes=[[1.20,side*.85,.13,1.12,.25],[2.55,-side*.85,.13,1.12,.25]]
    else: # L-shaped corner, opening to side
        side=rng.choice([-1,1]);x=rng.uniform(1.35,1.55);y=side*rng.uniform(.75,.95)
        boxes=[[x,0,.13,1.05,.25],[(x-.28)/2,y,(x+.28)/2,.12,.25],[2.85,-side*.42,.16,.53,.25]]
    return np.array(boxes,float),goal
def feasible(boxes,goal,starts):
    # This oracle is used only for offline geometric admission, never runtime.
    dist,_=old.expert_field(boxes,goal)
    return [float(dist[old.cell(s)]*old.RES) if np.isfinite(dist[old.cell(s)]) else None for s in starts]
def start_pose(seed):
    rng=np.random.default_rng(seed);return rng.uniform(-.10,.10,2)
def pathfind(blocked,cost,start,goal):
    ny,nx=blocked.shape
    def valid(c):return 0<=c[0]<ny and 0<=c[1]<nx and not blocked[c]
    if not valid(start) or not valid(goal):return []
    q=[(math.dist(start,goal),0.,start)];dist={start:0.};parent={}
    while q:
        _,d,u=heapq.heappop(q)
        if dist[u]!=d:continue
        if u==goal:
            out=[u]
            while u!=start:u=parent[u];out.append(u)
            return out[::-1]
        y,x=u
        for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
            v=(y+dy,x+dx)
            if not valid(v) or (dy and dx and (not valid((y,v[1])) or not valid((v[0],x)))):continue
            nd=d+math.hypot(dy,dx)*float(cost[v])
            if nd<dist.get(v,math.inf):
                dist[v]=nd;parent[v]=u;heapq.heappush(q,(nd+math.dist(v,goal),nd,v))
    return []
class GridController:
    def __init__(self,memory):
        self.memory=memory;self.evidence=np.zeros(old.grid(np.empty((0,5))).shape,np.int16)
        self.boundary=old.grid(np.empty((0,5)));self.tick=0;self.path=[];self.plans=0;self.no_path=0;self.peak_occupied=0;self.trace=[]
        r=math.ceil(CONF['inflation_m']/old.RES);self.offsets=[(y,x) for y in range(-r,r+1) for x in range(-r,r+1) if math.hypot(y,x)*old.RES<=CONF['inflation_m']]
    def update(self,scan,pos,yaw):
        if not self.memory:self.evidence.fill(0)
        ang=old.ANG+yaw;dirs=np.stack([np.cos(ang),np.sin(ang)],axis=1);origin=pos+old.CFG['sensor_origin_forward_m']*np.array([math.cos(yaw),math.sin(yaw)])
        # Range=4 may mean dropout; do not mark entire unknown ray free.
        good=np.isfinite(scan)&(scan<3.85)&(scan>.009)
        dist=np.minimum(scan,4.);steps=np.arange(.05,4.,.08)
        pts=origin+dirs[:,None,:]*steps[None,:,None];cells=np.floor((pts-np.array([old.BOUNDS[0],old.BOUNDS[2]]))/old.RES).astype(int)
        ny,nx=self.evidence.shape
        valid=(steps[None,:]<np.where(good,dist-.12,np.minimum(dist,1.))[...,None])&(cells[...,0]>=0)&(cells[...,0]<nx)&(cells[...,1]>=0)&(cells[...,1]<ny)
        free=cells[valid]
        if len(free):
            free=np.unique(free,axis=0);self.evidence[free[:,1],free[:,0]]-=1
        hits=np.floor((origin+dirs[good]*dist[good,None]-np.array([old.BOUNDS[0],old.BOUNDS[2]]))/old.RES).astype(int)
        valid=(hits[:,0]>=0)&(hits[:,0]<nx)&(hits[:,1]>=0)&(hits[:,1]<ny);hit=hits[valid]
        if len(hit):
            hit=np.unique(hit,axis=0);self.evidence[hit[:,1],hit[:,0]]+=3
        np.clip(self.evidence,-5,10,out=self.evidence)
    def blocked(self):
        occ=self.evidence>=CONF['hit_threshold'];blocked=self.boundary.copy();ny,nx=occ.shape;y,x=np.where(occ)
        self.peak_occupied=max(self.peak_occupied,len(y))
        for dy,dx in self.offsets:
            yy=y+dy;xx=x+dx;valid=(yy>=0)&(yy<ny)&(xx>=0)&(xx<nx);blocked[yy[valid],xx[valid]]=True
        return blocked
    def __call__(self,scan,pos,yaw,goal,proposal):
        self.tick+=1;self.update(scan,pos,yaw);start=old.cell(pos);g=old.cell(goal)
        if self.tick%CONF['replan_every']==1 or not self.path:
            b=self.blocked();cost=np.where(self.evidence<0,1.,CONF['unknown_cost'])
            if 0<=start[0]<b.shape[0] and 0<=start[1]<b.shape[1]:b[start]=False
            self.path=pathfind(b,cost,start,g);self.plans+=1
            if not self.path:self.no_path+=1
        if not self.path:return np.zeros(3)
        # Follow a short target on current grid path without corner cutting.
        pts=np.stack([old.point(c) for c in self.path]);idx=int(np.argmin(np.linalg.norm(pts-pos,axis=1)))
        end=min(len(pts)-1,idx+1);base=pts[idx]
        while end+1<len(pts) and np.linalg.norm(pts[end+1]-pos)<CONF['lookahead_m']:
            if end>idx and abs((pts[end]-base)[0]*(pts[end+1]-base)[1]-(pts[end]-base)[1]*(pts[end+1]-base)[0])>.006:break
            end+=1
        target=goal if end==len(pts)-1 and np.linalg.norm(goal-pos)<.48 else pts[end]
        d=target-pos;theta=float(old.wrap(math.atan2(d[1],d[0])-yaw));distance=float(np.linalg.norm(goal-pos))
        if distance<.24:cmd=np.zeros(3)
        else:
            speed=min(CONF['velocity_max'],.8*np.linalg.norm(d)+.12)
            cmd=np.array([speed*max(0.,math.cos(theta)) if abs(theta)<CONF['heading_turn_rad'] else 0.,np.clip(.25*math.sin(theta),-.18,.18) if abs(theta)<CONF['heading_turn_rad'] else 0.,np.clip(1.7*theta,-.8,.8)])
        if self.tick%5==1:self.trace.append(dict(tick=self.tick,xy=pos.tolist(),yaw=yaw,command=cmd.tolist(),target=target.tolist(),occupied=self.peak_occupied))
        return cmd
def native(job):
    cache,ls,rs,mode=job;torch.set_num_threads(1);boxes,goal=family(ls);name=f'v64_{ls}_{rs}_{mode}'
    m=v3.model_scene(Path(cache),name,np.c_[boxes,np.zeros(len(boxes))],goal)
    ppo=policy_session(Path(cache));controller=GridController(mode=='memory_grid') if mode.endswith('_grid') else None
    model=load(ROOT/'models/nav_v03_dagger.npz') if mode=='gru' else None
    receipt={}
    row=old.rollout(m,ppo,None,name,rs,'continuous_raw' if mode=='gru' else 'heuristic',continuous_model=model,
      goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=TIMEOUT,range_noise_m=CONF['noise_m'],range_dropout=CONF['dropout'],navigation_override=controller,physics_receipt=receipt)
    row.update(mode=mode,layout_seed=ls,family=ls%4,**receipt,goal=goal.tolist(),oracle_grid_path_m=feasible(boxes,goal,[start_pose(rs)])[0])
    if controller:row['planner']=dict(plans=controller.plans,no_path=controller.no_path,peak_occupied=controller.peak_occupied,trace=controller.trace)
    print(mode,ls,row['status'],row['native_steps'],flush=True);return row
def summarize(rows):
    return {mode:dict(n=len(r),status=dict(Counter(x['status'] for x in r)),success=sum(x['success'] for x in r),unsafe=sum(x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT') for x in r),native_steps=sum(x['native_steps'] for x in r),numeric_valid=sum(x['numeric_valid'] and not any(x['warnings']) for x in r)) for mode in MODES for r in [[x for x in rows if x['mode']==mode]]}
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(a.cache);allresults={}
    # Fixed layout/robot pairs, identical settings in each arm.
    for g,seeds in GROUPS.items():
        jobs=[]
        for ls in seeds:
            rs=ls+1200;boxes,goal=family(ls)
            if feasible(boxes,goal,[start_pose(rs)])[0] is None:raise ValueError(f'no inflated offline path {ls}')
            jobs.extend((str(cache),ls,rs,mode) for mode in MODES)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
        summary=summarize(rows);allresults[g]=summary
        (a.out/(g+'.json.gz')).write_bytes(gzip.compress((json.dumps(rows,indent=2,allow_nan=False)+'\n').encode(),mtime=0))
        print(g,summary,flush=True)
    (a.out/'summary.json').write_text(json.dumps(dict(config=CONF,groups=GROUPS,results=allresults,promoted=False),indent=2)+'\n')
if __name__=='__main__':main()
