# SPDX-License-Identifier: Apache-2.0
"""Footprint-aware finite-target planning on original v09 native course."""
import argparse,heapq,json,math
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public import terrain_obstacle_route_v09 as v9
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_getup_student_v06 import load as load_student

CONFIG=Path(__file__).with_name("terrain_obstacle_route_v10.json")
GS=.05
XS=np.arange(-.4,4.81,GS)
YS=np.arange(-.8,.801,GS)
X,Y=np.meshgrid(XS,YS,indexing="ij")
OLD=v9.ObstRoute
def near(p):return int(np.argmin(abs(XS-p[0]))),int(np.argmin(abs(YS-p[1])))
def pos(k):return np.array([XS[k[0]],YS[k[1]]])
def blocked_map(hx,hy,wall,boxes=None,hits=None):
    a=abs(Y)>wall+1e-8
    if boxes is not None:
        for cx,cy,bx,by,_ in boxes:a|=(abs(X-cx)<=bx+hx)&(abs(Y-cy)<=by+hy)
    else:
        for px,py in hits:a|=(abs(X-px)<=hx)&(abs(Y-py)<=hy)
    return a
def route(start,goal,a):
    i,j=near(start),near(goal)
    # Do not snap blocked goal to another location. A boundary-reentry start
    # outside the nominal center envelope can connect to the nearest free cell.
    if a[j]:return []
    if a[i]:
        free=np.argwhere(~a)
        if not len(free):return []
        k=tuple(free[np.argmin(np.sum((free-np.array(i))**2,axis=1))])
        if np.linalg.norm(pos(k)-start)>.22:return []
        i=k
    q=[(0.,0.,i)];g={i:0.};prev={}
    while q:
        _,cost,k=heapq.heappop(q)
        if cost!=g[k]:continue
        if k==j:
            path=[k]
            while k in prev:k=prev[k];path.append(k)
            return [pos(z) for z in reversed(path)]
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            n=(k[0]+dx,k[1]+dy)
            if not(0<=n[0]<len(XS) and 0<=n[1]<len(YS)) or a[n]:continue
            if dx and dy and (a[k[0]+dx,k[1]] or a[k[0],k[1]+dy]):continue
            c=cost+math.hypot(dx,dy)+.04*abs(YS[n[1]])/.8
            if c<g.get(n,np.inf):
                g[n]=c;prev[n]=k;heapq.heappush(q,(c+math.hypot(n[0]-j[0],n[1]-j[1]),c,n))
    return []
def clear(p,q,a):
    return all(not a[near(z)] for z in np.linspace(p,q,max(2,int(np.linalg.norm(q-p)/.025)+1))[1:])
def bounded_velocity(p,target,v,wall,max_speed):
    diff=np.asarray(target)-p;dist=float(np.linalg.norm(diff))
    desired=diff*min(1.4,max_speed/max(.001,dist))
    # Use measured predicted cross-track drift; never request outward motion at edge.
    projected=p[1]+.22*v[1]
    desired[1]=np.clip(desired[1],(-wall-projected)/.45,(wall-projected)/.45)
    desired[1]=float(np.clip(desired[1],-.32,.32))
    desired[0]=float(np.clip(desired[0],-.12,max_speed))
    return desired

class SafeRoute(OLD):
    def __init__(self,cache,mode,path,c,params,arm,tuning):
        self.tuning=tuning;self.hx=.34;self.hy=.25;self.wall=.55;self.plan_fail=0;self.target_distance=0.;self.footprint={}
        super().__init__(cache,mode,path,c,params,arm)
    def reset(self,*,seed=None,options=None):
        o,i=super().reset(seed=seed,options=options)
        # Calibrated footprint proxy from actual initial foot sphere extent and
        # conservative body envelope; not an exact swept articulated volume.
        d=self.data;R=d.xmat[self.base].reshape(3,3);rel=[]
        import mujoco
        for leg in ("FL","FR","RL","RR"):
            gid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,leg)
            rel.append(abs(R.T@(d.geom_xpos[gid]-d.qpos[:3]))[:2]+self.model.geom_size[gid,0])
        env=np.max(rel,axis=0)
        self.hx=max(.32,float(env[0]))+.025;self.hy=max(.21,float(env[1]))+.025
        self.wall=.8-self.hy-.025
        self.footprint={"initial_foot_half_extent_xy_m":env.tolist(),"planning_half_extent_xy_m":[self.hx,self.hy],"center_y_bound_m":self.wall}
        self.plan_fail=0
        return o,i
    def plan(self):
        if self.wp>=len(self.waypoints):return
        if self.arm=="range_map":self.scan();a=blocked_map(self.hx,self.hy,self.wall,hits=self.hits)
        else:a=blocked_map(self.hx,self.hy,self.wall,boxes=v9.BOXES)
        p=self.data.qpos[:2].copy();goal=self.waypoints[self.wp];path=route(p,goal,a);self.plans+=1
        if not path:
            self.no_plan=True;self.plan_fail+=1;self.local_target=None;return
        self.no_plan=False;target=path[0]
        for q in path:
            if np.linalg.norm(q-p)>.40:break
            if clear(p,q,a):target=q
        if np.linalg.norm(target-p)<.04 and clear(p,goal,a):target=goal
        # When reentering corridor, target first free node, not outside.
        if abs(p[1])>self.wall:target=path[0]
        self.local_anchor=p;self.local_target=target.copy();self.integral=0.;self.last_integral=-1
    def proprio(self):
        o,R,vel=super().proprio()
        if not hasattr(self,"params") or self.local_target is None or self.no_plan:
            if hasattr(self,"params"):o[6:9]=0.
            return o,R,vel
        p=self.data.qpos[:2];v=self.data.qvel[:2];delta=self.local_target-p
        yaw=math.atan2(R[1,0],R[0,0]);target_heading=float(np.clip(math.atan2(delta[1],max(.15,delta[0])),-.55,.55))
        err=math.atan2(math.sin(target_heading-yaw),math.cos(target_heading-yaw))
        vmax=self.tuning["speed"]*max(.25,1.-abs(err)/1.2)
        cmd=bounded_velocity(p,self.local_target,v,self.wall,vmax)
        c,s=math.cos(yaw),math.sin(yaw)
        # Finite velocity target, rather than persistent forward line speed; rotate
        # gradually when misaligned, never disregard measured boundary drift.
        o[6:9]=np.clip([c*cmd[0]+s*cmd[1],-s*cmd[0]+c*cmd[1],1.8*err],[-.15,-.4,-.65],[.65,.4,.65])*min(1.,self.nav_age/25.)
        return o,R,vel
    def nav_step(self,wrench):
        # Match original planning cadence with extra refresh on approached target.
        if self.local_target is None or self.t%10==0 or np.linalg.norm(self.local_target-self.data.qpos[:2])<.10:self.plan()
        # Skip OLD.nav_step's duplicate planning, preserve ReplanRoute motor step.
        super(OLD,self).nav_step(wrench)
    def reanchor(self,retry=False):
        self.local_anchor=None;self.local_target=None
        super().reanchor(retry)
        # OLD.reanchor already invokes plan. Physical state unchanged.

def case(cache,path,actor,c,params,mode,seed,arm,tuning):
    # Reuse identical v09 dynamic state machine, collision checks and termination.
    if arm.startswith("v09"):
        return v9.trial(cache,path,actor,c,params,mode,seed,arm[4:])
    made=[]
    def factory(cache,mode,path,c,params,_arm):
        e=SafeRoute(cache,mode,path,c,params,_arm,tuning);made.append(e);return e
    old=v9.ObstRoute;v9.ObstRoute=factory
    try:r=v9.trial(cache,path,actor,c,params,mode,seed,arm[4:])
    finally:v9.ObstRoute=old
    r.update(arm=arm,footprint=made[0].footprint,plan_failures=made[0].plan_fail)
    return r

def evaluate(cache,path,actor,c,params,seeds,arm,tuning):
    rows=[case(cache,path,actor,c,params,m,s,arm,tuning) for m in ("fixed","irregular") for s in seeds[m]]
    return {"summary":v9.stats(rows),"trials":rows}
def rank(r):
    a=r["summary"];return(a["success"],-a["obstacle_contacts"],-a["exits"],-a["falls"])
def gate(a,b):
    if a["summary"]["success"]<=b["summary"]["success"]:return False
    for m in ("fixed","irregular"):
        x=v9.stats([r for r in a["trials"] if r["terrain"]==m]);y=v9.stats([r for r in b["trials"] if r["terrain"]==m])
        if any(x[k]>y[k] for k in ("falls","exits","obstacle_contacts")):return False
    return True
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache)
    actor=load_student(ROOT/"models/terrain_getup_student_v06.npz");c=json.loads(v9.BASE_CONFIG.read_text());c.update(waypoints=[[.60,0.],[2.,0.],[3.65,0.]],max_steps=1700)
    params=json.loads(v9.RP_CONFIG.read_text())["candidates"][1];d=json.loads(CONFIG.read_text());a.output.mkdir(parents=True,exist_ok=False)
    report={"scope":"original v09 physical obstacles, same state machine, ideal pose; footprint finite-target planning, preliminary; no default change","config":d,"boxes":v9.BOXES,"development":[]}
    def save():(a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    for t in d["candidates"]:
        rec={"params":t}
        for arm in ("v10_known_map","v10_range_map"):
            rec[arm]=evaluate(cache,path,actor,c,params,d["development"],arm,t)
            print("development",t,arm,rec[arm]["summary"],flush=True)
        report["development"].append(rec);save()
    chosen=max(report["development"],key=lambda r:tuple(sum(x) for x in zip(rank(r["v10_known_map"]),rank(r["v10_range_map"]))))["params"]
    report["selected"]=chosen
    for split in ("validation","test"):
        rows={};report[split]=rows
        for arm in ("v09_known_map","v09_range_map","v10_known_map","v10_range_map"):
            rows[arm]=evaluate(cache,path,actor,c,params,d[split],arm,chosen);print(split,arm,rows[arm]["summary"],flush=True);save()
        report[split+"_gate"]={m:gate(rows["v10_"+m],rows["v09_"+m]) for m in ("known_map","range_map")};save()
if __name__=="__main__":main()
