# SPDX-License-Identifier: Apache-2.0
"""Heading-aware online occupancy route planning with measured turn cost.
No geometry oracle, marker, true state, or change to physical guards.
"""
import heapq,math
import numpy as np
from training_public import nav_v01 as old,nav_memory_v64 as v64
from training_public.nav_censor_v82 import CensorTracker

# Fixed from the actual v175 development data, physical rates sampled offline:
# median forward speed 0.2631619659671702 m/s; median turn speed .4038416973009118 rad/s.
FORWARD_RATE=.2631619659671702
TURN_RATE=.4038416973009118
TURN_EQUIVALENT_M=FORWARD_RATE/TURN_RATE
MOVES=((-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1))
ANGLES=tuple(math.atan2(dy,dx) for dy,dx in MOVES)
def angle_gap(a,b):return abs(math.atan2(math.sin(a-b),math.cos(a-b)))
GAPS=tuple(tuple(angle_gap(a,b) for b in ANGLES) for a in ANGLES)
def path_cost(path,cost,yaw):
    length=0.;weighted=0.;turns=0.;prev=yaw
    for a,b in zip(path,path[1:]):
        dy,dx=b[0]-a[0],b[1]-a[1];d=math.hypot(dy,dx)
        heading=math.atan2(dy,dx);turns+=angle_gap(heading,prev);prev=heading
        length+=d*old.RES;weighted+=d*float(cost[b])*old.RES
    return dict(length_m=length,weighted_m=weighted,turn_rad=turns,estimated_objective_m=weighted+TURN_EQUIVALENT_M*turns)

def heading_path(blocked,cost,start,goal,yaw,penalty_m=TURN_EQUIVALENT_M):
    """A* in (cell, heading). Initial yaw exact; subsequent heading from grid edge.
    Existing blocked map, costs, boundary and diagonal corner checks unchanged.
    """
    ny,nx=blocked.shape
    def valid(y,x):return 0<=y<ny and 0<=x<nx and not blocked[y,x]
    if not valid(*start) or not valid(*goal):return [],0
    if start==goal:return [start],0
    if penalty_m<0 or not np.isfinite(cost).all() or float(np.min(cost))<1.:raise ValueError("invalid planning cost")
    # Initial heading uses a distinct sentinel to avoid rounding the first turn.
    root=(int(start[0]),int(start[1]),8);distance={root:0.};parent={}
    gy,gx=goal
    def h(y,x):return math.hypot(gy-y,gx-x)
    def heuristic(y,x,k):
        # Admissible: cell distance plus necessary rotation to any first move;
        # cell-only lower bound is deliberately used for simple correctness.
        return h(y,x)
    q=[(heuristic(*root),0.,root)];pops=0;weight=penalty_m/old.RES
    while q:
        _,d,u=heapq.heappop(q)
        if d!=distance[u]:continue
        pops+=1;y,x,k=u
        if (y,x)==goal:
            rev=[]
            while u!=root:
                rev.append((u[0],u[1]));u=parent[u]
            rev.append(start)
            return rev[::-1],pops
        for j,(dy,dx) in enumerate(MOVES):
            yy,xx=y+dy,x+dx
            if not valid(yy,xx) or (dy and dx and (not valid(y,xx) or not valid(yy,x))):continue
            v=(yy,xx,j);turn=angle_gap(yaw,ANGLES[j]) if k==8 else GAPS[k][j]
            nd=d+(math.sqrt(2) if dy and dx else 1.)*float(cost[yy,xx])+weight*turn
            if nd<distance.get(v,math.inf):
                distance[v]=nd;parent[v]=u;heapq.heappush(q,(nd+heuristic(*v),nd,v))
    return [],pops

class HeadingCostTracker(CensorTracker):
    def __init__(self):
        super().__init__("censor");self.heading_plans=[]
    def plan_path(self,blocked,cost,start,goal,yaw):
        p,pops=heading_path(blocked,cost,start,goal,yaw)
        # Same exact online map snapshot; comparator for diagnosis only.
        base=v64.pathfind(blocked,cost,start,goal)
        self.heading_plans.append(dict(tick=self.tick,start=[int(v) for v in start],goal=[int(v) for v in goal],yaw=yaw,
            expanded=pops,baseline_path_cells=len(base),candidate_path_cells=len(p),
            baseline_cost=path_cost(base,cost,yaw) if base else None,candidate_cost=path_cost(p,cost,yaw) if p else None))
        return p
