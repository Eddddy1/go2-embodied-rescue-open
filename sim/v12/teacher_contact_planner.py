# SPDX-License-Identifier: Apache-2.0
"""Offline SE(2) A* with the actual robot/scene contact geometry.

This is a privileged teacher tool, not a runtime policy input or submission.
It handles low ground and low thresholds; elevated modules remain the motion
teacher's existing stage. Never modifies the canonical MJB or running model.
"""
from __future__ import annotations

import heapq
import itertools
import math

import mujoco
import numpy as np

from sim.v9.runtime import V9Runtime,DEFAULT_JOINT_POSITION


class Dummy:
    def reset(self):pass


def quaternion(roll,pitch,yaw):
    cr,sr=math.cos(roll/2),math.sin(roll/2);cp,sp=math.cos(pitch/2),math.sin(pitch/2)
    cy,sy=math.cos(yaw/2),math.sin(yaw/2)
    return [cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy]


class TeacherContactPlanner:
    def __init__(self,task,resolution=.10,margin=.04):
        self.r=V9Runtime(task,Dummy());self.r.reset();self.resolution=resolution
        self.model,self.data=self.r.model,self.r.data
        bodies={self.r.base_id}
        for i in range(self.model.nbody):
            p=i
            while p:
                if p==self.r.base_id:bodies.add(i);break
                p=int(self.model.body_parentid[p])
        self.robot=np.isin(self.model.geom_bodyid,list(bodies))
        self.feet={mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,n) for n in ('FR','FL','RR','RL')}
        targets=[task.manifest.get('target',{})]+task.manifest.get('targets',[])
        self.movable_targets={mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,t['geom'])
                              for t in targets if t.get('geom')}
        # Dedicated planner model only: larger margins create footprint
        # inflation without altering any actual rollout's physics model.
        self.model.geom_group[self.robot]=5
        self.model.geom_margin[self.robot]=np.maximum(self.model.geom_margin[self.robot],margin)
        self.ray_groups=np.array([1,0,0,1,0,0],np.uint8)
        self.heights={};self.free={};self.counter=itertools.count();self.queries=0

    def height(self,x,y):
        key=(round(x,4),round(y,4))
        if key in self.heights:return self.heights[key]
        geom=np.empty(1,np.int32)
        d=mujoco.mj_ray(self.model,self.data,np.array([x,y,.40]),np.array([0.,0.,-1.]),
                        self.ray_groups,True,-1,geom)
        h=.40-float(d) if d>=0 else None
        if h is not None and not -.08<=h<.38:h=None
        self.heights[key]=h;return h

    def valid(self,x,y,yaw):
        key=(round(x,4),round(y,4),round(yaw%(2*math.pi),4))
        if key in self.free:return self.free[key]
        if not (.18<x<11.82 and .18<y<9.82):return False
        h=self.height(x,y)
        if h is None:return False
        hm=[self.height(x+.05,y),self.height(x-.05,y),self.height(x,y+.05),self.height(x,y-.05)]
        if any(v is None for v in hm):return False
        gx=(hm[0]-hm[1])/.10;gy=(hm[2]-hm[3])/.10
        if max(abs(gx),abs(gy))>.6:return False
        c,s=math.cos(yaw),math.sin(yaw)
        pitch=math.atan(-(gx*c+gy*s));roll=math.atan(-gx*s+gy*c)
        self.data.qpos[self.r.base_qadr:self.r.base_qadr+7]=[x,y,h+.30,*quaternion(roll,pitch,yaw)]
        self.data.qpos[self.r.qadr]=DEFAULT_JOINT_POSITION
        self.data.qvel[:]=0;mujoco.mj_forward(self.model,self.data);self.queries+=1
        good=True
        for contact in self.data.contact[:self.data.ncon]:
            a,b=int(contact.geom1),int(contact.geom2)
            if a in self.movable_targets or b in self.movable_targets:continue
            if bool(self.robot[a])==bool(self.robot[b]):continue
            robot=a if self.robot[a] else b
            if robot in self.feet and abs(float(contact.frame[2]))>.65 and contact.dist>-.03:continue
            if contact.dist<.02:good=False;break
        self.free[key]=good;return good

    def direct(self,start,goal):
        start=np.asarray(start);goal=np.asarray(goal)
        yaw=math.atan2(goal[1]-start[1],goal[0]-start[0])
        return all(self.valid(*xy,yaw) for xy in np.linspace(start[:2],goal[:2],max(2,int(np.linalg.norm(goal[:2]-start[:2])/.08))))

    def plan(self,start,goal,*,padding=1.,max_nodes=18000):
        start=np.asarray(start);goal=np.asarray(goal)
        low=np.maximum(np.minimum(start[:2],goal[:2])-padding,[.2,.2])
        high=np.minimum(np.maximum(start[:2],goal[:2])+padding,[11.8,9.8])
        def point(node):return low+np.array(node[:2])*self.resolution
        def angle(node):return node[2]*math.pi/4
        def inside(node):
            xy=point(node);return bool(np.all(xy>=low) and np.all(xy<=high))
        initial=(*np.rint((start[:2]-low)/self.resolution).astype(int),int(round(start[2]/(math.pi/4)))%8)
        def heuristic(node):return float(np.linalg.norm(point(node)-goal[:2]))
        queue=[(heuristic(initial),next(self.counter),initial)];distance={initial:0.};parents={};expanded=0;end=None;closed=set()
        while queue and expanded<max_nodes:
            _,_,current=heapq.heappop(queue)
            if current in closed:continue
            closed.add(current);expanded+=1;xy=point(current);theta=angle(current)
            if np.linalg.norm(xy-goal[:2])<=.25 and self.valid(*xy,theta):end=current;break
            for turn in (-1,1):
                n=(*current[:2],(current[2]+turn)%8)
                if not self.valid(*xy,theta+turn*math.pi/8) or not self.valid(*xy,angle(n)):continue
                cost=distance[current]+.08
                if cost<distance.get(n,float('inf')):
                    distance[n]=cost;parents[n]=current;heapq.heappush(queue,(cost+heuristic(n),next(self.counter),n))
            dx,dy=int(round(math.cos(theta))),int(round(math.sin(theta)))
            n=(current[0]+dx,current[1]+dy,current[2]);p=point(n)
            if not inside(n) or not self.valid(*p,theta):continue
            mid=(p+xy)*.5
            if not self.valid(*mid,theta):continue
            h0,h1=self.height(*xy),self.height(*p)
            if h0 is None or h1 is None or abs(h1-h0)>.08:continue
            cost=distance[current]+math.hypot(dx,dy)*self.resolution
            if cost<distance.get(n,float('inf')):
                distance[n]=cost;parents[n]=current;heapq.heappush(queue,(cost+heuristic(n),next(self.counter),n))
        if end is None:return {'success':False,'expanded':expanded,'queries':self.queries,'path':[]}
        nodes=[end]
        while nodes[-1]!=initial:nodes.append(parents[nodes[-1]])
        nodes.reverse();path=[]
        for n in nodes:
            p=point(n).tolist()
            if path and np.linalg.norm(np.array(path[-1])-p)<.02:continue
            path.append(p)
        return {'success':True,'expanded':expanded,'queries':self.queries,'path':path,
                'scope':'offline contact-aware teacher path, not a map observed by Agent'}
