# SPDX-License-Identifier: Apache-2.0
"""Offline-style, same-native-state clearance certificate (diagnostic only).
For any unit direction u, separation between projections of two convex solids
is <= physical Euclidean distance. Exact primitive support functions certify
the lower bound independently of the accuracy of a native closest-point query.
No changes to existing gate, dynamics, or control.
"""
import numpy as np
import mujoco as mj
from training_public.terrain_leg_clearance_v130 import limb_ids,obb_aabb_distance_lower_bound
from training_public.terrain_event_transfer_v140 import sphere_box_signed

def extent(kind,size,R,u):
    q=R.T@u
    if kind==int(mj.mjtGeom.mjGEOM_BOX):return float(np.abs(q)@size)
    if kind==int(mj.mjtGeom.mjGEOM_CYLINDER):return float(size[0]*np.linalg.norm(q[:2])+size[1]*abs(q[2]))
    if kind==int(mj.mjtGeom.mjGEOM_SPHERE):return float(size[0])
    if kind==int(mj.mjtGeom.mjGEOM_CAPSULE):return float(size[0]+size[1]*abs(q[2]))
    raise ValueError(f"unsupported primitive {kind}")

def separation(m,d,a,b,axis):
    u=np.asarray(axis,float);norm=np.linalg.norm(u)
    if not np.isfinite(norm) or norm<1e-12:return 0.
    u=u/norm
    A=d.geom_xmat[a].reshape(3,3);B=d.geom_xmat[b].reshape(3,3)
    gap=abs(float((d.geom_xpos[b]-d.geom_xpos[a])@u))-extent(int(m.geom_type[a]),m.geom_size[a],A,u)-extent(int(m.geom_type[b]),m.geom_size[b],B,u)
    return max(0.,gap-1e-10) # conservative floating-point slack

def certificate(m,d,a,b):
    witness=np.zeros(6);raw=float(mj.mj_geomDistance(m,d,a,b,10.,witness))
    # No assumption that native closest endpoints are valid; only use their
    # direction as a candidate, then independently evaluate exact projections.
    A=d.geom_xmat[a].reshape(3,3);B=d.geom_xmat[b].reshape(3,3)
    axes=[witness[3:]-witness[:3],d.geom_xpos[b]-d.geom_xpos[a],*A.T,*B.T]
    axes.extend(np.cross(A[:,i],B[:,j]) for i in range(3) for j in range(3))
    vals=[separation(m,d,a,b,u) for u in axes];i=int(np.argmax(vals))
    aabb=obb_aabb_distance_lower_bound(m,d,a,b)
    return dict(geom=int(a),geom_kind=int(m.geom_type[a]),raw_m=raw,aabb_m=aabb,projection_m=vals[i],lower_m=max(aabb,vals[i]),axis=axes[i].tolist(),native_witness=witness.tolist(),axis_index=i,center=d.geom_xpos[a].tolist(),rotation=A.tolist(),size=m.geom_size[a].tolist())

class Capture:
    def __init__(self,m,strip):
        self.m=m;self.strip=strip
        self.foot,*_,self.ids=limb_ids(m,"FL")
        self.rows=[]
    def record(self,d,step,stage,top,ground,side):
        if not 166<=stage<=174:return
        r=[certificate(self.m,d,i,self.strip) for i in self.ids]
        w=d.geom_xpos[self.foot];b=self.strip
        exact=float(sphere_box_signed(w,d.geom_xpos[b],self.m.geom_size[b],self.m.geom_size[self.foot,0],d.geom_xmat[b].reshape(3,3)))
        self.rows.append(dict(step=step,stage=stage,foot_center=w.tolist(),top_N=float(top[0]),ground_N=float(ground[0]),side_N=float(side[0]),exact_sphere_m=exact,geoms=r))
