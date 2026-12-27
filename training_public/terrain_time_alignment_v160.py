# SPDX-License-Identifier: Apache-2.0
"""Time-alignment of FR feedback reference during known-geometry exit.
A diagnostic/candidate only; no change to actuator envelope, contact guard,
foot target geometry or the physical integration budget.
"""
import numpy as np
import mujoco as mj

def active_fr_descent(plan,stage,far_edge,height,erosion):
    n="FR_foot";p=plan.latest[n]
    if not p["swing"] or p["target"][0]<far_edge+erosion:return False
    # Only a consecutive, actually released previous event; no stage constant,
    # no modification of the lift/apex or after planned contact.
    if p["target"][2]>=height+.03-1e-10:return False
    period=plan.g["GAIT_PERIOD"]
    for b,ev in plan.event_map.items():
        if n not in ev["crossing"] or not b-2<=stage<=b+2:continue
        prior=plan.event_map.get(b-period)
        if prior and prior["crossing"] and prior["actual_release"] is not None and prior["actual_release"]<=stage:return True
    return False

def velocity_reference(v0,v1,substep,enabled):
    out=np.asarray(v1,float).copy()
    if enabled:
        if not 0<=substep<12:raise ValueError("native substep out of range")
        alpha=(substep+1)/12.
        out[3:6]=(1-alpha)*np.asarray(v0)[3:6]+alpha*out[3:6]
    return out

def model_comparison(m,upm):
    """Same-name MuJoCo model comparison; upstream XML proxy, not a direct
    assertion about Pinocchio's internal coordinates/forces or causal effect."""
    body=[]
    for i in range(1,m.nbody):
        n=mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,i)
        j=mj.mj_name2id(upm,mj.mjtObj.mjOBJ_BODY,n) if n else -1
        if j<0:continue
        body.append(dict(name=n,actual_mass=float(m.body_mass[i]),upstream_mass=float(upm.body_mass[j]),
            actual_inertia=m.body_inertia[i].tolist(),upstream_inertia=upm.body_inertia[j].tolist(),
            actual_ipos=m.body_ipos[i].tolist(),upstream_ipos=upm.body_ipos[j].tolist(),
            actual_iquat=m.body_iquat[i].tolist(),upstream_iquat=upm.body_iquat[j].tolist()))
    joints=[]
    for i in range(1,m.njnt):
        n=mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i)
        j=mj.mj_name2id(upm,mj.mjtObj.mjOBJ_JOINT,n) if n else -1
        if j<0:continue
        a,b=int(m.jnt_dofadr[i]),int(upm.jnt_dofadr[j])
        joints.append(dict(name=n,actual_damping=float(m.dof_damping[a]),upstream_damping=float(upm.dof_damping[b]),
            actual_armature=float(m.dof_armature[a]),upstream_armature=float(upm.dof_armature[b]),
            actual_frictionloss=float(m.dof_frictionloss[a]),upstream_frictionloss=float(upm.dof_frictionloss[b])))
    return dict(bodies=body,joints=joints,actual_total_mass=float(sum(m.body_mass)),upstream_total_mass=float(sum(upm.body_mass)))
