# SPDX-License-Identifier: Apache-2.0
"""Oracle native-model local residual selector for an observed missing touchdown.
Research-only simulation: exact dynamics, actual simulator integration state,
and exact fixture geometry. This is not an onboard terrain-sensing system.
No alteration to nominal schedule, physical effort-speed envelope or actual
support/clearance admission rule. Every candidate remains bounded at plant.
"""
import time
import numpy as np
import mujoco as mj
from training_public.terrain_ssqp_common_v118 import effort_limit,packhash
from training_public.terrain_damping_diagnostic_v187 import capture_contact,motor_request,NS
from training_public.terrain_distance_certificate_v153 import checked_certificate
from training_public.terrain_event_transfer_v140 import sphere_box_signed
from training_public.terrain_leg_clearance_v130 import limb_ids,RESERVE
from training_public.terrain_ssqp_flat_v115 import GUARD

RESIDUAL_NM=2.
MIN_GAIN_M=.0005
# Fixed axis and coupled thigh/calf alternatives; no data-fit parameter sweep.
CHOICES=[np.zeros(3)]
for j in range(3):
    for sign in (-1.,1.):
        a=np.zeros(3);a[j]=sign*RESIDUAL_NM;CHOICES.append(a)
for s in (-1.,1.):
    for t in (-1.,1.):
        CHOICES.append(np.array([0.,s,t])*RESIDUAL_NM/np.sqrt(2.))
CHOICES=np.asarray(CHOICES)

def activation(plan,stage,center,far_edge,erosion,height):
    """Only a second consecutive trailing-edge event after actual transfer.
    Keep the predecessor actual release, and do not alter the new release
    deadline. Continue through the scheduled stance if actual load is absent.
    """
    n="FR_foot"
    i=plan.g["foot_names"].index(n)
    for b,ev in sorted(plan.event_map.items()):
        prior=plan.event_map.get(b-plan.g["GAIT_PERIOD"])
        if not b-2<=stage<=b+4 or n not in ev["crossing"] or not prior or not prior["crossing"]:continue
        if prior["actual_release"] is None or prior["actual_release"]>stage:continue
        if ev["actual_release"] is not None or plan.rejected:continue
        if ev["streak"][i]>=3:continue
        p=np.asarray(ev["targets"][n])
        if p[2]>=height/2 or p[0]<far_edge+erosion or center[0]<far_edge+erosion:continue
        return ev
    return None

def residual_vector(a):
    a=np.asarray(a,float)
    assert a.shape==(3,) and np.isfinite(a).all() and np.linalg.norm(a)<=RESIDUAL_NM+1e-12
    out=np.zeros(12);out[3:6]=a
    return out

def add_optional_residual(req,residual):
    # The legacy path returns exactly the original array, no arithmetic change.
    return req if residual is None else req+residual

def choose_from_predictions(pred):
    """Candidate selection uses only same-start forecasts, not actual outcome.
    Hard 5mm sampled FR clearance, no new load/instability risk, don't sacrifice
    support of the other incoming leg. Baseline is returned on uncertainty.
    """
    base=pred[0]
    best=0;bestscore=0.
    for j,p in enumerate(pred[1:],1):
        if not p["valid"] or p["min_fr_edge_m"]<RESERVE or p["min_fr_nonfoot_m"]<RESERVE:continue
        if p["peak_nonfoot_N"]>=GUARD["nonfoot_N"] or p["peak_nonfoot_N"]>base["peak_nonfoot_N"]+1e-8:continue
        if p["side_samples"]>base["side_samples"] or p["other_streak"]<base["other_streak"]:continue
        if p["min_up"]<GUARD["fall_upright"] or p["min_root_z"]<GUARD["fall_z"]:continue
        if p["fr_streak"]<base["fr_streak"]:continue
        if p["min_up"]+1e-8<base["min_up"]-.02 or p["min_root_z"]+1e-8<base["min_root_z"]-.005:continue
        # Vertical touchdown tracking in metres, penalize lateral motion relative
        # to the original physically predicted trajectory, not idealized frame.
        # Incoming load improvement has priority but is not actual confirmation.
        gain=abs(base["fr_end_z"]-base["floor_contact_center_z"])-abs(p["fr_end_z"]-p["floor_contact_center_z"])
        horizontal=float(np.linalg.norm(np.asarray(p["fr_end_xy"])-np.asarray(base["fr_end_xy"])))
        score=gain-.25*horizontal-.0001*np.linalg.norm(p["residual_Nm"])
        if p["fr_streak"]>=3>base["fr_streak"]:score+=.02
        if score>=MIN_GAIN_M and score>bestscore:
            best=j;bestscore=float(score)
    return best,bestscore

class OracleLocalSelector:
    def __init__(self,m,qa,va,aid,base,feet,strip_id,far_edge,height,erosion):
        self.m=m;self.qa=qa;self.va=va;self.aid=aid;self.base=base;self.feet=feet
        self.strip=strip_id;self.far_edge=far_edge;self.height=height;self.erosion=erosion
        self.fr=feet[1];foot,*_,all_ids=limb_ids(m,"FR")
        assert foot==self.fr
        self.frids=[i for i in all_ids if i!=foot]
        self.state_spec=mj.mjtState.mjSTATE_INTEGRATION
        self.rows=[]

    def integration(self,d):
        s=np.empty(mj.mj_stateSize(self.m,self.state_spec))
        mj.mj_getState(self.m,d,s,self.state_spec)
        return s

    def forecast(self,start,ff,qref,vref,residual,event):
        m=self.m
        d=mj.MjData(m);mj.mj_setState(m,d,start,self.state_spec);mj.mj_forward(m,d)
        # mj_forward may modify warm-start/derived buffers; no live d touched.
        init_streak=np.asarray(event["streak"],int).copy()
        streak=init_streak.copy()
        min_edge=10.;min_nf=10.;peak_nonfoot=0.;side_samples=0;min_up=1.;min_z=10.
        valid=True;count=0;proof_count=0;cmd_max=0.
        for i in range(NS):
            req=motor_request(ff,qref,vref,d.qpos[self.qa],d.qvel[self.va],m.jnt_range[1:,:],residual)
            applied=effort_limit(req,d.qvel[self.va],m.actuator_ctrlrange[self.aid])
            cmd_max=max(cmd_max,float(np.max(np.abs(applied))))
            d.ctrl[self.aid]=applied;mj.mj_step(m,d);count+=1
            ground,top,side,nf=capture_contact(m,d,self.feet,self.strip)
            mj.mj_kinematics(m,d)
            side_samples+=int(np.count_nonzero(side>1.));peak_nonfoot=max(peak_nonfoot,nf)
            min_z=min(min_z,float(d.qpos[2]));min_up=min(min_up,float(d.xmat[self.base,8]))
            for name in event["incoming"]:
                j=("FL_foot","FR_foot","RL_foot","RR_foot").index(name)
                load=ground[j] if event["targets"][name][2]<self.height/2 else top[j]
                streak[j]=streak[j]+1 if load>1. else 0
            exact=sphere_box_signed(d.geom_xpos[self.fr],d.geom_xpos[self.strip],m.geom_size[self.strip],m.geom_size[self.fr,0],d.geom_xmat[self.strip].reshape(3,3))
            min_edge=min(min_edge,float(exact))
            for j in self.frids:
                c=checked_certificate(m,d,j,self.strip);proof_count+=1
                if c is None:valid=False;break
                min_nf=min(min_nf,c["lower_m"])
            if any(w.number for w in d.warning) or not np.isfinite(np.r_[d.qpos,d.qvel,ground,top,side,nf]).all():
                valid=False;break
        j=next(("FL_foot","FR_foot","RL_foot","RR_foot").index(n) for n in event["incoming"] if n!="FR_foot")
        return dict(residual_Nm=residual[3:6].tolist(),valid=bool(valid and count==NS),steps=count,proof_queries=proof_count,
            min_fr_edge_m=min_edge,min_fr_nonfoot_m=min_nf,peak_nonfoot_N=peak_nonfoot,side_samples=side_samples,
            min_up=min_up,min_root_z=min_z,fr_streak=int(streak[1]),other_streak=int(streak[j]),
            fr_end_z=float(d.geom_xpos[self.fr,2]),fr_end_xy=d.geom_xpos[self.fr,:2].tolist(),
            floor_contact_center_z=float(m.geom_size[self.fr,0]),peak_applied_Nm=cmd_max,
            branch_final_qpos=d.qpos.tolist(),branch_final_qvel=d.qvel.tolist())

    def select(self,d,plan,stage,ff,qref,vref):
        ev=activation(plan,stage,d.geom_xpos[self.fr],self.far_edge,self.erosion,self.height)
        if ev is None:return None
        start=self.integration(d);t=time.perf_counter()
        pred=[self.forecast(start,ff,qref,vref,residual_vector(a),ev) for a in CHOICES]
        chosen,score=choose_from_predictions(pred) if pred[0]["valid"] else (0,0.)
        wall=time.perf_counter()-t
        assert np.array_equal(start,self.integration(d)),"candidate forecasts modified live simulator state"
        self.rows.append(dict(stage=stage,boundary=ev["boundary"],start_sha=packhash(start),
            initial_fr_center=d.geom_xpos[self.fr].tolist(),incoming=ev["incoming"],streak=ev["streak"].tolist(),
            target=ev["targets"]["FR_foot"],seconds=wall,chosen=chosen,estimated_gain_m=score,branches=pred))
        return residual_vector(CHOICES[chosen])

