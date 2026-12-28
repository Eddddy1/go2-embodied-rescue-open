# SPDX-License-Identifier: Apache-2.0
"""Single original raised strip, known-geometry local feasibility.
Physics identical across arms; no hardware control or whole-course claim.
"""
import argparse,json,lzma,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import mujoco as mj
import numpy as np
from training_public.terrain_ssqp_common_v118 import plant,effort_limit,packhash,SCENE,DOMAINS,NAMES
from training_public.terrain_ssqp_flat_v115 import load_example,GUARD,DT,STAGE,angles
from training_public.terrain_ssqp_startup_v121 import StartupTerminalPlan,START_STAGE

X0=.77;X1=1.23;H=.05;Y=1.2
STRIP_SPEC=(1.,0.,.23,1.2,.05)
RADIUS=.022;EROSION=.032
END=260;STEPS=3360
ARMS=("blind","oracle_soft","oracle_region")
STRIP_SCENE=SCENE.replace("</worldbody>",'<geom name="terrain_0" type="box" pos="1 0 .025" size=".23 1.2 .025" friction=".9 .01 .001" group="5"/></worldbody>')

def schedule():
    a=[np.zeros(3)]
    for k in range(1,STEPS//12+1):
        goal=np.array([.30,0.,0.]) if .6<=k*STAGE<6. else np.zeros(3)
        a.append(a[-1]+np.clip(goal-a[-1],-np.array([1.,1.,2.])*STAGE,np.array([1.,1.,2.])*STAGE))
    return np.asarray(a)

def safe_target(p):
    """Projected nominal foot target to nearest safe patch in x.
    Full strip spans the permitted y corridor. At a vertical edge,
    erode by foot radius plus 10 mm reserve. Idempotent.
    """
    a=np.asarray(p,float).copy();x=a[0]
    if x<X0-EROSION:a[2]=0.
    elif x<=X0+EROSION:
        a[0]=X0-EROSION if x<X0 else X0+EROSION
        a[2]=0. if x<X0 else H
    elif x<X1-EROSION:a[2]=H
    elif x<=X1+EROSION:
        a[0]=X1-EROSION if x<=X1 else X1+EROSION
        a[2]=H if x<=X1 else 0.
    else:a[2]=0.
    return a

def smooth(q):
    q=np.clip(q,0.,1.);return .5-.5*np.cos(np.pi*q)

def swing_ref(a,b,phase,nominal_height):
    # For a transition across an inflated vertical edge, lift before
    # horizontal sweep and lower after. Same landing targets all arms
    # in oracle variants; stance patch plane selected by target.
    crosses=(min(a[0],b[0])<X0+EROSION and max(a[0],b[0])>X0-EROSION) or (min(a[0],b[0])<X1+EROSION and max(a[0],b[0])>X1-EROSION)
    if not crosses:
        p=(1-smooth(phase))*a+smooth(phase)*b;p[2]+=nominal_height*np.sin(np.pi*phase)**2
        return p
    # .2/.8 time partition, horizontal stationary during vertical
    # rise/fall. 3 cm clearance above the higher physical surface.
    prog=smooth((phase-.2)/.6);p=(1-prog)*a+prog*b
    peak=max(a[2],b[2],H)+.03
    if phase<.2:p[2]=a[2]+(peak-a[2])*smooth(phase/.2)
    elif phase>.8:p[2]=peak+(b[2]-peak)*smooth((phase-.8)/.2)
    else:p[2]=peak
    return p

def inject_regions(g):
    """Model dimensions held identical across arms; inactive for blind/soft.
    Construct before finalization. Stagewise frame translation bounds.
    """
    ssqpy=g["ssqpy"];model=g["model"];regions={}
    for n in g["foot_names"]:
        regions[n]=[]
        for k in range(g["mpc_H"]):
            cb=ssqpy.model.constraints.FrameTranslationBound(model,n,np.array([-3.,-.8,-10.]),np.array([5.,.8,10.]))
            model.addConstraints(k,cb);cb.set_enabled(False)
            regions[n].append(cb)
    g["region_bounds"]=regions

class StripPlan(StartupTerminalPlan):
    def __init__(self,g,d,feet,arm,exit_x=None):
        super().__init__(g,d,feet,end_stage=END)
        self.arm=arm;self.geometry=arm!="blind";self.regions=arm=="oracle_region"
        self.latest={};self.horizon_events=[]
        self.planes={h:g["ssqpy"].model.terrain.FlatTerrain(base_height=h) for h in (0.,H)}
        self.frame_z=float(g.get("fl_far_frame_z",0.))
        if self.frame_z:self.planes[self.frame_z]=g["ssqpy"].model.terrain.FlatTerrain(base_height=self.frame_z)
        if self.geometry:
            oldhold=g["foothold"];oldfoot=g["foot_reference"]
            def foothold(name,period):
                p=safe_target(oldhold(name,period))
                entry=g.get("entry_x")
                if entry is not None and p[2]==0. and p[0]<X0 and p[0]>entry:p[0]=entry
                exit_target=g.get("exit_by_foot",{}).get(name,exit_x)
                if exit_target is not None and p[0]>=X1+EROSION and p[0]<exit_target:p[0]=exit_target
                return p
            def foot(name,k):
                if k<START_STAGE:return oldfoot(name,k)
                period,phase=divmod(k,g["GAIT_PERIOD"]);phase/=g["GAIT_PERIOD"]
                if name not in g["SWING_PAIRS"][period%2]:return foothold(name,period-1),False
                return swing_ref(foothold(name,period-2),foothold(name,period),phase,g["step_height"]),True
            g["foothold"]=foothold;g["foot_reference"]=foot
    def update(self,stage):
        super().update(stage)
        g=self.g;self.latest={}
        for i in range(g["mpc_H"]):
            k=stage+i
            stance_z=[]
            for n in g["foot_names"]:
                if k>=END:
                    landing,pose=self.terminal_future
                    p=np.asarray(landing[n]);swing=False
                else:p,swing=g["foot_reference"](n,k)
                if k<START_STAGE:swing=False;p=self.startfeet[n]
                cost,con=g["foot_funcs"][n][i]
                # Physical plan p stays on the real surface. Shift only the
                # optimizer frame reference after the far edge; smoothly taper
                # the offset to zero at the existing swing apex.
                frame_offset=self.frame_z*float(np.clip(1.-p[2]/(H+.03),0.,1.)) if n=="FL_foot" and p[0]>=X1+EROSION else 0.
                if frame_offset:
                    frame_p=np.asarray(p,float).copy();frame_p[2]+=frame_offset;cost.set_desired_translation(frame_p)
                cb=g["region_bounds"][n][i]
                if self.geometry:
                    # For swing the contact constraint is disabled; do not
                    # impose a support patch bound on the moving foot.
                    if not swing:
                        h=H if p[2]>H/2 else 0.
                        con.set_terrain(self.planes[self.frame_z if frame_offset and h==0. else h]);stance_z.append(h)
                        if self.regions:
                            if h>0:lo,hi=X0+EROSION,X1-EROSION
                            elif p[0]<X0:
                                lo,hi=-3.,X0-EROSION
                                if g.get("entry_region") and g.get("entry_x") is not None:hi=min(hi,g["entry_x"])
                            else:lo,hi=X1+EROSION,5.
                            cb.set_lower_bound(np.array([lo,-.8,-10.]));cb.set_upper_bound(np.array([hi,.8,10.]));cb.set_enabled(True)
                        else:cb.set_enabled(False)
                    else:cb.set_enabled(False)
                else:cb.set_enabled(False)
                if i==0:self.latest[n]=dict(target=np.asarray(p).tolist(),swing=bool(swing),plane=float(H if self.geometry and not swing and p[2]>H/2 else 0.))
            if self.geometry and stance_z:
                if k<START_STAGE:pos=self.root.copy()
                elif k>=END:pos=np.r_[self.terminal_future[1][:2],g["base_height"]]
                else:pos=np.r_[g["poses"][k-g["pose_stage"]][:2],g["base_height"]]
                pos[2]+=float(np.mean(stance_z));g["base_costs"][i].set_desired_translation(pos)

class Envelope:
    # Same conservative collision AABB contract as v10, avoiding import of training stack.
    def __init__(self,m):
        self.ids=np.flatnonzero((m.geom_bodyid>0)&((m.geom_contype!=0)|(m.geom_conaffinity!=0)))
        self.box=m.geom_aabb[self.ids].copy()
    def bounds(self,d):
        R=d.geom_xmat[self.ids].reshape(-1,3,3)
        center=d.geom_xpos[self.ids]+np.einsum("nij,nj->ni",R,self.box[:,:3])
        half=np.einsum("nij,nj->ni",abs(R),self.box[:,3:])
        return (center-half).min(0),(center+half).max(0)

def run_one(task):
    upstream,cache,split,domain,seed,pose,arm,*extra=task
    options=extra[0] if extra else {}
    m,d,qa,va,aid,base,feet,contract=plant(cache,domain,seed,pose,scene_xml=STRIP_SCENE)
    strip=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"terrain_0")
    cx,cy,hx,hy,height=STRIP_SPEC
    assert np.allclose(m.geom_pos[strip],[cx,cy,height/2]) and np.allclose(m.geom_size[strip],[hx,hy,height/2])
    env=Envelope(m);cmd=schedule()
    planner_mode=options.get("planner_limit_mode")
    if planner_mode:
        from training_public.terrain_planner_limits_v157 import finalize_options,planner_receipt
        g=load_example(upstream,before_finalize=inject_regions,finalize_options=lambda g:finalize_options(g,planner_mode))
        model_limit_receipt=planner_receipt(g,planner_mode)
    else:
        g=load_example(upstream,before_finalize=inject_regions)
        model_limit_receipt=None
    assert g.get("region_bounds"),"pre-finalize bounds were not attached"
    g["entry_x"]=options.get("entry_x");g["entry_region"]=options.get("entry_region",False)
    g["exit_by_foot"]=options.get("exit_by_foot",{})
    g["fl_far_frame_z"]=options.get("fl_far_frame_z",0.)
    g["record_prospective_certificate"]=options.get("record_prospective_certificate",False)
    g["early_exit_drop"]=options.get("early_exit_drop",{})
    if g["entry_x"] is not None:assert g["entry_x"]<=X0-EROSION
    if options.get("event_transfer"):
        from training_public.terrain_event_transfer_v140 import EventTransferPlan
        plan=EventTransferPlan(g,d,feet,arm,options.get("exit_x"),options["event_transfer"])
    elif options.get("late_transfer"):
        from training_public.terrain_late_transfer_v136 import LateTransferPlan
        plan=LateTransferPlan(g,d,feet,arm,options.get("exit_x"),options["late_transfer"])
    elif options.get("overlap_mode"):
        from training_public.terrain_support_overlap_v133 import OverlapPlan
        plan=OverlapPlan(g,d,feet,arm,options.get("exit_x"),options["overlap_mode"])
    else:plan=StripPlan(g,d,feet,arm,exit_x=options.get("exit_x"))
    plan.update(0)
    all_capture=None;contact_sync=None;contact_resolver=None;certificate_capture=None
    if options.get("record_certificate"):
        from training_public.terrain_distance_certificate_v153 import Capture
        certificate_capture=Capture(m,strip)
    if options.get("contact_resolve"):
        from training_public.terrain_contact_resolve_v145 import ContactResolver
        contact_resolver=ContactResolver(m,strip,feet)
    if options.get("contact_sync"):
        from training_public.terrain_contact_sync_v142 import ContactSync
        contact_sync=ContactSync(m,strip,feet)
    if options.get("record_all_geometry"):
        from training_public.terrain_all_leg_audit_v139 import AllLegCapture
        all_capture=AllLegCapture(m,d,strip,g)
    g["mpc"]=g["ssqpy"].solvers.MPC(g["model"],g["ssqp_params"],sqp_iters=3,qp_iters=100,keep_convergence_data=True)
    state=g["clip_joints_to_limits"](g["mujoco_to_ssqp_state"](np.r_[d.qpos,d.qvel]),m);g["mpc"].reinitialize(state)
    upm=g["mjmodel"];upnames=[mj.mj_id2name(upm,mj.mjtObj.mjOBJ_ACTUATOR,i) for i in range(12)]
    reorder=np.array([upnames.index(n.removesuffix("_joint")) for n in NAMES])
    assert set(reorder)==set(range(12))
    time_mode=options.get("time_alignment_mode")
    if time_mode:
        from training_public.terrain_time_alignment_v160 import active_fr_descent,velocity_reference,model_comparison
        assert time_mode in ("endpoint","interpolated")
        timing_model_comparison=model_comparison(m,upm)
    else:timing_model_comparison=None
    timing_stages=[]
    local_selector=None;local_residual=None
    if options.get("local_selector_v188"):
        from training_public.terrain_local_selector_v188 import OracleLocalSelector,add_optional_residual
        local_selector=OracleLocalSelector(m,qa,va,aid,base,feet,strip,X1,H,EROSION)
    rows=[];solves=[];status="COMPLETE";error=None;steps=0;peak_nf=0.;peak_total=0.;clips=0;peak_req=0.;peak_applied=0.;peak_joint=0.;peak_edge=0.;rear_clear=False;peak_slip=0.;force=np.zeros(6);jac=np.zeros((3,m.nv))
    stop_receipt=None;predicted=None;snapshots=[];admissions=[];geometry_trace=[];end_states=[];entry_tracking=[]
    top_steps=np.zeros(4,dtype=int);side_steps=np.zeros(4,dtype=int);ground_steps=np.zeros(4,dtype=int);edge_loaded_steps=np.zeros(4,dtype=int);mismatch_steps=np.zeros(4,dtype=int);foot_peak_top=np.zeros(4)
    for step in range(STEPS):
        stage=step//12
        state=g["clip_joints_to_limits"](g["mujoco_to_ssqp_state"](np.r_[d.qpos,d.qvel]),m)
        if step%12==0:
            if getattr(plan,"rejected",False):status="SUPPORT_TRANSFER_REJECT";break
            if options.get("guard_descend",False) and stage>=START_STAGE and stage<END:
                from training_public.terrain_leg_clearance_v130 import vertical_scan
                phase=stage%g["GAIT_PERIOD"];period=stage//g["GAIT_PERIOD"]
                # Anticipate lowering of a foot crossing the far edge.
                # At the boundary also require actual ground support before
                # allowing the next pair's scheduled contact switch.
                if phase in (8,9,0):
                    pp=period-1 if phase==0 else period
                    pair=g["SWING_PAIRS"][pp%2]
                    for n in pair:
                        src=g["foothold"](n,pp-2);dst=g["foothold"](n,pp)
                        if src[2]<H/2 or dst[2]>H/2 or dst[0]<X1+EROSION:continue
                        leg=n.split("_")[0];j=g["foot_names"].index(n)
                        check=vertical_scan(m,d,leg)
                        supported=None
                        if phase==0:
                            supported=False
                            for kk in range(d.ncon):
                                cc=d.contact[kk]
                                if feet[j] not in (cc.geom1,cc.geom2):continue
                                other=int(cc.geom2 if cc.geom1==feet[j] else cc.geom1)
                                if other==mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"floor"):
                                    ff=np.zeros(6);mj.mj_contactForce(m,d,kk,ff)
                                    supported|=bool(ff[0]>1.)
                        decision=check["admitted"] and (supported is not False)
                        admissions.append(dict(stage=stage,leg=leg,source=src.tolist(),target=dst.tolist(),ground_support=supported,admitted=decision,scan=check))
                        if not decision:
                            status="DESCENT_ADMISSION_REJECT";break
                    if status!="COMPLETE":break
            if options.get("capture",False) and 160<=stage<=172:
                integ=np.zeros(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION))
                mj.mj_getState(m,d,integ,mj.mjtState.mjSTATE_INTEGRATION)
                snapshots.append(dict(stage=stage,step=step,time=float(d.time),qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),ctrl=d.ctrl.tolist(),integration=integ.tolist(),sha=packhash(integ),feet=d.geom_xpos[feet].tolist(),plan=plan.latest,strip=int(strip)))
            t=time.perf_counter()
            try:
                x,u=g["mpc"].step(state);xk=g["ssqp_to_mujoco_state"](x.stage(1));uk=g["ssqp_to_mujoco_control"](np.r_[np.zeros(6),g["model"].getActuatedTorqueVector(state,u.stage(0),g["model"].getStageForces(0))])
                cv=g["mpc"].getConvergenceData();v=cv[-1] if len(cv) else None
                solves.append(dict(step=step,seconds=time.perf_counter()-t,max_iter_reached=bool(v.max_iter_reached) if v else None,loose_success=bool(v.loose_success) if v else None,stage_gap=float(v.trajectory_stage_gap) if v else None,constraint_violation=float(v.trajectory_constraint_violation) if v else None,iterations=int(v.iterations) if v else None))
                predicted=[np.asarray(g["model"].forwardKinematics(x.stage(1)[:19],n)[0]).tolist() for n in g["foot_names"]]
                if local_selector is not None:
                    local_residual=local_selector.select(d,plan,stage,uk[6:18][reorder],xk[7:19],xk[25:])
                if time_mode:
                    xstart=g["ssqp_to_mujoco_state"](x.stage(0))
                    timing_active=active_fr_descent(plan,stage,X1,H,EROSION)
                    if 174<=stage<=185 or timing_active:
                        predicted_acc=np.asarray(g["model"].getFullAccelerationVector(state,u.stage(0),g["model"].getStageForces(0)))
                        timing_stages.append(dict(stage=stage,active=timing_active,actual_initial=state.tolist(),
                            predicted_start=np.asarray(x.stage(0)).tolist(),predicted_end=np.asarray(x.stage(1)).tolist(),
                            model_control=np.asarray(u.stage(0)).tolist(),model_acceleration=predicted_acc.tolist(),
                            force_frames=list(g["model"].getOrderedForceFrames(0))))
                if options.get("capture",False) and 160<=stage<=172:snapshots[-1]["predicted_next_qpos"]=xk[:19].tolist()
            except (RuntimeError,ValueError) as exc:status="SOLVER_FAILURE";error=str(exc);break
        pos_pd=g["ssqp_to_mujoco_ctrl_kin"](g["Kp"]*(xk[7:19]-state[7:19]))
        vref=xk[25:]
        if time_mode:
            vref=velocity_reference(xstart[25:],xk[25:],step%12, time_mode=="interpolated" and timing_active)
        vel_pd=g["ssqp_to_mujoco_ctrl_kin"](g["Kd"]*(vref-state[25:]))
        ff=uk[6:18]
        req=(pos_pd+vel_pd+ff)[reorder]
        if local_selector is not None:req=add_optional_residual(req,local_residual)
        if not np.isfinite(req).all():status="NUMERIC_INVALID";break
        applied=effort_limit(req,d.qvel[va],m.actuator_ctrlrange[aid]);clips+=int(np.count_nonzero(abs(req-applied)>1e-8));peak_req=max(peak_req,float(max(abs(req))));peak_applied=max(peak_applied,float(max(abs(applied))));peak_joint=max(peak_joint,float(max(abs(d.qvel[va]))));d.ctrl[aid]=applied
        entry_pre=None
        if options.get("record_entry_tracking") and 150<=stage<=options.get("tracking_end_stage",175):
            near=plan.latest["RL_foot"]
            entry_pre=dict(step=steps+1,stage=stage,requested=req.tolist(),applied=applied.tolist(),joint_velocity=d.qvel[va].tolist(),
                rl_clip_count=int(np.count_nonzero(abs(req[6:9]-applied[6:9])>1e-8)),
                rl_near_stance=bool(not near["swing"] and near["plane"]==0. and X0-.10<=near["target"][0]<X0),
                rl_target=near["target"],predicted_next=predicted)
            if options.get("record_torque_components"):
                torque_lo=np.maximum(np.clip(-23.5*(1+d.qvel[va]/30.),-23.5,0.),m.actuator_ctrlrange[aid,0])
                torque_hi=np.minimum(np.clip(23.5*(1-d.qvel[va]/30.),0.,23.5),m.actuator_ctrlrange[aid,1])
                assert np.allclose((pos_pd+vel_pd+ff)[reorder]+(local_residual if local_residual is not None else 0.),req,atol=1e-12,rtol=0)
                if local_selector is not None:entry_pre["local_residual_Nm"]=(local_residual if local_residual is not None else np.zeros(12)).tolist()
                assert np.allclose(np.clip(req,torque_lo,torque_hi),applied,atol=1e-12,rtol=0)
                entry_pre.update(feedforward=ff[reorder].tolist(),pd_position=pos_pd[reorder].tolist(),pd_velocity=vel_pd[reorder].tolist(),
                    physical_lo=torque_lo.tolist(),physical_hi=torque_hi.tolist())
            if time_mode and (174<=stage<=185 or timing_active):
                entry_pre.update(timing_active=timing_active,timing_interpolated=bool(time_mode=="interpolated" and timing_active),
                    joint_reference_velocity=np.asarray(vref).tolist(),joint_reference_position=xk[7:19].tolist(),
                    joint_pos_pre=d.qpos[qa].tolist(),joint_vel_pre=d.qvel[va].tolist())
        if options.get("capture_end_state"):
            integ=np.zeros(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION))
            mj.mj_getState(m,d,integ,mj.mjtState.mjSTATE_INTEGRATION)
            end_states.append(dict(step=steps,stage=stage,sha=packhash(integ),integration=integ.tolist(),qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),ctrl=d.ctrl.tolist(),foot_centers=d.geom_xpos[feet].tolist()))
            if len(end_states)>24:end_states.pop(0)
        if contact_sync is not None:contact_sync.before(d,steps+1,plan)
        if contact_resolver is not None:contact_resolver.before(d)
        mj.mj_step(m,d);steps+=1
        if contact_sync is not None:contact_sync.after(d,steps)
        nf=0.;total=0.;ground=np.zeros(4);top=np.zeros(4);side=np.zeros(4);edge=np.zeros(4,bool);nonfoot_contacts=[]
        for k in range(d.ncon):
            c=d.contact[k];mj.mj_contactForce(m,d,k,force);load=max(0.,float(force[0]));total+=load
            a,b=int(c.geom1),int(c.geom2)
            if m.geom_bodyid[a]==0 or m.geom_bodyid[b]==0:
                robot=b if m.geom_bodyid[a]==0 else a;world=a if robot==b else b
                if robot in feet:
                    j=feet.index(robot)
                    if world==strip:
                        if abs(c.frame[2])>.8:
                            top[j]+=load
                            if not X0+EROSION<=c.pos[0]<=X1-EROSION:edge[j]=True
                        else:side[j]+=load
                    else:ground[j]+=load
                else:
                    nf+=load
                    if load>1.:
                        nonfoot_contacts.append(dict(robot_geom=int(robot),robot_geom_name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,robot),robot_body=mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[robot])),world_geom=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,world),normal_force_N=load,pos=c.pos.tolist(),normal=c.frame[:3].tolist()))
        top_steps+=top>1.;side_steps+=side>1.;ground_steps+=ground>1.;edge_loaded_steps+=edge&(top>1.);foot_peak_top=np.maximum(foot_peak_top,top)
        # Measured physical loaded-foot horizontal velocity (contact slip proxy).
        for j in range(4):
            if top[j]+ground[j]+side[j]>1.:
                mj.mj_jacGeom(m,d,jac,None,feet[j]);peak_slip=max(peak_slip,float(np.linalg.norm((jac@d.qvel)[:2])))
                if not plan.latest[g["foot_names"][j]]["swing"]:
                    expected=plan.latest[g["foot_names"][j]]["plane"]
                    if (top[j]>1. and expected==0.) or (ground[j]>1. and expected==H):mismatch_steps[j]+=1
        peak_nf=max(peak_nf,nf);peak_total=max(peak_total,total)
        mj.mj_kinematics(m,d);lo,hi=env.bounds(d);edgebody=float(max(abs(lo[1]),abs(hi[1])));peak_edge=max(peak_edge,edgebody);rear_clear|=bool(lo[0]>X1+.02)
        if entry_pre is not None:
            if step%12==11:
                actual_state=g["mujoco_to_ssqp_state"](np.r_[d.qpos,d.qvel])
                entry_pre["actual_frame"]=[np.asarray(g["model"].forwardKinematics(actual_state[:19],n)[0]).tolist() for n in g["foot_names"]]
            entry_pre.update(ground=ground.tolist(),top=top.tolist(),side=side.tolist(),feet=d.geom_xpos[feet].tolist(),root=d.qpos[:3].tolist())
            if "timing_active" in entry_pre:
                entry_pre.update(joint_pos_post=d.qpos[qa].tolist(),joint_vel_post=d.qvel[va].tolist(),joint_acc_solver_buffer=d.qacc[va].tolist(),joint_passive_solver_buffer=d.qfrc_passive[va].tolist(),
                    joint_actuator_solver_buffer=d.qfrc_actuator[va].tolist(),joint_constraint_solver_buffer=d.qfrc_constraint[va].tolist(),joint_bias_solver_buffer=d.qfrc_bias[va].tolist())
            entry_tracking.append(entry_pre)
        if all_capture is not None:all_capture.record(d,stage,steps,ground,top,side,plan,contact_resolver)
        if certificate_capture is not None:certificate_capture.record(d,steps,stage,top,ground,side)
        if options.get("record_geom",False) and 166<=stage<=options.get("geometry_end",176):
            from training_public.terrain_leg_clearance_v130 import limb_ids,obb_aabb_distance_lower_bound
            foot,_,_,_,_,ids=limb_ids(m,"FL");receipt=[]
            for ii in ids:
                raw=float(mj.mj_geomDistance(m,d,ii,strip,10.,np.zeros(6)));bound=obb_aabb_distance_lower_bound(m,d,ii,strip)
                receipt.append(dict(geom=int(ii),body=mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[ii])),is_foot=ii==foot,raw_distance=raw,aabb_lower=bound,distance=bound if bound>0 else raw))
            geometry_trace.append(dict(step=steps,stage=stage,foot_center=d.geom_xpos[foot].tolist(),min_nonfoot_m=min(q["distance"] for q in receipt if not q["is_foot"]),min_foot_m=next(q["distance"] for q in receipt if q["is_foot"]),distances=receipt,planned=plan.latest["FL_foot"],nonfoot_force_N=nf,**({"ground_loads":ground.tolist(),"top_loads":top.tolist(),"all_foot_centers":d.geom_xpos[feet].tolist(),"all_planned":plan.latest} if options.get("record_support") else {})))
            if hasattr(plan,"observe"):plan.observe(stage,ground,top,geometry_trace[-1]["min_nonfoot_m"],geometry_trace[-1]["min_foot_m"])
        up=float(d.xmat[base,8]);bv=d.xmat[base].reshape(3,3).T@d.qvel[:3]
        if step%12==11 or step==0:
            rows.append(dict(time=float(d.time),x=float(d.qpos[0]),y=float(d.qpos[1]),z=float(d.qpos[2]),upright=up,yaw=angles(d),vx=float(bv[0]),speed=float(np.linalg.norm(d.qvel[:2])),angular_speed=float(np.linalg.norm(d.qvel[3:6])),body_lo=lo.tolist(),body_hi=hi.tolist(),loads_ground=ground.tolist(),loads_top=top.tolist(),loads_side=side.tolist(),foot_centers=d.geom_xpos[feet].tolist(),plan=plan.latest,predicted_next_foot_xyz=predicted,cmd=cmd[stage].tolist(),nonfoot=nf))
        if not np.isfinite(np.r_[d.qpos,d.qvel,total]).all() or total>GUARD["numeric_force_N"] or any(w.number for w in d.warning):status="NUMERIC_INVALID";break
        if up<GUARD["fall_upright"] or d.qpos[2]<GUARD["fall_z"]:status="FALL";break
        if nf>=GUARD["nonfoot_N"]:
            status="NONFOOT_CONTACT"
            stop_receipt=dict(step=steps,time=float(d.time),root=d.qpos[:3].tolist(),body_lo=lo.tolist(),body_hi=hi.tolist(),contacts=nonfoot_contacts,feet=d.geom_xpos[feet].tolist(),plan=plan.latest,predicted_next_foot_xyz=predicted)
            break
        if edgebody>.8:status="BODY_CLEARANCE_EXIT";break
        if (step+1)%12==0:
            s=stage+1;g["v_cmd"][:]=cmd[s];plan.update(s)
    end=[r for r in rows if r["time"]>=6.48];steady=[r for r in rows if 1.3<=r["time"]<=5.9]
    settled=bool(end and max(r["speed"] for r in end)<GUARD["max_settle_speed"] and max(r["angular_speed"] for r in end)<GUARD["max_settle_angular"])
    rear_final=bool(end and min(r["body_lo"][0] for r in end)>X1+.02)
    flags=sum(bool(s["max_iter_reached"] and not s["loose_success"]) for s in solves);known=sum(s["max_iter_reached"] is not None for s in solves)
    ratio=float(np.mean([r["vx"] for r in steady])/.30) if steady else None
    ok=bool(status=="COMPLETE" and settled and rear_final and steady and min(r["upright"] for r in steady)>=GUARD["min_steady_upright"] and ratio>=GUARD["min_tracking_ratio"] and known==len(solves) and flags/max(1,known)<=GUARD["max_nonconverged_fraction"])
    return dict(**({"local_selector_v188":local_selector.rows} if local_selector is not None else {}),**({"timing_stages":timing_stages,"timing_model_comparison":timing_model_comparison} if time_mode else {}),**({"planner_limit_receipt":model_limit_receipt} if model_limit_receipt is not None else {}),**({"distance_certificate":certificate_capture.rows} if certificate_capture is not None else {}),**({"entry_tracking":entry_tracking} if options.get("record_entry_tracking") else {}),**({"end_state_history":end_states} if options.get("capture_end_state") else {}),**({"all_leg_trace":all_capture.finish()} if all_capture is not None else {}),**({"contact_sync":contact_sync.rows} if contact_sync is not None else {}),**({"contact_resolved":dict(rows=contact_resolver.rows,forward_calls=contact_resolver.forward_calls,distance_calls=contact_resolver.distance_calls)} if contact_resolver is not None else {}),split=split,domain=domain,seed=seed,pose=pose,arm=arm,status=status,error=error,steps=steps,numeric_valid=status!="NUMERIC_INVALID",qualified=ok,settled=settled,rear_clear=rear_clear,rear_final=rear_final,tracking_ratio=ratio,terminal_peak_speed=max((r["speed"] for r in end),default=None),peak_nonfoot_N=peak_nf,peak_force_N=peak_total,peak_body_edge_m=peak_edge,peak_foot_slip_mps=peak_slip,peak_applied_Nm=peak_applied,peak_requested_Nm=peak_req,peak_joint_speed_rad_s=peak_joint,clip_count=clips,ground_steps=ground_steps.tolist(),top_steps=top_steps.tolist(),side_steps=side_steps.tolist(),edge_loaded_steps=edge_loaded_steps.tolist(),mismatch_steps=mismatch_steps.tolist(),foot_peak_top_N=foot_peak_top.tolist(),known_convergence=known,nonconverged=flags,solves=solves,rows=rows,terminal_events=plan.events,stop_receipt=stop_receipt,**({"snapshots":snapshots,"options":options,"admissions":admissions,"geometry_trace":geometry_trace,**({"overlap_receipts":plan.receipts} if hasattr(plan,"receipts") else {})} if options else {}),contract=contract|{"command_sha":packhash(cmd),"strip":list(STRIP_SPEC),"erosion_m":EROSION,"end_stage":END,"native_budget":STEPS})

def tasks(a):
    if a.split=="design":groups=[(d,12700+i) for i,d in enumerate(DOMAINS)];poses=("mpc_nominal","reference_default");arms=ARMS
    elif a.split=="validation":groups=[(d,12800+i) for i,d in enumerate(DOMAINS)];poses=("mpc_nominal","reference_default");arms=ARMS if a.candidate=="diagnostic_all" else ("blind",a.candidate)
    else:groups=[(d,12900+10*i+j) for i,d in enumerate(DOMAINS) for j in range(2)];poses=("mpc_nominal","reference_default");arms=ARMS if a.candidate=="diagnostic_all" else ("blind",a.candidate)
    return [(a.upstream.resolve(),a.cache.resolve(),a.split,d,s,p,v) for d,s in groups for p in poses for v in arms]

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--cache",type=Path,required=True);p.add_argument("--split",choices=["design","validation","test"],required=True);p.add_argument("--candidate",choices=(*ARMS[1:],"diagnostic_all"));p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    if a.split!="design" and not a.candidate:p.error("candidate required")
    a.out.mkdir(parents=True,exist_ok=True);items=tasks(a)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=[]
        for r in pool.map(run_one,items):
            print(r["split"],r["domain"],r["seed"],r["pose"],r["arm"],r["status"],r["qualified"],r["rear_final"],r["settled"],r["nonconverged"],r["peak_nonfoot_N"],flush=True)
            results.append(r)
            if len(results)%4==0 or len(results)==len(items):
                i=(len(results)-1)//4;(a.out/f"{a.split}_{i:03d}.json.xz").write_bytes(lzma.compress(json.dumps(results[-(len(results)%4 or 4):],separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
