# SPDX-License-Identifier: Apache-2.0
"""Common original Go2 plant: reference vs external continuous and terminal MPC.
Native simulation only; no robot output. Third-party SSQP is a pinned dependency.
"""
import argparse, hashlib, json, lzma, os, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from training_public.terrain_ssqp_flat_v115 import load_example,TARGETS,GUARD,DT,STAGE,angles
from training_public.rough_reference_v04 import C,permutation,height_scan
from benchmark.physics_benchmark import DEFAULT,NAMES
from types import SimpleNamespace

ARMS=("reference","continuous_mpc","terminal_mpc")
DOMAINS={"nominal":(1.,1.),"low_friction":(.65,1.),"high_mass":(1.,1.15),"combined":(.65,1.15)}
# No change to the fixed command timeline or end budget of v117.
STEPS=1800
END_STAGE=130 # first complete gait boundary after 3s zero target (3.12s)
SCENE='<mujoco model="common_research_flat"><include file="go2.xml"/><option timestep=".002" integrator="implicitfast"/><worldbody><geom name="floor" type="plane" size="10 10 .1" friction=".9 .01 .001" group="5"/></worldbody></mujoco>'

def schedule(name):
    out=[np.zeros(3)]
    for s in range(1,151):
        goal=np.array(TARGETS[name]) if .6<=s*STAGE<3. else np.zeros(3)
        delta=np.array([1.,1.,2.])*STAGE
        out.append(out[-1]+np.clip(goal-out[-1],-delta,delta))
    return np.asarray(out)

def packhash(a):
    return hashlib.sha256(np.asarray(a,dtype='<f8').tobytes()).hexdigest()

def plant(cache,domain,seed,pose="mpc_nominal",scene_xml=SCENE):
    p=cache/"go2"/("common_flat_v118.xml" if scene_xml==SCENE else "local_fixture_"+hashlib.sha256(scene_xml.encode()).hexdigest()[:12]+".xml")
    tmp=p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(scene_xml);os.replace(tmp,p)
    m=mj.MjModel.from_xml_path(str(p));d=mj.MjData(m)
    assert (m.nq,m.nv,m.nu)==(19,18,12) and abs(m.opt.timestep-DT)<1e-12
    j=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n) for n in NAMES])
    qa=m.jnt_qposadr[j];va=m.jnt_dofadr[j]
    aid=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in NAMES])
    assert np.array_equal(m.actuator_trnid[aid,0],j) and np.array_equal(qa,np.arange(7,19)) and np.array_equal(va,np.arange(6,18))
    base=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"base")
    feet=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,s) for s in ("FL","FR","RL","RR")]
    assert base>0 and min(feet)>=0
    f,mass=DOMAINS[domain];m.geom_friction[:,0]*=f;m.body_mass[base]*=mass;m.body_inertia[base]*=mass
    mj.mj_setConst(m,d)
    # Identical initialization for all three arms, explicitly the upstream MPC
    # nominal standing configuration, not the original full-course start.
    h=.34;thigh=.213;calf_len=.23648
    calf=-np.arccos((h*h-thigh*thigh-calf_len*calf_len)/(2*thigh*calf_len))
    hip=np.arcsin(-calf_len*np.sin(calf)/h)
    d.qpos[:]=np.r_[0.,0.,h,1.,0.,0.,0.,np.tile([0.,hip,calf],4)]
    if pose=="reference_default":d.qpos[qa]=DEFAULT
    d.qpos[qa]+=np.random.default_rng(seed).uniform(-.005,.005,12) if seed else 0.
    d.qvel[:]=0.;mj.mj_forward(m,d)
    state=np.zeros(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION));mj.mj_getState(m,d,state,mj.mjtState.mjSTATE_INTEGRATION)
    contract=dict(initial_sha=packhash(state),qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),
        original_xml_sha=hashlib.sha256((cache/"go2"/"go2.xml").read_bytes()).hexdigest(),
        fixture_sha=hashlib.sha256(scene_xml.encode()).hexdigest(),domain=domain,friction=f,mass=mass,plant_nq=m.nq,plant_nv=m.nv,plant_nu=m.nu,
        initial_geom_sha=packhash(np.r_[m.geom_pos.ravel(),m.geom_size.ravel(),m.geom_friction.ravel(),m.body_mass,m.body_inertia.ravel()]),
        initial_pose=pose,joint_ids=j.tolist(),actuator_ids=aid.tolist(),effort=C["actuator_effort_limit_Nm"],velocity=C["actuator_velocity_limit_rad_s"])
    return m,d,qa,va,aid,base,feet,contract

def effort_limit(request,v,xml_range):
    e=C["actuator_effort_limit_Nm"];w=C["actuator_velocity_limit_rad_s"]
    low=np.clip(-e*(1+v/w),-e,0.);high=np.clip(e*(1-v/w),0.,e)
    return np.clip(np.clip(request,low,high),xml_range[:,0],xml_range[:,1])

class TerminalPlan:
    """Announce a future contact schedule, not a reset or force injection."""
    def __init__(self,g,end_stage=END_STAGE):
        self.g=g;self.frozen=None;self.events=[];self.end_stage=end_stage;self.terminal_future=None
    def update(self,stage):
        g=self.g
        if stage<=self.end_stage:
            g["update_model"](stage)
        H=g["mpc_H"]
        if stage+H<=self.end_stage:return
        if stage<self.end_stage:
            # Each pair's last completed planned swing before the end boundary.
            end_period=self.end_stage//g["GAIT_PERIOD"]
            landing={}
            for name in g["foot_names"]:
                period=end_period-1
                if name not in g["SWING_PAIRS"][period%2]:period-=1
                landing[name]=np.asarray(g["foothold"](name,period)).copy()
            pose=g["poses"][self.end_stage-g["pose_stage"]].copy()
        elif stage==self.end_stage:
            landing={k:np.asarray(v).copy() for k,v in g["landed"].items()}
            pose=g["poses"][0].copy()
        else:
            landing,pose=self.frozen
        if stage==self.end_stage:
            pose[:2]=np.mean([v[:2] for v in landing.values()],axis=0)
            self.frozen=(landing,pose)
            self.events.append(dict(stage=stage,foot_targets={k:v.tolist() for k,v in landing.items()},base_pose=pose.tolist()))
        elif stage<self.end_stage:
            # Reachable plan from current projected trajectory; final x/y
            # is the centroid of planned feet, not integration beyond stop.
            pose[:2]=np.mean([v[:2] for v in landing.values()],axis=0)
        if stage>=self.end_stage and self.frozen is not None:
            # Freeze once, with terminal support polygon center.
            pose[:2]=np.mean([v[:2] for v in landing.values()],axis=0)
        self.terminal_future=(landing,pose)
        for i in range(H):
            if stage+i<self.end_stage:continue
            g["base_costs"][i].set_desired_translation(np.r_[pose[:2],g["base_height"]])
            g["base_costs"][i].set_desired_rotation(g["rotation_z"](pose[2]))
            for n in g["foot_names"]:
                cost,con=g["foot_funcs"][n][i]
                con.set_enabled(True);cost.set_enabled(True);cost.set_desired_translation(landing[n])

def run_one(task):
    upstream,cache,ref,split,domain,seed,name,arm,pose,*extra=task
    options=extra[0] if extra else None
    m,d,qa,va,aid,base,feet,contract=plant(cache,domain,seed,pose)
    cmd=schedule(name);target=np.asarray(TARGETS[name])
    g=None;plan=None;session=None;raw_last=np.zeros(12,np.float32);qtarget=None
    if arm=="reference":
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        session=ort.InferenceSession(str(ref),sess_options=opts,providers=["CPUExecutionProvider"])
        assert session.get_inputs()[0].shape[-1]==235
        perm=permutation("type_FLFRRLRR")
    else:
        g=load_example(upstream)
        # Kinematics/state convention validated v115; original robot joint
        # order same, actuator order explicitly mapped to original by joint.
        assert np.allclose(g["ssqp_to_mujoco_state"](g["init_state"])[:7],contract["qpos"][:7],atol=1e-12)
        upm=g["mjmodel"]
        upnames=[mj.mj_id2name(upm,mj.mjtObj.mjOBJ_ACTUATOR,i) for i in range(12)]
        reorder=np.array([upnames.index(n.removesuffix("_joint")) for n in NAMES])
        assert set(reorder)==set(range(12))
        if arm=="terminal_mpc":
            plan=TerminalPlan(g)
            if options is not None:
                from training_public.terrain_ssqp_startup_v121 import StartupTerminalPlan
                if options["startup"]:
                    plan=StartupTerminalPlan(g,d,feet)
                    plan.update(0)
                if options["iters"]!=2:
                    g["mpc"]=g["ssqpy"].solvers.MPC(g["model"],g["ssqp_params"],sqp_iters=options["iters"],qp_iters=100,keep_convergence_data=True)
                if options["warm"]:
                    exact=g["clip_joints_to_limits"](g["mujoco_to_ssqp_state"](np.r_[d.qpos,d.qvel]),m)
                    g["mpc"].reinitialize(exact)

    lo=m.jnt_range[1:,0];hi=m.jnt_range[1:,1]
    rows=[];solves=[];steps=0;status="COMPLETE";error=None;peak_nf=0.;peak_total=0.;clips=0;peak_req=0.;peak_applied=0.;peak_joint=0.;last_yaw=angles(d);total_yaw=0.;force=np.zeros(6)
    common=SimpleNamespace(data=d,model=m,base=base)
    for step in range(STEPS):
        stage=step//12
        if arm=="reference":
            if step%10==0:
                R=d.xmat[base].reshape(3,3)
                scan=height_scan(common)
                obs=np.r_[R.T@d.qvel[:3],d.qvel[3:6],R.T@np.array([0.,0.,-1.]),cmd[stage],(d.qpos[qa]-DEFAULT)[perm],d.qvel[va][perm],raw_last,scan].astype(np.float32)
                # Match the real previously frozen reference observation byte-for-byte.
                if step in (0,400,1000):
                    from training_public.rough_reference_v04 import ReferenceTerrain
                    o=np.zeros(45);o[6:9]=cmd[stage]
                    e=SimpleNamespace(data=d,model=m,base=base,qa=qa,va=va,perm=perm,reference_last=raw_last,scan_mode="measured",proprio=lambda:(o,R,np.r_[d.qvel[3:6],R.T@d.qvel[:3]]))
                    assert np.array_equal(obs,ReferenceTerrain.reference_observation(e))

                raw=session.run(None,{session.get_inputs()[0].name:obs[None]})[0].reshape(-1)
                if raw.shape!=(12,) or not np.isfinite(raw).all():
                    status="NUMERIC_INVALID";break
                raw_last=raw.astype(np.float32).copy();mapped=np.zeros(12);mapped[perm]=raw
                qtarget=np.clip(DEFAULT+C["action_scale_rad"]*mapped,lo,hi)
            req=25*(qtarget-d.qpos[qa])-.5*d.qvel[va]
        else:
            state=g["clip_joints_to_limits"](g["mujoco_to_ssqp_state"](np.r_[d.qpos,d.qvel]),m)
            if step%12==0:
                t=time.perf_counter()
                try:
                    x,u=g["mpc"].step(state)
                    xk=g["ssqp_to_mujoco_state"](x.stage(1));uk=g["ssqp_to_mujoco_control"](np.r_[np.zeros(6),g["model"].getActuatedTorqueVector(state,u.stage(0),g["model"].getStageForces(0))])
                    cv=g["mpc"].getConvergenceData();v=cv[-1] if len(cv) else None
                    solves.append(dict(step=step,seconds=time.perf_counter()-t,max_iter_reached=bool(v.max_iter_reached) if v else None,loose_success=bool(v.loose_success) if v else None,stage_gap=float(v.trajectory_stage_gap) if v else None))
                    if options is not None and options.get("residual_audit",False) and v is not None:
                        rec=solves[-1]
                        rec.update(iterations=int(v.iterations),constraint_violation=float(v.trajectory_constraint_violation),time_limit_reached=bool(v.time_limit_reached),constraint_success=bool(v.constraint_success))
                        if len(v.iteration_data):
                            it=v.iteration_data[-1]
                            rec.update(norm_dx=float(it.norm_dx),norm_du=float(it.norm_du),qp_iters=int(it.qp_iters))

                except (RuntimeError,ValueError) as exc:
                    status="SOLVER_FAILURE";error=str(exc);break
            req=(g["ssqp_to_mujoco_ctrl_kin"](g["Kp"]*(xk[7:19]-state[7:19]))+g["ssqp_to_mujoco_ctrl_kin"](g["Kd"]*(xk[25:]-state[25:]))+uk[6:18])[reorder]
        if not np.isfinite(req).all():status="NUMERIC_INVALID";break
        applied=effort_limit(req,d.qvel[va],m.actuator_ctrlrange[aid])
        clips+=int(np.count_nonzero(np.abs(req-applied)>1e-8));peak_req=max(peak_req,float(np.max(abs(req))));peak_applied=max(peak_applied,float(np.max(abs(applied))));peak_joint=max(peak_joint,float(np.max(abs(d.qvel[va]))))
        d.ctrl[aid]=applied
        if g is not None and (step+1)%12==0:
            s=stage+1;g["v_cmd"][:]=cmd[s]
            if plan:plan.update(s)
            else:g["update_model"](s)
        mj.mj_step(m,d);steps+=1
        yaw=angles(d);total_yaw+=float(np.arctan2(np.sin(yaw-last_yaw),np.cos(yaw-last_yaw)));last_yaw=yaw
        nf=0.;total=0.;support=np.zeros(4)
        for k in range(d.ncon):
            c=d.contact[k];mj.mj_contactForce(m,d,k,force);load=max(0.,float(force[0]));total+=load
            a,b=int(c.geom1),int(c.geom2)
            if m.geom_bodyid[a]==0 or m.geom_bodyid[b]==0:
                robot=b if m.geom_bodyid[a]==0 else a
                if robot in feet:support[feet.index(robot)]+=load
                else:nf+=load
        peak_nf=max(peak_nf,nf);peak_total=max(peak_total,total);up=float(d.xmat[base,8]);bv=d.xmat[base].reshape(3,3).T@d.qvel[:3]
        if step%12==11 or step==0:
            rows.append(dict(time=float(d.time),x=float(d.qpos[0]),y=float(d.qpos[1]),z=float(d.qpos[2]),yaw=total_yaw,upright=up,vx=float(bv[0]),vy=float(bv[1]),wz=float(d.qvel[5]),speed=float(np.linalg.norm(d.qvel[:2])),angular_speed=float(np.linalg.norm(d.qvel[3:6])),support=int(sum(support>1.)),loads=support.tolist(),nonfoot=nf,cmd=cmd[stage].tolist()))
        if not np.isfinite(np.r_[d.qpos,d.qvel,total]).all() or total>GUARD["numeric_force_N"] or any(w.number for w in d.warning):status="NUMERIC_INVALID";break
        if up<GUARD["fall_upright"] or d.qpos[2]<GUARD["fall_z"]:status="FALL";break
        if nf>=GUARD["nonfoot_N"]:status="NONFOOT_CONTACT";break
    steady=[r for r in rows if 1.3<=r["time"]<=2.9];end=[r for r in rows if r["time"]>=3.36]
    axis=int(np.argmax(abs(target)));actual=float(np.mean([r[("vx","vy","wz")[axis]] for r in steady])) if steady else None
    ratio=actual/target[axis] if actual is not None and target[axis] else None
    settled=bool(end and max(r["speed"] for r in end)<GUARD["max_settle_speed"] and max(r["angular_speed"] for r in end)<GUARD["max_settle_angular"])
    misses=sum(s["max_iter_reached"] and not s["loose_success"] for s in solves if s["max_iter_reached"] is not None)
    known=sum(s["max_iter_reached"] is not None for s in solves)
    ok=bool(status=="COMPLETE" and steady and min(r["upright"] for r in steady)>=GUARD["min_steady_upright"] and settled and (name=="settle" or ratio is not None and ratio>=GUARD["min_tracking_ratio"]) and (arm=="reference" or known==len(solves) and misses/max(1,known)<=GUARD["max_nonconverged_fraction"]))
    return dict(split=split,domain=domain,seed=seed,name=name,arm=arm,steps=steps,status=status,error=error,numeric_valid=status!="NUMERIC_INVALID",qualified=ok,settled=settled,mean_tracking=actual,tracking_ratio=ratio,terminal_peak_speed=max((r["speed"] for r in end),default=None),terminal_peak_angular=max((r["angular_speed"] for r in end),default=None),terminal_four_support_fraction=float(np.mean([r["support"]==4 for r in end])) if end else None,peak_nonfoot_N=peak_nf,peak_force_N=peak_total,clip_count=clips,max_requested_Nm=peak_req,max_applied_Nm=peak_applied,max_joint_speed_rad_s=peak_joint,known_convergence=known,nonconverged=misses,solves=solves,rows=rows,contract=contract|{"command_sha":packhash(cmd),"reference_encoder_parity_at_initial":arm=="reference"},terminal_events=plan.events if plan else [],**({"options":options,"startup_receipt":getattr(plan,"receipt",None)} if options is not None else {}))

def tasks(args):
    if args.split=="smoke":
        groups=[("nominal",0)];names=("settle","forward");poses=("mpc_nominal","reference_default")
    elif args.split=="validation":
        groups=[(domain,11900+i) for i,domain in enumerate(DOMAINS)];names=("forward",);poses=("mpc_nominal","reference_default")
    else:
        groups=[(domain,12000+10*i+j) for i,domain in enumerate(DOMAINS) for j in range(2)];names=tuple(TARGETS);poses=("mpc_nominal","reference_default")
    return [(args.upstream.resolve(),args.cache.resolve(),args.reference.resolve(),args.split,d,s,n,a,pose) for d,s in groups for pose in poses for n in names for a in ARMS]

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--cache",type=Path,required=True);p.add_argument("--reference",type=Path,required=True);p.add_argument("--split",choices=["smoke","validation","test"],required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);items=tasks(a)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rr=[]
        for r in pool.map(run_one,items):
            print(r["split"],r["seed"],r["domain"],r["contract"]["initial_pose"],r["name"],r["arm"],r["status"],r["qualified"],r["terminal_peak_speed"],r["tracking_ratio"],flush=True);rr.append(r)
            if len(rr)%6==0 or len(rr)==len(items):
                i=(len(rr)-1)//6;path=a.out/f"{a.split}_{i:03d}.json.xz";path.write_bytes(lzma.compress(json.dumps(rr[-(len(rr)%6 or 6):],separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
