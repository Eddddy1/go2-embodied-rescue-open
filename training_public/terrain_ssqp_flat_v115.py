# SPDX-License-Identifier: Apache-2.0
"""Headless qualification of a pinned external SSQP v0.3 Go2 example.

Simulation only. No upstream source/meshes vendored or robot interface.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types
import numpy as np

UPSTREAM = "87cdbfa1991eeb8651b997b65ec46be87badccba"
FILES = {
    "examples/mujoco_mpc/go2/go2_walking.py": "73c7b7bf26d4b61426118c42e8f4d87419edbaaec35f075f85634209836bff83",
    "examples/mujoco_mpc/go2/utils_go2_mujoco.py": "414051933059738248abad78951e252318797b7ecd1b05b0b585bb1753d6c794",
    "examples/assets/mjcf/go2/go2.xml": "56cf82736e88ac4b865e17bf65bd988ccce82f2e41e8038d62c098498fa68f95",
    "examples/assets/mjcf/go2/scene.xml": "5462199e401dd34db5d9ca9a981eb55e043c1f952f209f0428f4f16cb7bea889",
}
TARGETS = {"settle": (0.,0.,0.), "forward": (.30,0.,0.), "left": (0.,.12,0.), "right": (0.,-.12,0.), "yaw": (0.,0.,.30)}
DT=.002
STAGE=.024
GUARD = {"fall_z":.19,"fall_upright":.55,"nonfoot_N":12., "numeric_force_N":10000., "min_tracking_ratio":.50,
         "min_steady_upright":.90,"max_settle_speed":.10,"max_settle_angular":.40,
         "nominal_solver_deadline_s":.024,"max_nonconverged_fraction":.10}


def check_files(root):
    for rel, digest in FILES.items():
        if hashlib.sha256((root/rel).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unrecognized external version: {rel}")


def load_example(root,before_finalize=None,finalize_options=None):
    """Use only reviewed setup from exact source, skip CLI/gamepad/viewer."""
    check_files(root)
    import importlib.metadata as meta
    if meta.version("ssqp") != "0.3":
        raise RuntimeError("Expected SSQP 0.3")
    source=root/"examples/mujoco_mpc/go2/go2_walking.py"
    tree=ast.parse(source.read_text(), filename=str(source))
    nodes=[]
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module=="go2_controllers.joystick":
            continue
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="joystick" for t in node.targets):
            break
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="args" for t in node.targets):
            continue
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="mpc" for t in node.targets):
            node.value.keywords.append(ast.keyword(arg="keep_convergence_data",value=ast.Constant(True)))
        if before_finalize is not None and isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and isinstance(node.value.func.value,ast.Name) and node.value.func.value.id=="model" and node.value.func.attr=="finalize":
            nodes.extend(ast.parse("_before_finalize(globals())").body)
        if finalize_options is not None and isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and isinstance(node.value.func.value,ast.Name) and node.value.func.value.id=="model" and node.value.func.attr=="finalize":
            node.value.keywords.append(ast.keyword(arg=None,value=ast.parse("_finalize_options(globals())",mode="eval").body))
        nodes.append(node)
    ns={"args":types.SimpleNamespace(qp_solver="hpipm"),"__name__":"_headless_ssqp_setup","_before_finalize":before_finalize,"_finalize_options":finalize_options}
    cwd=Path.cwd()
    sys.path.insert(0,str(source.parent))
    try:
        os.chdir(source.parent)
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),"exec"),ns)
    finally:
        os.chdir(cwd)
        sys.path.pop(0)
    return ns


def angles(d):
    w,x,y,z=d.qpos[3:7];return float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))


def run(root, name, seed, friction_scale=1., mass_scale=1., seconds=3.6, residual_audit=False):
    g=load_example(root)
    m,d,mu=g["mjmodel"],g["mjdata"],g["mujoco"]
    assert (m.nq,m.nv,m.nu)==(19,18,12) and abs(m.opt.timestep-DT)<1e-12
    base=mu.mj_name2id(m,mu.mjtObj.mjOBJ_BODY,"base_link")
    feet={mu.mj_name2id(m,mu.mjtObj.mjOBJ_GEOM,s) for s in ("FL","FR","RL","RR")}
    assert base>0 and min(feet)>=0
    geom_names=[mu.mj_id2name(m,mu.mjtObj.mjOBJ_GEOM,i) for i in range(m.ngeom)]
    # Diagnostic flat fixture; remove upstream boxes at reset, never during rollout.
    removed=[i for i in range(m.ngeom) if m.geom_bodyid[i]==0 and m.geom_type[i]==mu.mjtGeom.mjGEOM_BOX]
    for i in removed:m.geom_pos[i,2]=-3.
    m.geom_friction[:,0]*=friction_scale
    m.body_mass[base]*=mass_scale
    m.body_inertia[base]*=mass_scale
    mu.mj_setConst(m,d)
    rng=np.random.default_rng(seed)
    d.qpos[:]=g["ssqp_to_mujoco_state"](g["init_state"])[:19]
    # Small declared initial variation; planner starts at its usual nominal reference.
    d.qpos[7:]+=rng.uniform(-.005,.005,12) if seed else 0.
    d.qvel[:]=0.
    mu.mj_forward(m,d)
    target=np.array(TARGETS[name])
    rows=[];solves=[];steps=0;status="COMPLETE";peak_nonfoot=0.;peak_force=0.;clip_count=0
    max_requested=0.;max_applied=0.;max_vel=0.;last_yaw=angles(d);yaw_unwrapped=0.
    xk=uk=None;err=None
    for step in range(round(seconds/DT)):
        stage=step//12
        state=g["clip_joints_to_limits"](g["mujoco_to_ssqp_state"](np.r_[d.qpos,d.qvel]),m)
        if step%12==0:
            t0=time.perf_counter()
            try:
                x,u=g["mpc"].step(state)
                xk=g["ssqp_to_mujoco_state"](x.stage(1))
                uk=g["ssqp_to_mujoco_control"](np.r_[np.zeros(6),g["model"].getActuatedTorqueVector(state,u.stage(0),g["model"].getStageForces(0))])
                elapsed=time.perf_counter()-t0
                conv=g["mpc"].getConvergenceData()
                v=conv[-1] if len(conv) else None
                fields={}
                if v is not None:
                    for key in ("max_iter_reached","loose_success","success","cost","violation","primal_residual","dual_residual","constraint_violation","kkt_norm"):
                        if hasattr(v,key):
                            val=getattr(v,key)
                            if isinstance(val,(bool,int,float,np.number)):fields[key]=float(val) if not isinstance(val,bool) else val
                if residual_audit and v is not None:
                    for key in ("iterations","constraint_success","time_limit_reached","trajectory_cost","trajectory_stage_gap","trajectory_constraint_violation"):
                        val=getattr(v,key)
                        if isinstance(val,(bool,int,float,np.number)) and np.isfinite(val):fields[key]=float(val) if not isinstance(val,bool) else val
                    if len(v.iteration_data):
                        it=v.iteration_data[-1]
                        for key in ("norm_dx","norm_du","qp_iters","step_size","trajectory_constraint_violation"):
                            val=getattr(it,key)
                            if np.isfinite(val):fields["last_"+key]=float(val)
                solves.append({"step":step,"seconds":elapsed,"status":fields})
            except RuntimeError as e:
                status="SOLVER_FAILURE";err=str(e);break
        req=(g["ssqp_to_mujoco_ctrl_kin"](g["Kp"]*(xk[7:19]-state[7:19]))+
             g["ssqp_to_mujoco_ctrl_kin"](g["Kd"]*(xk[25:]-state[25:]))+uk[6:18])
        if not np.isfinite(req).all():status="NUMERIC_INVALID";break
        # Honor the official XML actuator limits; count requests exceeding them.
        applied=np.clip(req,m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
        clip_count+=int(np.count_nonzero(req!=applied))
        max_requested=max(max_requested,float(np.max(np.abs(req))));max_applied=max(max_applied,float(np.max(np.abs(applied))))
        max_vel=max(max_vel,float(np.max(np.abs(d.qvel[6:]))))
        d.ctrl[:]=applied
        if (step+1)%12==0:
            next_stage=stage+1
            cmd=target if .6<=next_stage*STAGE<seconds-.6 else np.zeros(3)
            g["v_cmd"][:]+=np.clip(cmd-g["v_cmd"],-np.array([g["MAX_ACC"],g["MAX_ACC"],g["MAX_YAW_ACC"]])*STAGE,np.array([g["MAX_ACC"],g["MAX_ACC"],g["MAX_YAW_ACC"]])*STAGE)
            g["update_model"](next_stage)
        mu.mj_step(m,d);steps+=1
        yaw=angles(d);yaw_unwrapped+=float(np.arctan2(np.sin(yaw-last_yaw),np.cos(yaw-last_yaw)));last_yaw=yaw
        nonfoot=0.;force_total=0.;support=set()
        for k in range(d.ncon):
            c=d.contact[k];f=np.zeros(6);mu.mj_contactForce(m,d,k,f);load=max(0.,float(f[0]));force_total+=load
            a,b=int(c.geom1),int(c.geom2)
            if m.geom_bodyid[a]==0 or m.geom_bodyid[b]==0:
                robot=b if m.geom_bodyid[a]==0 else a
                if robot in feet:
                    if load>1.:support.add(robot)
                else:nonfoot+=load
        peak_nonfoot=max(peak_nonfoot,nonfoot);peak_force=max(peak_force,force_total)
        up=float(d.xmat[base,8]);bodyv=d.xmat[base].reshape(3,3).T@d.qvel[:3]
        if step%12==11 or step==0:
            rows.append({"time":float(d.time),"x":float(d.qpos[0]),"y":float(d.qpos[1]),"z":float(d.qpos[2]),"yaw":yaw_unwrapped,"upright":up,"vx":float(bodyv[0]),"vy":float(bodyv[1]),"wz":float(d.qvel[5]),"angular_speed":float(np.linalg.norm(d.qvel[3:6])),"speed":float(np.linalg.norm(d.qvel[:2])),"support":len(support),"nonfoot":nonfoot,"cmd":g["v_cmd"].tolist()})
        if not np.isfinite(np.r_[d.qpos,d.qvel,force_total]).all() or force_total>GUARD["numeric_force_N"] or any(w.number for w in d.warning):
            status="NUMERIC_INVALID";break
        if up<GUARD["fall_upright"] or d.qpos[2]<GUARD["fall_z"]:status="FALL";break
        if nonfoot>=GUARD["nonfoot_N"]:status="NONFOOT_CONTACT";break
    steady=[r for r in rows if 1.3<=r["time"]<=seconds-.7]
    end=[r for r in rows if r["time"]>=seconds-.24]
    axis=int(np.argmax(np.abs(target)))
    achieved=float(np.mean([r[("vx","vy","wz")[axis]] for r in steady])) if steady else None
    ratio=achieved/target[axis] if achieved is not None and target[axis] else None
    settle=bool(end and max(r["speed"] for r in end)<GUARD["max_settle_speed"] and max(r["angular_speed"] for r in end)<GUARD["max_settle_angular"])
    misses=sum(r["status"].get("max_iter_reached",False) and not r["status"].get("loose_success",False) for r in solves)
    known=sum("max_iter_reached" in r["status"] for r in solves)
    timing=[s["seconds"] for s in solves]
    qualified=bool(status=="COMPLETE" and steady and min(r["upright"] for r in steady)>=GUARD["min_steady_upright"] and settle and (name=="settle" or ratio is not None and ratio>=GUARD["min_tracking_ratio"]) and known==len(solves) and misses/max(1,known)<=GUARD["max_nonconverged_fraction"])
    return dict(name=name,seed=seed,friction_scale=friction_scale,mass_scale=mass_scale,seconds=seconds,
        status=status,error=err,steps=steps,numeric_valid=status!="NUMERIC_INVALID",qualified=qualified,tracking_ratio=ratio,mean_tracking=achieved,settled=settle,known_convergence=known,nonconverged=misses,
        solves=solves,rows=rows,p95_solver_s=float(np.percentile(timing,95)) if timing else None,deadline_overrun=sum(t>STAGE for t in timing),
        peak_nonfoot_N=peak_nonfoot,peak_force_N=peak_force,clip_count=clip_count,max_requested_Nm=max_requested,max_applied_Nm=max_applied,max_joint_speed_rad_s=max_vel,
        model_contract={"nq":m.nq,"nv":m.nv,"nu":m.nu,"dt":m.opt.timestep,"removed_boxes":removed,"geom_names":geom_names,"actuators":[mu.mj_id2name(m,mu.mjtObj.mjOBJ_ACTUATOR,i) for i in range(m.nu)],"joint_names":[mu.mj_id2name(m,mu.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)],"ranges":m.actuator_ctrlrange.tolist(),"base_mass":float(m.body_mass[base])},final_qpos=d.qpos.tolist())


def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--name",choices=TARGETS,required=True);p.add_argument("--seed",type=int,default=0);p.add_argument("--friction",type=float,default=1.);p.add_argument("--mass",type=float,default=1.);p.add_argument("--seconds",type=float,default=3.6);p.add_argument("--out",type=Path,required=True);p.add_argument("--residual-audit",action="store_true");a=p.parse_args()
    r=run(a.upstream.resolve(),a.name,a.seed,a.friction,a.mass,a.seconds,a.residual_audit)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=1,allow_nan=False))
    print({k:v for k,v in r.items() if k not in ("rows","solves","model_contract","final_qpos")},flush=True)

if __name__=="__main__":main()
