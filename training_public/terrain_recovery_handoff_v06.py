# SPDX-License-Identifier: Apache-2.0
"""Isolated recovery-to-forward-gait handoff, no physical state reset, simulation only."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
import mujoco
from types import SimpleNamespace
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,policy_session
from training_public.terrain_getup_frnet_transfer_v06 import TransferEnv,extract,load as load_teacher
from training_public.terrain_getup_student_v06 import load as load_student
C=json.loads((ROOT/"configs/terrain_recovery_handoff_v06.json").read_text())

def trial(cache,policy,cond,seed,actor,gait='frozen'):
    e=TransferEnv(cache,cond);o,_=e.reset(seed=seed);initial_upright=e.initial_up
    for _ in range(C["recover_steps"]):
        with torch.no_grad():a=actor(torch.from_numpy(o)[None])[0].numpy()
        o,done,rec=e.source_step(a)
        if done:break
    r={"condition":cond,"seed":seed,"terrain":e.terrain,"initial_upright":initial_upright,"recovery":rec}
    if not rec["success"]:
        return {**r,"handoff_success":False,"status":"RECOVERY_FAILED"}
    # Preserve the actual recovered physical state, including velocity and
    # contact; only controller histories are initialized for the handoff.
    d=e.d;m=e.m;R=d.xmat[e.base].reshape(3,3)
    origin=d.qpos[:2].copy();yaw0=math.atan2(R[1,0],R[0,0])
    forward=np.array([math.cos(yaw0),math.sin(yaw0)]);lateral=np.array([-forward[1],forward[0]])
    start_target=np.clip(d.qpos[e.qa].copy(),e.lo,e.hi)
    last=np.zeros(12,np.float32);minup=1.;minz=1.;maxcross=0.;status="TIMEOUT"
    input_name=policy.get_inputs()[0].name
    if gait=="terrain":
        from training_public.rough_reference_v04 import permutation,height_scan,C as RC
        perm=permutation("type_FLFRRLRR")
        # The native rays see only static floor/strips in group 5; changing
        # visual/ray group does not change collision geom sizes or physics.
        for i in range(m.ngeom):
            name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or ""
            if name=="floor" or name.startswith("terrain_"):m.geom_group[i]=5
        ray_env=SimpleNamespace(data=d,model=m,base=e.base)
    elif gait!="frozen":
        raise ValueError("unknown gait")
    for t in range(C["walk_steps"]):
        R=d.xmat[e.base].reshape(3,3);yaw=math.atan2(R[1,0],R[0,0]);delta=d.qpos[:2]-origin;cross=float(delta@lateral)
        err=math.atan2(math.sin(yaw0-yaw),math.cos(yaw0-yaw))
        cmd=np.array([C["target_speed_mps"],np.clip(-.65*cross,-.2,.2),np.clip(1.5*err,-.6,.6)])*min(1.,t/25.)
        v=d.qvel[3:6]
        if gait=="terrain":
            obs=np.r_[R.T@d.qvel[:3],v,R.T@np.array([0.,0.,-1.]),cmd,(d.qpos[e.qa]-DEFAULT)[perm],
                      d.qvel[e.va][perm],last,height_scan(ray_env)].astype(np.float32)
            last=policy.run(None,{input_name:obs[None]})[0].reshape(-1).astype(np.float32)
            mapped=np.zeros(12);mapped[perm]=last
            desired=np.clip(DEFAULT+RC["action_scale_rad"]*mapped,e.lo,e.hi)
        else:
            obs=np.r_[v*.2,R.T@np.array([0.,0.,-1.]),cmd,d.qpos[e.qa]-DEFAULT,d.qvel[e.va]*.05,last].astype(np.float32)
            last=policy.run(None,{input_name:obs[None]})[0].reshape(-1).astype(np.float32)
            desired=np.clip(DEFAULT+.25*np.clip(last,-100,100),e.lo,e.hi)
        mix=min(1.,(t+1)/15.)
        target=(1-mix)*start_target+mix*desired
        for _ in range(DECIMATION):
            tau=25*(target-d.qpos[e.qa])-.5*d.qvel[e.va]
            if gait=="terrain":
                effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"];v=d.qvel[e.va]
                lo=np.clip(-effort*(1+v/limit),-effort,0.)
                hi=np.clip(effort*(1-v/limit),0.,effort);tau=np.clip(tau,lo,hi)
            d.ctrl[e.ai]=np.clip(tau,m.actuator_ctrlrange[e.ai,0],m.actuator_ctrlrange[e.ai,1]);mujoco.mj_step(m,d)
        dlt=d.qpos[:2]-origin;along=float(dlt@forward);cross=float(dlt@lateral)
        upright=float(d.xmat[e.base,8]);z=float(d.qpos[2]);minup=min(minup,upright);minz=min(minz,z);maxcross=max(maxcross,abs(cross))
        if upright<C["min_upright"] or z<C["min_world_height_m"]:status="FALL";break
        if abs(cross)>C["max_cross_track_m"]:status="OUT_OF_TRACK";break
    if status=="TIMEOUT" and along>=C["success_forward_m"]:status="SUCCESS"
    return {**r,"handoff_success":status=="SUCCESS","status":status,"walk_elapsed_s":(t+1)*.02,
            "forward_m":along,"final_cross_track_m":cross,"max_cross_track_m":maxcross,"min_upright":minup,"min_height_m":minz,"handoff_yaw_rad":yaw0}

def run(out,cache,teacher_checkpoint,temporary_npz,student_checkpoint):
    cache=ensure_assets(cache);torch.set_num_threads(1);policy=policy_session(cache)
    extract(teacher_checkpoint,temporary_npz);actors={"teacher":load_teacher(temporary_npz),"student":load_student(student_checkpoint)}
    report={"scope":"new fresh pose recovery followed by straight relative-heading motion, no reset/teleport; no autonomous route or hardware claim","config":C,"arms":{}}
    for name,actor in actors.items():
        rows=[trial(cache,policy,cond,seed,actor) for cond in C["conditions"] for seed in C["seeds"]]
        metrics={k:{"recover":sum(r["recovery"]["success"] for r in rows if filt(r)),"handoff_success":sum(r["handoff_success"] for r in rows if filt(r)),"total":sum(filt(r) for r in rows)}
                 for k,filt in [("all",lambda r:True),("side_left",lambda r:r["condition"]=="side_left"),("side_right",lambda r:r["condition"]=="side_right"),("flat",lambda r:r["terrain"]=="open"),("strip",lambda r:r["terrain"]=="rubble")]}
        report["arms"][name]={"summary":metrics,"trials":rows};print(name,metrics,flush=True)
        out.write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--teacher-checkpoint",type=Path,required=True);p.add_argument("--temporary-npz",type=Path,required=True);p.add_argument("--student-checkpoint",type=Path,required=True)
    a=p.parse_args();run(a.output,a.cache,a.teacher_checkpoint,a.temporary_npz,a.student_checkpoint)
