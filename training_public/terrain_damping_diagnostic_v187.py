# SPDX-License-Identifier: Apache-2.0
"""Retrospective matched-time Go2 actuator/damping diagnostic (simulation).
Read prior native receipts, replay their applied commands, then predict one
24 ms stage with only its start state/frozen FF/feedback target. Native model
is an oracle simulator, not an estimator or a deployable robot controller.
"""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import numpy as np
import mujoco as mj
from training_public.terrain_ssqp_common_v118 import plant, effort_limit
from training_public.terrain_higher_fixture_v147 import fixture, NINE
import training_public.terrain_ssqp_strip_v127 as strip

DT=.002
NS=12
KP=.01
KD=.2
FOCUS=(181,182)  # Fixed a priori from v160, not selected by v162 outcomes.
MODES=("receipt_native","pd_proxy_damping","pd_native","pd_native_static")

def unpack(path):
    return json.loads(lzma.decompress(path.read_bytes()))

def stage_state(row, pre, model):
    """Published SSQP v0.3 state convention; recover actual unclipped joints.
    Source utils_go2_mujoco.py, pinned commit 87cdbfa. No other base pose
    or velocity ground truth is used than the archived measured state.
    """
    state=np.asarray(row["actual_initial"],float).copy()
    q=state[:19].copy();v=state[19:].copy()
    q[3:7]=q[[6,3,4,5]]
    R=np.zeros(9);mj.mju_quat2Mat(R,q[3:7]);v[:3]=R.reshape(3,3)@v[:3]
    measured=np.array(pre["joint_pos_pre"],float)
    clipped=np.clip(measured,model.jnt_range[1:,0],model.jnt_range[1:,1])
    assert np.allclose(clipped,q[7:],atol=1e-10,rtol=0), "state/joint convention mismatch"
    assert np.allclose(pre["joint_vel_pre"],v[6:],atol=1e-10,rtol=0)
    q[7:]=measured;v[6:]=pre["joint_vel_pre"]
    return q,v

def motor_request(ff,qref,vref,q,v,lohi,residual=None):
    q=np.clip(q,lohi[:,0],lohi[:,1])
    return ff+KP*(qref-q)+KD*(vref-v)+(0. if residual is None else residual)

def capture_contact(m,d,feet,strip_id):
    """Measured loads after mj_step; same native contact forces as trial.
    In forecasts these are model predictions, not actual support receipts.
    """
    force=np.zeros(6)
    ground=np.zeros(4);top=np.zeros(4);side=np.zeros(4);nonfoot=0.
    for k in range(d.ncon):
        c=d.contact[k];mj.mj_contactForce(m,d,k,force)
        load=max(0.,float(force[0]));a,b=int(c.geom1),int(c.geom2)
        if m.geom_bodyid[a]!=0 and m.geom_bodyid[b]!=0:continue
        robot=b if m.geom_bodyid[a]==0 else a;world=a if robot==b else b
        if robot in feet:
            j=feet.index(robot)
            if world==strip_id:
                if abs(c.frame[2])>.8:top[j]+=load
                else:side[j]+=load
            else:ground[j]+=load
        else:nonfoot+=load
    return ground,top,side,nonfoot

def check_receipts(rr,m,qa,va,aid):
    """Explicit sign/units/speed cap checks against independent solver buffers."""
    lohi=m.jnt_range[1:,:]
    err_req=err_applied=err_passive=err_actuator=0.
    for a in rr:
        q=np.asarray(a["joint_pos_pre"]);v=np.asarray(a["joint_vel_pre"])
        req=motor_request(np.asarray(a["feedforward"]),np.asarray(a["joint_reference_position"]),np.asarray(a["joint_reference_velocity"]),q,v,lohi)
        err_req=max(err_req,float(np.max(np.abs(req-np.asarray(a["requested"])))))
        applied=effort_limit(req,v,m.actuator_ctrlrange[aid])
        err_applied=max(err_applied,float(np.max(np.abs(applied-np.asarray(a["applied"])))))
        err_passive=max(err_passive,float(np.max(np.abs(-m.dof_damping[va]*v-np.asarray(a["joint_passive_solver_buffer"])))))
        err_actuator=max(err_actuator,float(np.max(np.abs(applied-np.asarray(a["joint_actuator_solver_buffer"])))))
    assert max(err_req,err_applied,err_passive,err_actuator)<1e-8,(err_req,err_applied,err_passive,err_actuator)
    return [err_req,err_applied,err_passive,err_actuator]

def simulate_stage(m,q,v,qa,va,aid,feet,stage,ff,qref,vref,mode,rr):
    """Each branch starts from precisely the same archived measured q/v.
    No access to future actual controls except receipt_native diagnostic.
    Warm-start is not recorded at these stages; initialize as fresh mjData.
    Never add passive torque twice: MuJoCo contributes it automatically.
    """
    damping_saved=m.dof_damping.copy()
    try:
        if mode=="pd_proxy_damping":m.dof_damping[va]=.1
        elif mode not in MODES:raise ValueError(mode)
        d=mj.MjData(m);d.qpos[:]=q;d.qvel[:]=v;d.time=stage*NS*DT;mj.mj_forward(m,d)
        strip_id=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,"terrain_0")
        rows=[]
        for i in range(NS):
            pre=d.qvel[va].copy()
            req=motor_request(ff,qref,vref,d.qpos[qa],pre,m.jnt_range[1:,:])
            if mode=="receipt_native":applied=np.asarray(rr[i]["applied"])
            elif mode=="pd_native_static":
                # Diagnostic alternative only: 23.5Nm scalar + XML, omit speed
                # slope. Never use this on the actual experiment controller.
                applied=np.clip(np.clip(req,-23.5,23.5),m.actuator_ctrlrange[aid,0],m.actuator_ctrlrange[aid,1])
            else:applied=effort_limit(req,pre,m.actuator_ctrlrange[aid])
            d.ctrl[aid]=applied;mj.mj_step(m,d)
            g,t,s,n=capture_contact(m,d,feet,strip_id)
            mj.mj_kinematics(m,d)
            rows.append(dict(q=d.qpos[qa].tolist(),v=d.qvel[va].tolist(),cmd=applied.tolist(),req=req.tolist(),
                passive=d.qfrc_passive[va].tolist(),pre_vel=pre.tolist(),feet=d.geom_xpos[feet].tolist(),
                top=t.tolist(),ground=g.tolist(),side=s.tolist(),nonfoot=n,
                warnings=sum(w.number for w in d.warning)))
        return rows
    finally:
        m.dof_damping[:]=damping_saved

def analyze_one(path,cache):
    r=unpack(path)
    assert r["variant"]=="endpoint" and r["shape"]=="nine"
    with fixture(NINE):
        m,d,qa,va,aid,base,feet,c=plant(cache,r["domain"],r["seed"],r["pose"],scene_xml=strip.STRIP_SCENE)
    assert c["initial_sha"]==r["contract"]["initial_sha"]
    assert c["initial_geom_sha"]==r["contract"]["initial_geom_sha"]
    assert c["original_xml_sha"]==r["contract"]["original_xml_sha"]
    assert c["fixture_sha"]==r["contract"]["fixture_sha"]
    assert np.allclose(m.dof_damping[va],2.)
    result=[]
    for stage in FOCUS:
        rr=[x for x in r["entry_tracking"] if x["stage"]==stage]
        assert len(rr)==NS and [x["step"] for x in rr]==list(range(stage*NS+1,(stage+1)*NS+1))
        rec=next(x for x in r["timing_stages"] if x["stage"]==stage)
        check=check_receipts(rr,m,qa,va,aid)
        q,v=stage_state(rec,rr[0],m)
        ff=np.array(rr[0]["feedforward"]);qref=np.array(rr[0]["joint_reference_position"]);vref=np.array(rr[0]["joint_reference_velocity"])
        for a in rr:
            assert np.array_equal(ff,a["feedforward"]) and np.array_equal(qref,a["joint_reference_position"]) and np.array_equal(vref,a["joint_reference_velocity"])
        actual=np.asarray(rr[-1]["joint_vel_post"])
        p=np.asarray(rec["predicted_end"][-12:])
        actual_feet=np.asarray(rr[-1]["feet"])
        predicted=dict(ssqp_end=dict(v=p.tolist(),fr_v_error=float(abs(p[5]-actual[5])),
            all_v_rmse=float(np.sqrt(np.mean((p-actual)**2)))))
        for mode in MODES:
            rows=simulate_stage(m,q,v,qa,va,aid,feet,stage,ff,qref,vref,mode,rr)
            end=rows[-1];pv=np.asarray(end["v"]);pf=np.asarray(end["feet"])
            cmds=np.asarray([a["cmd"] for a in rows]);receipt=np.asarray([a["applied"] for a in rr])
            sim_damping=.1 if mode=="pd_proxy_damping" else 2.
            passive_err=max(float(np.max(np.abs(np.asarray(a["passive"])+sim_damping*np.asarray(a["pre_vel"])))) for a in rows)
            assert passive_err<1e-8,passive_err
            predicted[mode]=dict(v=pv.tolist(),fr_v_error=float(abs(pv[5]-actual[5])),all_v_rmse=float(np.sqrt(np.mean((pv-actual)**2))),
                fr_z=float(pf[1,2]),fr_z_error_m=float(abs(pf[1,2]-actual_feet[1,2])),fr_z_signed_error_m=float(pf[1,2]-actual_feet[1,2]),
                cmd_rmse=float(np.sqrt(np.mean((cmds-receipt)**2))),passive_error=passive_err,
                nonfoot_peak=max(a["nonfoot"] for a in rows),warnings=max(a["warnings"] for a in rows),rows=rows)
        result.append(dict(stage=stage,actual_v=actual.tolist(),actual_feet=actual_feet.tolist(),actual_q=q.tolist(),actual_v0=v.tolist(),
            check_req_applied_passive_actuator=check,models=predicted))
    return dict(split=r["split"],seed=r["seed"],domain=r["domain"],pose=r["pose"],source=path.name,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),matched_initial_sha=c["initial_sha"],stages=result)

def summarize(cases):
    all_rows=[s for c in cases for s in c["stages"]]
    by={}
    for mode in ("ssqp_end",)+MODES:
        a=[r["models"][mode] for r in all_rows]
        by[mode]={field:float(np.median([r[field] for r in a])) for field in ("fr_v_error","all_v_rmse")}
        if mode!="ssqp_end":
            by[mode].update({field:float(np.median([r[field] for r in a])) for field in ("fr_z_error_m","fr_z_signed_error_m","cmd_rmse")})
            by[mode]["warning_stages"]=sum(x["warnings"]>0 for x in a)
    n=len(all_rows)
    wins=sum(a["models"]["pd_native"]["fr_v_error"]<a["models"]["pd_proxy_damping"]["fr_v_error"] for a in all_rows)
    vs_ssqp=sum(a["models"]["pd_native"]["fr_v_error"]<a["models"]["ssqp_end"]["fr_v_error"] for a in all_rows)
    gate=bool(n==16 and wins>=12 and vs_ssqp>=12 and by["pd_native"]["fr_v_error"]<.5*by["pd_proxy_damping"]["fr_v_error"]
         and by["pd_native"]["fr_v_error"]<.5*by["ssqp_end"]["fr_v_error"] and by["pd_native"]["fr_z_error_m"]<.002 and not by["pd_native"]["warning_stages"])
    return dict(cases=len(cases),stages=n,receipt_substeps=n*NS,native_short_branch_steps=n*NS*len(MODES),
       corrected_vs_proxy_wins=wins,corrected_vs_ssqp_wins=vs_ssqp,gate=gate,metrics=by)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--design",type=Path,required=True)
    p.add_argument("--test",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    results={}
    for split,root in (("design",a.design),("heldout",a.test)):
        cases=[analyze_one(path,a.cache) for path in sorted(root.glob("*_endpoint.json.xz"))]
        summary=summarize(cases);results[split]=summary
        print(split,json.dumps(summary),flush=True)
        (a.out/f"{split}_receipts.json.xz").write_bytes(lzma.compress(json.dumps(cases,separators=(",",":"),allow_nan=False).encode(),preset=3))
    results["admit_model_based_selector"]=all(v["gate"] for v in results.values())
    (a.out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
