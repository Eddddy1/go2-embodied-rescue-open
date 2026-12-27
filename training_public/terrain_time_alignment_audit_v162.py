# SPDX-License-Identifier: Apache-2.0
"""Actual matched-time joint tracking, passive-force and support audit."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_optimizer_audit_v159 import run_receipt as envelope_receipt

def run_receipt(p,r):
    q=envelope_receipt(p,r|{"variant":"native"});q["variant"]=r["variant"]
    stages={x["stage"]:x for x in r["timing_stages"]}
    model=r["timing_model_comparison"]
    assert len(model["joints"])==12
    paired=[];clipped=[];active_native=0;changed=0;ref_err=0.;pd_err=0.;damp_err=0.;damp_samples=0
    for stage,s in stages.items():
        rows=[x for x in r["entry_tracking"] if x["stage"]==stage and "timing_active" in x]
        if not rows:continue
        a=np.asarray(s["predicted_start"]);b=np.asarray(s["predicted_end"]);initial=np.asarray(s["actual_initial"])
        for i,x in enumerate(rows):
            assert x["timing_active"]==s["active"]
            vref=np.asarray(b[25:]).copy()
            if x["timing_interpolated"]:
                t=((x["step"]-1)%12+1)/12.
                vref[3:6]=(1-t)*a[28:31]+t*b[28:31]
                changed+=1
            active_native+=int(x["timing_active"])
            ref_err=max(ref_err,float(np.max(abs(vref-x["joint_reference_velocity"]))))
            ref_err=max(ref_err,float(np.max(abs(b[7:19]-x["joint_reference_position"]))))
            pd_err=max(pd_err,float(np.max(abs(.2*(vref-x["joint_vel_pre"])-x["pd_velocity"]))))
            if "joint_passive_solver_buffer" in x:
                # Actual native damping relation; includes other passive terms if any.
                d=np.asarray([j["actual_damping"] for j in model["joints"]])
                passive=np.asarray(x["joint_passive_solver_buffer"])
                damp_err=max(damp_err,float(np.max(abs(passive+d*np.asarray(x["joint_vel_pre"])))))
                damp_samples+=1
                if 177<=stage<=184 and abs(x["requested"][5]-x["applied"][5])>1e-8:
                    j=5
                    clipped.append(dict(stage=stage,v=x["joint_vel_pre"][j],passive=x["joint_passive_solver_buffer"][j],
                        actuator=x["joint_actuator_solver_buffer"][j],partial_net=x["joint_passive_solver_buffer"][j]+x["joint_actuator_solver_buffer"][j],
                        constraint=x["joint_constraint_solver_buffer"][j],bias=x["joint_bias_solver_buffer"][j],
                        request=x["requested"][j],applied=x["applied"][j]))
        if len(rows)==12:
            j=5;start=rows[0];end=rows[-1]
            paired.append(dict(stage=stage,active=s["active"],pred_start_vel=float(a[25+j]),pred_end_vel=float(b[25+j]),actual_start_vel=start["joint_vel_pre"][j],
                actual_end_vel=end["joint_vel_post"][j],pred_acc=s["model_acceleration"][6+j],
                actual_avg_acc=(end["joint_vel_post"][j]-start["joint_vel_pre"][j])/.024,
                pred_acc_integral_residual=(b[25+j]-a[25+j])/.024-s["model_acceleration"][6+j],
                velocity_error=end["joint_vel_post"][j]-float(b[25+j]),
                actual_end_q=end["joint_pos_post"][j],pred_end_q=float(b[7+j]),
                same_start_state_max=float(np.max(abs(a-initial))),actual_end_sphere_z=end["feet"][1][2]))
    assert ref_err<1e-10 and pd_err<1e-10
    assert changed==active_native if r["variant"]=="interpolated" else changed==0
    assert len(model["joints"])==12
    q.update(time_mode=r["variant"],actual_mass=model["actual_total_mass"],upstream_mass=model["upstream_total_mass"],
        model_joint_damping=sorted(set(j["upstream_damping"] for j in model["joints"])),
        actual_joint_damping=sorted(set(j["actual_damping"] for j in model["joints"])),
        armature_equal=all(j["actual_armature"]==j["upstream_armature"] for j in model["joints"]),
        frictionloss_equal=all(j["actual_frictionloss"]==j["upstream_frictionloss"] for j in model["joints"]),
        named_bodies=len(model["bodies"]),timing_rows=paired,active_native=active_native,changed_native=changed,
        reference_error=ref_err,pd_error=pd_err,passive_buffer_samples=damp_samples,max_passive_damping_residual=damp_err,clipped_native_force_samples=clipped)
    return q

def rang(a,key):
    x=[r[key] for r in a]
    return [min(x),max(x)] if x else None

def audit(p):
    rs=[json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob("*.json.xz"))]
    rows=[run_receipt(p,r) for r in rs];summary={}
    for v in sorted(set(r["variant"] for r in rows)):
        a=[r for r in rows if r["variant"]==v];es=[e for r in a for e in r["events_decision"]]
        fr=[r["fr"] for r in a if r["fr"]]
        ts=[x for r in a for x in r["timing_rows"]];force=[x for r in a for x in r["clipped_native_force_samples"]]
        detail={}
        for stage in (181,182):
            t=[x for x in ts if x["stage"]==stage]
            detail[str(stage)]={k:rang(t,k) for k in ("pred_start_vel","pred_end_vel","actual_start_vel","actual_end_vel","pred_acc","actual_avg_acc","velocity_error","pred_acc_integral_residual")}
        summary[v]=dict(n=len(a),strict=sum(r["qualified"] for r in a),status=dict(Counter(r["status"] for r in a)),rear_final=sum(r["rear_final"] for r in a),
            max_nonfoot_N=max(r["peak_nonfoot_N"] for r in a),side_steps=np.sum([r["side_steps"] for r in a],axis=0).tolist(),
            flags=sum(r["flags"] for r in a),solves=sum(r["solves"] for r in a),fl_releases=sum(e["actual_release"] is not None for e in es if e["crossing"]==["FL_foot"]),
            releases=sum(e["actual_release"] is not None for e in es),actual_support=sum(e["support"] for e in es),
            old_clearance=sum(e["old"] for e in es),literal_clearance=sum(e["literal"] for e in es),cert_clearance=sum(e["certified"] for e in es),
            fr_support=sum(e["support"] for e in es if e["crossing"]==["FR_foot"]),fr_certified=sum(e["certified"] for e in es if e["crossing"]==["FR_foot"]),
            all_four=sum(len(r["events_decision"])==4 and all(e["actual_release"] is not None and e["support"] and e["certified"] for e in r["events_decision"]) for r in a),
            fr_z_range=rang(fr,"z"),fr_z_median=float(np.median([x["z"] for x in fr])) if fr else None,
            fr_edge_min=min((e["edge"]["FR_foot"] for e in es if e["crossing"]==["FR_foot"]),default=None),
            fr_clips=sum(r["fr_descent_clips"] for r in a),max_torque_loss=max(r["fr_max_torque_loss"] for r in a),
            active_native=sum(r["active_native"] for r in a),changed_native=sum(r["changed_native"] for r in a),active_stage_hist=dict(Counter(x["stage"] for x in ts if x["active"])),
            stage_alignment_rows=len(ts),stage_detail=detail,max_reference_error=max(r["reference_error"] for r in a),max_pd_error=max(r["pd_error"] for r in a),
            passive_samples=sum(r["passive_buffer_samples"] for r in a),max_passive_damping_residual=max(r["max_passive_damping_residual"] for r in a),
            clipped_force_samples=len(force),force_ranges={k:rang(force,k) for k in ("v","passive","actuator","partial_net","constraint","bias")},
            actual_mass_range=rang(a,"actual_mass"),upstream_mass_range=rang(a,"upstream_mass"),
            proof_queries=sum(r["proof_queries"] for r in a),projection_axes=sum(r["projection_axes"] for r in a),
            invalid_proofs=sum(r["invalid_proofs"] for r in a),max_recompute_error_m=max(r["proof_max_recompute_error_m"] for r in a),
            contact_resolved_count=sum(r["contact_resolved_count"] for r in a),contact_resolved_accepted=sum(r["contact_resolved_accepted"] for r in a),
            clone_forwards=sum(r["clone_forwards"] for r in a),clone_queries=sum(r["clone_queries"] for r in a))
    pairs={}
    for r in rows:pairs.setdefault((r["seed"],r["pose"]),[]).append(r)
    paired=[]
    for k,rr in pairs.items():
        if len(rr)!=2:continue
        a=next(r for r in rr if r["variant"]=="endpoint");b=next(r for r in rr if r["variant"]=="interpolated")
        paired.append(dict(seed=k[0],pose=k[1],old_strict=a["qualified"],new_strict=b["qualified"],
            fr_z_delta_m=None if a["fr"] is None or b["fr"] is None else b["fr"]["z"]-a["fr"]["z"],
            old_clips=a["fr_descent_clips"],new_clips=b["fr_descent_clips"],rawsha_equal=a["rawsha"]==b["rawsha"]))
    return dict(n=len(rows),steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in rs),queries=sum(r["queries"] for r in rows),
        matched_groups=len(pairs),variants=summary,paired=paired,rows=rows)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dirs",nargs="+",type=Path);a=p.parse_args()
    for d in a.dirs:
        r=audit(d);(d/"summary.json").write_text(json.dumps(r,indent=2)+"\n")
        print(d,r["n"],r["steps"],r["numeric_valid"],r["queries"],json.dumps(r["variants"],indent=1))
