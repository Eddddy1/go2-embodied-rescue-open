# SPDX-License-Identifier: Apache-2.0
"""Audit actual feedforward/PD/motor limits and sampled support proof."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_certified_audit_v156 import run_receipt as proof_receipt

def run_receipt(p,r):
    q=proof_receipt(p,r)
    rec=r["planner_limit_receipt"];bounds=rec["bounds"]
    assert len(bounds)==20 and rec["mode"]==r["variant"] and len(rec["model_joint_names"])==12
    upper=np.asarray(bounds[0]["torque_upper"]);vel=bounds[0]["velocity_upper"]
    assert all(np.array_equal(b["torque_upper"],upper) and b["velocity_upper"]==vel for b in bounds)
    assert rec["model_joint_names"]==[f"{leg}_{part}_joint" for leg in ("FL","FR","RL","RR") for part in ("hip","thigh","calf")]
    rows=r["entry_tracking"]
    req_err=0.;cap_err=0.;model_ff_excess=0.;clipped=[];all_fr=[];full_count=0
    for x in rows:
        ff=np.asarray(x["feedforward"]);pp=np.asarray(x["pd_position"]);pv=np.asarray(x["pd_velocity"])
        req=np.asarray(x["requested"]);app=np.asarray(x["applied"]);lo=np.asarray(x["physical_lo"]);hi=np.asarray(x["physical_hi"])
        v=np.asarray(x["joint_velocity"])
        req_err=max(req_err,float(np.max(abs(ff+pp+pv-req))))
        cap_err=max(cap_err,float(np.max(abs(np.clip(req,lo,hi)-app))))
        assert np.all(lo>=np.clip(-23.5*(1+v/30.),-23.5,0.)-1e-10)
        assert np.all(hi<=np.clip(23.5*(1-v/30.),0.,23.5)+1e-10)
        model_ff_excess=max(model_ff_excess,float(max(abs(ff)-upper)))
        if not 177<=x["stage"]<=184:continue
        full_count+=1
        for j in (3,4,5):
            all_fr.append(float(abs(ff[j])))
            if abs(req[j]-app[j])>1e-8:
                clipped.append(dict(stage=x["stage"],j=j,ff=float(ff[j]),pd_pos=float(pp[j]),pd_vel=float(pv[j]),req=float(req[j]),app=float(app[j]),lo=float(lo[j]),hi=float(hi[j]),v=float(v[j]),
                    ff_violates=bool(ff[j]<lo[j]-1e-8 or ff[j]>hi[j]+1e-8)))
    assert max(req_err,cap_err)<1e-10
    q.update(planner_torque_upper=upper.tolist(),planner_velocity_upper=vel,torque_samples=len(rows),max_request_reconstruction_error=req_err,max_cap_reconstruction_error=cap_err,
        maximum_feedforward_excess_over_planner_bound=model_ff_excess,fr_descent_sample_count=full_count,fr_descent_clips=len(clipped),
        fr_ff_outside_physical_on_clip=sum(x["ff_violates"] for x in clipped),fr_ff_max=max(all_fr,default=None),
        fr_clip_hist=dict(Counter(f'{x["stage"]}:{x["j"]}' for x in clipped)),fr_clipped_samples=clipped,
        fr_max_torque_loss=max((abs(x["req"]-x["app"]) for x in clipped),default=0.),
        stop_bodies=[x["robot_body"] for x in r["stop_receipt"]["contacts"]] if r["stop_receipt"] else [])
    return q

def audit(p):
    rs=[json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob("*.json.xz"))]
    rows=[run_receipt(p,r) for r in rs];summary={}
    for v in sorted(set(r["variant"] for r in rows)):
        a=[r for r in rows if r["variant"]==v];es=[e for r in a for e in r["events_decision"]];fr=[r["fr"] for r in a if r["fr"]]
        c=[x for r in a for x in r["fr_clipped_samples"]];complete_scope=[r for r in a if r["fr_descent_sample_count"]==96]
        cc=[x for r in complete_scope for x in r["fr_clipped_samples"]]
        summary[v]=dict(n=len(a),strict=sum(r["qualified"] for r in a),status=dict(Counter(r["status"] for r in a)),rear_final=sum(r["rear_final"] for r in a),
            max_nonfoot_N=max(r["peak_nonfoot_N"] for r in a),stop_bodies=dict(Counter(b for r in a for b in r["stop_bodies"])),
            side_steps=np.sum([r["side_steps"] for r in a],axis=0).tolist(),flags=sum(r["flags"] for r in a),solves=sum(r["solves"] for r in a),
            fl_releases=sum(e["actual_release"] is not None for e in es if e["crossing"]==["FL_foot"]),
            releases=sum(e["actual_release"] is not None for e in es),actual_support=sum(e["support"] for e in es),old_clearance=sum(e["old"] for e in es),literal_clearance=sum(e["literal"] for e in es),cert_clearance=sum(e["certified"] for e in es),
            fr_support=sum(e["support"] for e in es if e["crossing"]==["FR_foot"]),fr_certified=sum(e["certified"] for e in es if e["crossing"]==["FR_foot"]),
            all_four=sum(len(r["events_decision"])==4 and all(e["actual_release"] is not None and e["support"] and e["certified"] for e in r["events_decision"]) for r in a),
            fr_z_range=[min(x["z"] for x in fr),max(x["z"] for x in fr)] if fr else None,
            fr_z_median=float(np.median([x["z"] for x in fr])) if fr else None,
            fr_frame_z_error_range=[min(x["frame_z_error"] for x in fr),max(x["frame_z_error"] for x in fr)] if fr else None,
            fr_edge_min=min((e["edge"]["FR_foot"] for e in es if e["crossing"]==["FR_foot"]),default=None),
            complete_fr_scope=len(complete_scope),fr_all_clips=len(c),fr_full_scope_clips=len(cc),fr_clip_hist=dict(Counter(f'{x["stage"]}:{x["j"]}' for x in c)),
            ff_outside_physical_on_clip=sum(x["ff_violates"] for x in c),
            ff_range=[min(x["ff"] for x in c),max(x["ff"] for x in c)] if c else None,
            pd_position_range=[min(x["pd_pos"] for x in c),max(x["pd_pos"] for x in c)] if c else None,
            pd_velocity_range=[min(x["pd_vel"] for x in c),max(x["pd_vel"] for x in c)] if c else None,
            physical_hi_min=min((x["hi"] for x in c),default=None),pd_total_max=max((x["pd_pos"]+x["pd_vel"] for x in c),default=None),
            max_torque_loss=max((r["fr_max_torque_loss"] for r in a),default=0.),
            max_ff_excess_over_planner_bound=max(r["maximum_feedforward_excess_over_planner_bound"] for r in a),
            torque_samples=sum(r["torque_samples"] for r in a),proof_queries=sum(r["proof_queries"] for r in a),projection_axes=sum(r["projection_axes"] for r in a),
            invalid_proofs=sum(r["invalid_proofs"] for r in a),max_recompute_error_m=max(r["proof_max_recompute_error_m"] for r in a),
            aabb_below5_cert_ge5=sum(r["aabb_below5_cert_ge5"] for r in a),native_zero_positive=sum(r["native_zero_positive"] for r in a),
            contact_resolved_count=sum(r["contact_resolved_count"] for r in a),contact_resolved_accepted=sum(r["contact_resolved_accepted"] for r in a),
            clone_forwards=sum(r["clone_forwards"] for r in a),clone_queries=sum(r["clone_queries"] for r in a))
    pairs={}
    for r in rows:pairs.setdefault((r["seed"],r["pose"]),[]).append(r)
    return dict(n=len(rows),steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in rs),
        queries=sum(r["queries"] for r in rows),matched_groups=len(pairs),variants=summary,rows=rows)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dirs",nargs="+",type=Path);a=p.parse_args()
    for d in a.dirs:
        r=audit(d);(d/"summary.json").write_text(json.dumps(r,indent=2)+"\n")
        print(d,r["n"],r["steps"],r["numeric_valid"],r["queries"],json.dumps(r["variants"],indent=1))
