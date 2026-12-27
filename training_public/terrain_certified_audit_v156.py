# SPDX-License-Identifier: Apache-2.0
"""Replay sampled primitive proofs from actual archived transforms, not dynamics."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco as mj
from training_public.terrain_all_leg_receipts_v139 import analyze
from training_public.terrain_distance_certificate_v153 import extent
from training_public.terrain_event_transfer_v140 import sphere_box_signed
LEGS=("FL_foot","FR_foot","RL_foot","RR_foot")

def recompute(g,box_c,box_size):
    R=np.asarray(g["rotation"]);c=np.asarray(g["center"]);s=np.asarray(g["size"])
    typ=g["geom_kind"];ax=np.asarray(g["axis"]);norm=np.linalg.norm(ax)
    assert np.max(abs(R.T@R-np.eye(3)))<=1e-10
    if typ==int(mj.mjtGeom.mjGEOM_CYLINDER):local=np.array([s[0],s[0],s[1]])
    elif typ==int(mj.mjtGeom.mjGEOM_BOX):local=s
    else:raise ValueError("unexpected archived nonfoot primitive")
    aabb=float(np.linalg.norm(np.maximum(0.,np.abs(c-box_c)-np.abs(R)@local-box_size)))
    if norm<1e-12:proj=0.
    else:
        u=ax/norm
        proj=max(0.,abs(float((box_c-c)@u))-extent(typ,s,R,u)-float(abs(u)@box_size)-1e-10)
    return aabb,proj,max(0.,aabb-1e-10,proj)

def run_receipt(p,r):
    q=analyze(p,r);a=np.load(p/r["all_leg_trace_file"])
    z=a["raw_aabb"];effective=np.where(z[...,1]>0,z[...,1],z[...,0])
    cx,cy,hx,hy,h=r["contract"]["strip"];box_c=np.array([cx,cy,h/2]);box_size=np.array([hx,hy,h/2]);x1=cx+hx
    by_name={n:[] for n in LEGS};max_err=0.;nquery=0;bad=0;improved=0;native_zero=0
    for row in r["prospective_proof"]:
        k=row["step"]-1;j=LEGS.index(row["leg"])
        assert (k//12)==row["stage"] and np.array_equal(a["feet"][k,j],row["center"])
        assert np.array_equal(a["loads"][k,j],[row["ground_N"],row["top_N"],row["side_N"]])
        exact=float(sphere_box_signed(row["center"],box_c,box_size,.022))
        assert abs(exact-row["exact_foot_m"])<1e-10
        low=[];old=[]
        for g in row["geoms"]:
            nquery+=1
            if g is None:bad+=1;continue
            aa,pr,lb=recompute(g,box_c,box_size)
            max_err=max(max_err,abs(aa-g["aabb_m"]),abs(pr-g["projection_m"]),abs(lb-g["lower_m"]))
            low.append(g["lower_m"]);old.append(g["aabb_m"] if g["aabb_m"]>0 else g["raw_m"])
            improved+=int(g["aabb_m"]<.005<=g["lower_m"])
            native_zero+=int(g["raw_m"]==0 and g["lower_m"]>0.)
        if len(low)==4:
            assert abs(min(low)-row["nonfoot_lower_m"])<1e-10
            assert abs(min(old)-effective[k,j,0])<1e-10
        else:assert row["nonfoot_lower_m"] is None
        by_name[row["leg"]].append(row)
    assert max_err<1e-10
    assert nquery==4*len(r["prospective_proof"])
    events=[]
    for g in r.get("overlap_receipts",[]):
        if not (g["actual_release"] is not None or g["rejected"]):continue
        ev=dict(boundary=g["boundary"],stage=g["stage"],crossing=g["crossing"],actual_release=g["actual_release"],
            support=g["support"],streak=g["streak"],certified=g["certified_clearance"],old=g["old_clearance"],
            literal=bool(g["old_clearance"] and not any(g["early_penetration"].values())),
            side=g["side_loaded"],unresolved=g["unresolved_early"],nf=g["cert_nf"],prefix=g["cert_prefix"],edge=g["edge_exact_min"],count=g["cert_count"],expected=g["cert_expected"])
        for n in g["crossing"]:
            rows=[x for x in by_name[n] if g["boundary"]-4<=x["stage"]<g["stage"]]
            assert len(rows)==g["cert_count"][n] or g["cert_invalid"][n]
            if not g["cert_invalid"][n]:
                nf=min(x["nonfoot_lower_m"] for x in rows)
                prefix=min(x["nonfoot_lower_m"] if x["top_N"]>0 and x["center"][0]<=x1+.022 else min(x["nonfoot_lower_m"],x["exact_foot_m"]) for x in rows)
                edge=min(x["exact_foot_m"] for x in rows if x["center"][0]>=x1-.022)
                assert abs(nf-g["cert_nf"][n])<1e-10 and abs(prefix-g["cert_prefix"][n])<1e-10 and abs(edge-g["edge_exact_min"][n])<1e-10
        events.append(ev)
    # FR physically measured at final decision, not planned touchdown.
    fr=None
    if events and events[-1]["crossing"]==["FR_foot"]:
        t=[x for x in r["entry_tracking"] if 181<=x["stage"]<=184]
        full=[x for x in r["entry_tracking"] if 177<=x["stage"]<=184]
        clipped=[(x["stage"],j,float(a),float(b),float(x["joint_velocity"][3+j])) for x in full
                 for j,(a,b) in enumerate(zip(x["requested"][3:6],x["applied"][3:6])) if abs(a-b)>1e-8]
        final=t[-1];prev=[x for x in t if x["stage"]==183][-1];j=1
        fr=dict(z=final["feet"][j][2],x=final["feet"][j][0],ground_N=final["ground"][j],down_velocity=(prev["feet"][j][2]-final["feet"][j][2])/.024,
            frame_z_error=final["actual_frame"][j][2]-final["predicted_next"][j][2],frame_pred_z=final["predicted_next"][j][2],
            request_max=max(max(abs(v) for v in x["requested"][3:6]) for x in t),
            applied_max=max(max(abs(v) for v in x["applied"][3:6]) for x in t),
            clips=sum(sum(abs(a-b)>1e-8 for a,b in zip(x["requested"][3:6],x["applied"][3:6])) for x in t),
            joint_speed_max=max(max(abs(v) for v in x["joint_velocity"][3:6]) for x in t),descent_clips=len(clipped),
            descent_clip_hist=dict(Counter(f"{a[0]}:{a[1]}" for a in clipped)),descent_max_torque_loss=max((abs(a[2]-a[3]) for a in clipped),default=0.))
    q.update(shape=r["shape"],events_decision=events,proof_rows=len(r["prospective_proof"]),proof_queries=nquery,projection_axes=nquery*17,
        invalid_proofs=bad,proof_max_recompute_error_m=max_err,aabb_below5_cert_ge5=improved,native_zero_positive=native_zero,
        peak_nonfoot_N=r["peak_nonfoot_N"],side_steps=r["side_steps"],rear_final=r["rear_final"],flags=r["nonconverged"],solves=r["known_convergence"],fr=fr,
        root_x_last=r["rows"][-1]["x"],rawsha=str(a["original_raw_sha"]),contact_resolved_count=len(r["contact_resolved"]["rows"]),
        contact_resolved_accepted=sum(x["accepted"] for x in r["contact_resolved"]["rows"]),
        clone_forwards=r["contact_resolved"]["forward_calls"],clone_queries=r["contact_resolved"]["distance_calls"])
    return q

def audit(p):
    records=[json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob("*.json.xz"))]
    rows=[run_receipt(p,r) for r in records]
    summary={}
    for v in sorted(set(r["variant"] for r in rows)):
        a=[r for r in rows if r["variant"]==v];es=[e for r in a for e in r["events_decision"]]
        fr=[r["fr"] for r in a if r["fr"]];fr_events=[e for e in es if e["crossing"]==["FR_foot"]]
        summary[v]=dict(n=len(a),strict=sum(r["qualified"] for r in a),status=dict(Counter(r["status"] for r in a)),rear_final=sum(r["rear_final"] for r in a),
            max_nonfoot_N=max(r["peak_nonfoot_N"] for r in a),side_steps=np.sum([r["side_steps"] for r in a],axis=0).tolist(),flags=sum(r["flags"] for r in a),solves=sum(r["solves"] for r in a),
            event_releases=sum(e["actual_release"] is not None for e in es),event_actual_support=sum(e["support"] for e in es),old_clearance=sum(e["old"] for e in es),literal_clearance=sum(e["literal"] for e in es),cert_clearance=sum(e["certified"] for e in es),
            actual_all_four=sum(len(r["events_decision"])==4 and all(e["actual_release"] is not None and e["support"] and e["certified"] for e in r["events_decision"]) for r in a),
            fl_releases=sum(e["actual_release"] is not None for e in es if e["crossing"]==["FL_foot"]),
            fr_support=sum(e["support"] for e in fr_events),fr_certified=sum(e["certified"] for e in fr_events),
            fr_edge_min=min((e["edge"]["FR_foot"] for e in fr_events),default=None),
            fr_streaks=[e["streak"][1] for e in fr_events],
            fr_z_range=[min(x["z"] for x in fr),max(x["z"] for x in fr)] if fr else None,
            fr_frame_z_error_range=[min(x["frame_z_error"] for x in fr),max(x["frame_z_error"] for x in fr)] if fr else None,
            fr_down_velocity_range=[min(x["down_velocity"] for x in fr),max(x["down_velocity"] for x in fr)] if fr else None,
            fr_req_max=max((x["request_max"] for x in fr),default=None),fr_applied_max=max((x["applied_max"] for x in fr),default=None),fr_clips=sum(x["clips"] for x in fr),
            fr_joint_speed_max=max((x["joint_speed_max"] for x in fr),default=None),
            fr_descent_clips=sum(x["descent_clips"] for x in fr),fr_descent_clip_hist={k:sum(x["descent_clip_hist"].get(k,0) for x in fr) for k in sorted({k for x in fr for k in x["descent_clip_hist"]})},
            fr_descent_max_torque_loss=max((x["descent_max_torque_loss"] for x in fr),default=None),
            proof_rows=sum(r["proof_rows"] for r in a),proof_queries=sum(r["proof_queries"] for r in a),projection_axes=sum(r["projection_axes"] for r in a),
            invalid_proofs=sum(r["invalid_proofs"] for r in a),max_recompute_error_m=max(r["proof_max_recompute_error_m"] for r in a),
            aabb_below5_cert_ge5=sum(r["aabb_below5_cert_ge5"] for r in a),native_zero_positive=sum(r["native_zero_positive"] for r in a),
            contact_resolved_count=sum(r["contact_resolved_count"] for r in a),contact_resolved_accepted=sum(r["contact_resolved_accepted"] for r in a),
            clone_forwards=sum(r["clone_forwards"] for r in a),clone_queries=sum(r["clone_queries"] for r in a))
    pairs={}
    for r in rows:pairs.setdefault((r["seed"],r["pose"]),[]).append(r)
    return dict(n=len(rows),steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in records),
        queries=sum(r["queries"] for r in rows),matched_groups=len(pairs),identical_raw_sha_pairs=sum(len(p)==2 and p[0]["rawsha"]==p[1]["rawsha"] for p in pairs.values()),variants=summary,rows=rows)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dirs",nargs="+",type=Path);a=p.parse_args()
    for d in a.dirs:
        q=audit(d);(d/"summary.json").write_text(json.dumps(q,indent=2)+"\n")
        print(d,q["n"],q["steps"],q["numeric_valid"],q["queries"],q["identical_raw_sha_pairs"],json.dumps(q["variants"],indent=1))
