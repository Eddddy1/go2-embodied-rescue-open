# SPDX-License-Identifier: Apache-2.0
"""Recompute paired outcomes and diagnostic certified clearances from archives."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_all_leg_receipts_v139 import analyze
from training_public.terrain_distance_certificate_v153 import extent
from training_public.terrain_event_transfer_v140 import sphere_box_signed

def certificate_audit(r):
    rows=r.get("distance_certificate",[])
    if not rows:return None
    cx,cy,hx,hy,h=r["contract"]["strip"];x1=cx+hx
    old_nf=[];old_prefix=[];cert_nf=[];cert_prefix=[];exact_edge=[]
    reevaluated=0;improved=0;max_err=0.;zeros=0;queries=0;raw_positive_excess=0.;support_axes=0
    for row in rows:
        gs=row["geoms"];assert len(gs)==5
        exact=float(sphere_box_signed(row["foot_center"],[cx,cy,h/2],[hx,hy,h/2],.022))
        assert abs(exact-row["exact_sphere_m"])<1e-10
        for g in gs:
            assert abs(g["lower_m"]-max(g["aabb_m"],g["projection_m"]))<1e-12
            improved+=int(g["aabb_m"]<.005<=g["lower_m"])
            zeros+=int(g["raw_m"]==0 and g["lower_m"]>0)
            queries+=1;support_axes+=17
            if g["raw_m"]>0:raw_positive_excess=max(raw_positive_excess,g["projection_m"]-g["raw_m"])
            if "center" not in g:continue
            ax=np.asarray(g["axis"]);norm=np.linalg.norm(ax)
            if norm<1e-12:gap=0.
            else:
                u=ax/norm
                gap=max(0.,abs(float((np.array([cx,cy,h/2])-g["center"])@u))-extent(g["geom_kind"],np.asarray(g["size"]),np.asarray(g["rotation"]),u)-float(abs(u)@np.array([hx,hy,h/2]))-1e-10)
            max_err=max(max_err,abs(gap-g["projection_m"]));reevaluated+=1
        old=[g["aabb_m"] if g["aabb_m"]>0 else g["raw_m"] for g in gs]
        nf=min(old[:-1]);cf=min(g["lower_m"] for g in gs[:-1]);old_nf.append(nf);cert_nf.append(cf)
        top_exempt=row["top_N"]>0 and row["foot_center"][0]<=x1+.022
        old_prefix.append(nf if top_exempt else min(nf,old[-1]))
        cert_prefix.append(cf if top_exempt else min(cf,exact))
        if row["foot_center"][0]>=x1-.022:exact_edge.append(exact)
    g=r["overlap_receipts"][-1]
    assert abs(min(old_nf)-g["nonfoot_min"]["FL_foot"])<1e-10
    assert abs(min(old_prefix)-g["prefix_min"]["FL_foot"])<1e-10
    assert abs(min(exact_edge)-g["edge_exact_min"]["FL_foot"])<1e-10
    assert max_err<1e-10
    candidate=bool(min(cert_nf)>=.005 and min(cert_prefix)>=.005 and min(exact_edge)>=.005
        and not g["unresolved_early"]["FL_foot"] and not g["side_loaded"]["FL_foot"] and g["support"])
    # "would satisfy sampled observed proof", NOT actual release or endpoint.
    return dict(samples=len(rows),queries=queries,support_axes=support_axes,recomputed_projections=reevaluated,max_recompute_error_m=max_err,
        native_zero_cert_positive=zeros,aabb_below5_certificate_atleast5=improved,max_projection_minus_positive_raw=raw_positive_excess,
        old_nonfoot_min=min(old_nf),old_prefix_min=min(old_prefix),cert_nonfoot_min=min(cert_nf),cert_prefix_min=min(cert_prefix),
        exact_edge_min=min(exact_edge),diagnostic_conjunctive_pass=candidate)
def run_receipt(p,r):
    q=analyze(p,r);g=r["overlap_receipts"][-1]
    track=[x for x in r["entry_tracking"] if x.get("actual_frame") is not None and x["stage"] in (173,174)]
    aligned=[float(x["actual_frame"][0][0]-x["predicted_next"][0][0]) for x in track]
    actual=[float(x["actual_frame"][0][0]-x["feet"][0][0]) for x in track]
    q.update(peak_nonfoot_N=r["peak_nonfoot_N"],side_steps=r["side_steps"],stop_root_x=r["rows"][-1]["x"],rear_final=r["rear_final"],
        flags=r["nonconverged"],solves=r["known_convergence"],support=g["support"],old_gate=g["clearance"],
        old_nf=g["nonfoot_min"]["FL_foot"],old_prefix=g["prefix_min"]["FL_foot"],edge=g["edge_exact_min"]["FL_foot"],
        max_fl_request_Nm=max(max(abs(v) for v in x["requested"][:3]) for x in r["entry_tracking"] if 166<=x["stage"]<=174),
        aligned_frame_dx=aligned,frame_minus_sphere_x=actual,certificate=certificate_audit(r))
    return q

def audit(p):
    rs=[json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob("*.json.xz"))]
    out={}
    for split in sorted(set(r["split"] for r in rs)):
        subset=[r for r in rs if r["split"]==split];rows=[run_receipt(p,r) for r in subset]
        summary={}
        for v in sorted(set(r["variant"] for r in rows)):
            a=[r for r in rows if r["variant"]==v];c=[r["certificate"] for r in a if r["certificate"]]
            summary[v]=dict(n=len(a),status=dict(Counter(r["status"] for r in a)),strict=sum(r["qualified"] for r in a),rear_final=sum(r["rear_final"] for r in a),
                actual_support=sum(r["support"] for r in a),old_gate=sum(r["old_gate"] for r in a),old_nf_min=min(r["old_nf"] for r in a),old_nf_max=max(r["old_nf"] for r in a),
                old_prefix_min=min(r["old_prefix"] for r in a),edge_min=min(r["edge"] for r in a),edge_max=max(r["edge"] for r in a),
                max_nonfoot_N=max(r["peak_nonfoot_N"] for r in a),side_steps=np.sum([r["side_steps"] for r in a],axis=0).tolist(),
                max_fl_requested_Nm=max(r["max_fl_request_Nm"] for r in a),
                actual_frame_dx_range=[min(x for r in a for x in r["aligned_frame_dx"]),max(x for r in a for x in r["aligned_frame_dx"])],
                frame_minus_sphere_range=[min(x for r in a for x in r["frame_minus_sphere_x"]),max(x for r in a for x in r["frame_minus_sphere_x"])],
                cert_nf_min=min((r["cert_nonfoot_min"] for r in c),default=None),cert_prefix_min=min((r["cert_prefix_min"] for r in c),default=None),
                diagnostic_cert_pass=sum(r["diagnostic_conjunctive_pass"] for r in c),actual_cert_native_queries=sum(r["queries"] for r in c),
                recomputed_projections=sum(r["recomputed_projections"] for r in c),max_recompute_error_m=max((r["max_recompute_error_m"] for r in c),default=None),
                native_zero_cert_positive=sum(r["native_zero_cert_positive"] for r in c),aabb_below5_certificate_atleast5=sum(r["aabb_below5_certificate_atleast5"] for r in c),
                projection_minus_positive_raw=max((r["max_projection_minus_positive_raw"] for r in c),default=None),support_axes=sum(r["support_axes"] for r in c))
        out[split]=dict(n=len(rows),steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in subset),queries=sum(r["queries"] for r in rows),variants=summary,rows=rows)
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dirs",nargs="+",type=Path);a=p.parse_args()
    for d in a.dirs:
        q=audit(d);(d/"summary.json").write_text(json.dumps(q,indent=2)+"\n")
        for k,v in q.items():print(k,v["n"],v["steps"],v["numeric_valid"],v["queries"],json.dumps(v["variants"],indent=1))
