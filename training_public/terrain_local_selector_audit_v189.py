# SPDX-License-Identifier: Apache-2.0
"""Independent receipt check for v188/189 (no native integration in audit)."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_certified_audit_v156 import recompute,LEGS
from training_public.terrain_event_transfer_v140 import sphere_box_signed
from training_public.terrain_local_selector_v188 import CHOICES,choose_from_predictions,RESIDUAL_NM
from training_public.terrain_leg_clearance_v130 import RESERVE
from training_public.terrain_ssqp_flat_v115 import STAGE

def unpack(p):return json.loads(lzma.decompress(p.read_bytes()))

def trailing(load):
    ans=0
    for x in load[::-1]:
        if x<=1.:break
        ans+=1
    return ans

def audit_one(p,r):
    ar=np.load(p/r["all_leg_trace_file"]);steps=ar["steps"];idx={int(k):i for i,k in enumerate(steps)}
    arr=ar["raw_aabb"];effective=np.where(arr[...,1]>0,arr[...,1],arr[...,0]);loads=ar["loads"];feet=ar["feet"]
    assert np.all(np.diff(steps)>0) and len(steps)==r["all_leg_trace_meta"]["stored_samples"]
    assert r["all_leg_trace_meta"]["total_samples"]==r["steps"] and int(ar["query_count"])==20*r["steps"]
    cx,cy,hx,hy,h=r["contract"]["strip"]
    bc=np.array([cx,cy,h/2]);bs=np.array([hx,hy,h/2]);x1=cx+hx
    max_error=0.;proof_count=bad=0;by_name={n:[] for n in LEGS}
    for row in r["prospective_proof"]:
        step=row["step"];j=LEGS.index(row["leg"])
        assert row["stage"]==(step-1)//12
        if step in idx:
            k=idx[step]
            assert np.array_equal(feet[k,j],row["center"])
            assert np.array_equal(loads[k,j],[row["ground_N"],row["top_N"],row["side_N"]])
        exact=float(sphere_box_signed(row["center"],bc,bs,.022))
        assert abs(exact-row["exact_foot_m"])<1e-10
        lbs=[];old=[]
        for geo in row["geoms"]:
            proof_count+=1
            if geo is None:bad+=1;continue
            aa,pr,lb=recompute(geo,bc,bs)
            max_error=max(max_error,abs(aa-geo["aabb_m"]),abs(pr-geo["projection_m"]),abs(lb-geo["lower_m"]))
            lbs.append(lb);old.append(geo["aabb_m"] if geo["aabb_m"]>0 else geo["raw_m"])
        if len(lbs)==4:
            assert abs(min(lbs)-row["nonfoot_lower_m"])<1e-10
            if step in idx:assert abs(min(old)-effective[idx[step],j,0])<1e-10
        else:assert row["nonfoot_lower_m"] is None
        by_name[row["leg"]].append(row)
    assert max_error<1e-10 and proof_count==4*len(r["prospective_proof"])
    decisions=[]
    for g in r["overlap_receipts"]:
        if not (g["actual_release"] is not None or g["rejected"]):continue
        b=g["boundary"];stage=g["stage"]
        interval=list(range((b-4)*12+1,stage*12+1))
        assert all(k in idx for k in interval),"missing actual native receipt in decision window"
        ix=[idx[k] for k in interval]
        actual_streak={}
        for name in g["incoming"]:
            j=LEGS.index(name)
            # Intended touchdown surface from the prior-period target.
            prev=next(z for z in r["all_leg_trace_meta"]["plans"] if z["stage"]==b-1)
            destination=prev["swing_targets"][name][1]
            channel=0 if destination[2]<h/2 else 1
            actual_streak[name]=trailing(loads[ix,j,channel].tolist())
            assert actual_streak[name]==g["streak"][j],(name,destination,actual_streak[name],g["streak"])
        assert g["support"]==all(v>=3 for v in actual_streak.values())
        for name in g["crossing"]:
            rows=[x for x in by_name[name] if b-4<=x["stage"]<stage]
            assert len(rows)==g["cert_count"][name] or g["cert_invalid"][name]
            if not g["cert_invalid"][name]:
                nf=min(x["nonfoot_lower_m"] for x in rows)
                prefix=min(x["nonfoot_lower_m"] if x["top_N"]>0 and x["center"][0]<=x1+.022 else min(x["nonfoot_lower_m"],x["exact_foot_m"]) for x in rows)
                edge=min(x["exact_foot_m"] for x in rows if x["center"][0]>=x1-.022)
                assert abs(nf-g["cert_nf"][name])<1e-10 and abs(prefix-g["cert_prefix"][name])<1e-10 and abs(edge-g["edge_exact_min"][name])<1e-10
        if g["actual_release"] is not None:
            assert g["support"] and g["certified_clearance"] and g["clearance"]
            assert g["stage"] in (b+4,b+5)
        decisions.append(dict(boundary=b,stage=stage,crossing=g["crossing"],actual_support=g["support"],clearance=g["certified_clearance"],
            actual_release=g["actual_release"],streak=actual_streak,edge=g["edge_exact_min"],nf=g["cert_nf"],side=g["side_loaded"],
            actual_fr_z_m=float(feet[ix[-1],1,2]),actual_fr_ground_N=float(loads[ix[-1],1,0])))
    # Independent decomposition of physically applied commands and unchanged
    # asymmetric speed envelope; bounded residual only FR, unchanged all others.
    receipt_rows=r["entry_tracking"];decomp_error=0.;clip_error=0.;max_res=0.;intervened=0
    for a in receipt_rows:
        res=np.asarray(a.get("local_residual_Nm",np.zeros(12)))
        assert res.shape==(12,) and np.array_equal(res[:3],np.zeros(3)) and np.array_equal(res[6:],np.zeros(6))
        assert np.linalg.norm(res)<=RESIDUAL_NM+1e-12
        max_res=max(max_res,float(np.linalg.norm(res)));intervened+=int(np.any(res))
        req=np.asarray(a["feedforward"])+np.asarray(a["pd_position"])+np.asarray(a["pd_velocity"])+res
        decomp_error=max(decomp_error,float(np.max(np.abs(req-a["requested"]))))
        applied=np.clip(req,np.asarray(a["physical_lo"]),np.asarray(a["physical_hi"]))
        clip_error=max(clip_error,float(np.max(np.abs(applied-a["applied"]))))
        assert all(np.isfinite(req))
    assert max(decomp_error,clip_error)<1e-8
    forecasts=r.get("local_selector_v188",[])
    forecasts_steps=0;forecast_queries=0;forecast_error_z=[];forecast_joint_rmse=[]
    for row in forecasts:
        pred=row["branches"];assert len(pred)==len(CHOICES)
        for a,b in zip(pred,CHOICES):
            assert np.array_equal(a["residual_Nm"],b)
            assert a["peak_applied_Nm"]<=23.5+1e-10
        j,score=choose_from_predictions(pred) if pred[0]["valid"] else (0,0.)
        assert row["chosen"]==j and abs(score-row["estimated_gain_m"])<1e-10
        forecasts_steps+=sum(x["steps"] for x in pred)
        forecast_queries+=sum(x["proof_queries"] for x in pred)
        actual=[a for a in receipt_rows if a["stage"]==row["stage"]]
        if len(actual)==12:
            for a in actual:assert np.array_equal(a["local_residual_Nm"][3:6],CHOICES[j])
            end=actual[-1];forecast=pred[j]
            forecast_error_z.append(abs(float(end["feet"][1][2])-forecast["fr_end_z"]))
            if "joint_vel_post" in end:
                forecast_joint_rmse.append(float(np.sqrt(np.mean((np.asarray(end["joint_vel_post"])-np.asarray(forecast["branch_final_qvel"][-12:]))**2))))
    duration=np.asarray([a["seconds"] for a in forecasts])
    original=np.asarray([a["seconds"] for a in r["solves"]])
    fr=next((a for a in decisions if a["crossing"]==["FR_foot"]),None)
    return dict(seed=r["seed"],pose=r["pose"],domain=r["domain"],variant=r["variant"],shape=r["shape"],
      qualified=r["qualified"],numeric_valid=r["numeric_valid"],steps=r["steps"],status=r["status"],
      peak_nonfoot_N=r["peak_nonfoot_N"],peak_applied_Nm=r["peak_applied_Nm"],side_steps=r["side_steps"],
      flags=r["nonconverged"],solves=r["known_convergence"],decisions=decisions,fr=fr,
      rawsha=str(ar["original_raw_sha"]),query_count=int(ar["query_count"]),
      actual_proof_queries=proof_count,actual_projection_axes=17*proof_count,invalid_proofs=bad,max_recompute_err_m=max_error,
      contact_clone_forwards=r["contact_resolved"]["forward_calls"],contact_clone_distance_queries=r["contact_resolved"]["distance_calls"],
      forecast_stages=len(forecasts),selected_stages=sum(a["chosen"]!=0 for a in forecasts),forecast_clone_steps=forecasts_steps,
      forecast_proof_queries=forecast_queries,forecast_projection_axes=17*forecast_queries,
      forecast_seconds=duration.tolist(),selected_stage_hist=dict(Counter(a["stage"] for a in forecasts if a["chosen"])),
      forecast_z_error_m=forecast_error_z,forecast_joint_rmse=forecast_joint_rmse,
      mpc_seconds=original.tolist(),receipt_count=len(receipt_rows),intervened_receipts=intervened,
      max_residual_norm_Nm=max_res,max_decomp_error=decomp_error,max_clip_error=clip_error,contract=r["contract"])

def med(x):return float(np.median(x)) if x else None

def p95(x):return float(np.percentile(x,95)) if x else None

def summarize(rows):
    a={}
    for mode in ("endpoint","oracle_selector"):
        group=[r for r in rows if r["variant"]==mode]
        decisions=[x for r in group for x in r["decisions"]];fr=[x for x in decisions if x["crossing"]==["FR_foot"]]
        s=[x for r in group for x in r["forecast_seconds"]];m=[x for r in group for x in r["mpc_seconds"]]
        ze=[x for r in group for x in r["forecast_z_error_m"]]
        a[mode]=dict(n=len(group),strict=sum(r["qualified"] for r in group),numeric_valid=sum(r["numeric_valid"] for r in group),
            status=dict(Counter(r["status"] for r in group)),steps=sum(r["steps"] for r in group),
            peak_nonfoot_N=max(r["peak_nonfoot_N"] for r in group),peak_applied_Nm=max(r["peak_applied_Nm"] for r in group),
            side_steps=np.sum([r["side_steps"] for r in group],axis=0).tolist(),flags=sum(r["flags"] for r in group),
            solves=sum(r["solves"] for r in group),event_releases=sum(x["actual_release"] is not None for x in decisions),
            fl_release=sum(x["actual_release"] is not None for x in decisions if x["crossing"]==["FL_foot"]),
            fr_actual_support=sum(x["actual_support"] for x in fr),fr_certified=sum(x["clearance"] for x in fr),
            fr_both=sum(x["actual_support"] and x["clearance"] for x in fr),
            fr_streaks=[x["streak"]["FR_foot"] for x in fr],fr_z_median_m=med([x["actual_fr_z_m"] for x in fr]),
            fr_edge_min_m=min((x["edge"]["FR_foot"] for x in fr),default=None),
            all_four=sum(len(r["decisions"])==4 and all(a["actual_release"] is not None and a["actual_support"] and a["clearance"] for a in r["decisions"]) for r in group),
            forecast_stages=sum(r["forecast_stages"] for r in group),selected_stages=sum(r["selected_stages"] for r in group),
            forecast_clone_steps=sum(r["forecast_clone_steps"] for r in group),
            forecast_proof_queries=sum(r["forecast_proof_queries"] for r in group),
            forecast_p95_seconds=p95(s),forecast_overrun=sum(x>STAGE for x in s),mpc_p95_seconds=p95(m),mpc_overrun=sum(x>STAGE for x in m),
            forecast_chosen_z_error_median_m=med(ze),forecast_chosen_z_error_max_m=max(ze,default=None),
            actual_proof_queries=sum(r["actual_proof_queries"] for r in group),ordinary_queries=sum(r["query_count"] for r in group))
    paired=[]
    for seed,pose in sorted(set((r["seed"],r["pose"]) for r in rows)):
        old,new=[next(r for r in rows if r["seed"]==seed and r["pose"]==pose and r["variant"]==m) for m in ("endpoint","oracle_selector")]
        assert old["contract"]==new["contract"]
        paired.append(dict(seed=seed,pose=pose,domain=old["domain"],old_strict=old["qualified"],new_strict=new["qualified"],
            fr_z_delta_m=None if not old["fr"] or not new["fr"] else new["fr"]["actual_fr_z_m"]-old["fr"]["actual_fr_z_m"],
            old_fr_support=bool(old["fr"] and old["fr"]["actual_support"]),new_fr_support=bool(new["fr"] and new["fr"]["actual_support"]),
            old_fr_cert=bool(old["fr"] and old["fr"]["clearance"]),new_fr_cert=bool(new["fr"] and new["fr"]["clearance"]),
            old_side=old["side_steps"],new_side=new["side_steps"],old_nonfoot_N=old["peak_nonfoot_N"],new_nonfoot_N=new["peak_nonfoot_N"],
            rawsha_equal=old["rawsha"]==new["rawsha"]))
    return dict(attempts=len(rows),native_steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in rows),
       total_proof_queries=sum(r["actual_proof_queries"] for r in rows),
       contact_clone_forwards=sum(r["contact_clone_forwards"] for r in rows),contact_clone_distance_queries=sum(r["contact_clone_distance_queries"] for r in rows),
       max_proof_recompute_error_m=max(r["max_recompute_err_m"] for r in rows),variants=a,paired=paired,rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("dirs",type=Path,nargs="+");a=p.parse_args()
    for d in a.dirs:
        rows=[audit_one(d,unpack(f)) for f in sorted(d.glob("*.json.xz"))]
        summary=summarize(rows)
        (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
        print(d,json.dumps({k:v for k,v in summary.items() if k!="rows"},indent=2),flush=True)
if __name__=="__main__":main()
