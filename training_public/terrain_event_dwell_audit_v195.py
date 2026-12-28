# SPDX-License-Identifier: Apache-2.0
"""Independent measured support, prospective geometry and dwell audit."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_certified_audit_v156 import recompute,LEGS
from training_public.terrain_event_transfer_v140 import sphere_box_signed
from training_public.terrain_local_selector_audit_v189 import trailing
from training_public.terrain_touchdown_timing_v193 import wait_grade,stable_other
from training_public.terrain_ssqp_flat_v115 import STAGE

def unpack(p):return json.loads(lzma.decompress(p.read_bytes()))

def audit_one(p,r):
    ar=np.load(p/r["all_leg_trace_file"]);steps=ar["steps"];idx={int(k):i for i,k in enumerate(steps)}
    arr=ar["raw_aabb"];effective=np.where(arr[...,1]>0,arr[...,1],arr[...,0]);loads=ar["loads"];feet=ar["feet"]
    assert np.all(np.diff(steps)>0) and len(steps)==r["all_leg_trace_meta"]["stored_samples"]
    assert r["all_leg_trace_meta"]["total_samples"]==r["steps"] and int(ar["query_count"])==20*r["steps"]
    cx,cy,hx,hy,h=r["contract"]["strip"];bc=np.array([cx,cy,h/2]);bs=np.array([hx,hy,h/2]);x1=cx+hx
    max_error=0.;proof_count=bad=0;by_name={n:[] for n in LEGS}
    for row in r["prospective_proof"]:
        step=row["step"];j=LEGS.index(row["leg"]);assert row["stage"]==(step-1)//12
        if step in idx:
            k=idx[step]
            assert np.array_equal(feet[k,j],row["center"]) and np.array_equal(loads[k,j],[row["ground_N"],row["top_N"],row["side_N"]])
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
        used=bool(stage==b+6 and g["actual_release"] is not None)
        if g["actual_release"] is not None:
            assert g["support"] and g["certified_clearance"] and g["clearance"]
            assert g["stage"] in (b+4,b+5,b+6)
            if used:
                assert g["dwell_reserved"] and g["dwell_approved"] and g["dwell_stable"]
                assert g["crossing"]==["FR_foot"]
        decisions.append(dict(boundary=b,stage=stage,crossing=g["crossing"],actual_support=g["support"],clearance=g["certified_clearance"],
            actual_release=g["actual_release"],streak=actual_streak,edge=g["edge_exact_min"],nf=g["cert_nf"],side=g["side_loaded"],used_dwell=used,
            crossing_foot_center_m={n:feet[ix[-1],LEGS.index(n)].tolist() for n in g["crossing"]},
            crossing_ground_N={n:float(loads[ix[-1],LEGS.index(n),0]) for n in g["crossing"]},
            crossing_vz_mps={n:float((feet[ix[-1],LEGS.index(n),2]-feet[ix[-2],LEGS.index(n),2])/.002) for n in g["crossing"]},
            actual_end_ground_loads_N=loads[ix[-1],:,0].tolist(),actual_end_top_loads_N=loads[ix[-1],:,1].tolist(),
            crossing_load_samples={n:int(sum(loads[k,LEGS.index(n),0]>1. for k in ix)) for n in g["crossing"]}))
    dw=r.get("dwell_events",[]);dwn=r.get("dwell_native",[])
    reserve=[x for x in dw if x["kind"]=="reserve"];wait=[x for x in dw if x["kind"]=="wait"];released=[x for x in dw if x["kind"]=="release"]
    for g in reserve:
        b=g["boundary"];assert g["stage"]<b and g["scheduled_deadline"]==b+6
        prior=next(x for x in decisions if x["boundary"]==b-10)
        assert prior["actual_release"]==g["preceding_actual_release"] and prior["crossing"]==["FL_foot"] and prior["actual_release"]<=g["stage"]
    for g in wait:
        b=g["boundary"];assert g["stage"]==b+5 and g["grade"]["admitted"]
        assert any(x["boundary"]==b for x in reserve)
        old=next(x for x in r["overlap_receipts"] if x["boundary"]==b and x["stage"]==b+5)
        history=[]
        for step in range((b-4)*12+1,(b+5)*12+1):
            k=idx[step]
            history.append(dict(step=step,fr_center=feet[k,1].tolist(),ground=loads[k,:,0].tolist(),top=loads[k,:,1].tolist(),side=loads[k,:,2].tolist()))
        grade=wait_grade(history,old["certified_clearance"],old["streak"][2],x1,r["contract"]["erosion_m"])
        assert grade==g["grade"] and not old["support"]
    for a in dwn:
        k=idx[a["step"]]
        assert np.array_equal(feet[k,1],a["fr_center"]) and np.array_equal(loads[k],np.stack((a["ground"],a["top"],a["side"]),axis=-1))
        assert a["stable_other"]==stable_other(a["ground"],a["top"],a["side"])
    for g in released:
        match=next(x for x in decisions if x["boundary"]==g["boundary"])
        assert match["actual_release"]==g["stage"] and match["used_dwell"]==g["used_dwell"]
        if g["used_dwell"]:
            tail=[x for x in dwn if x["stage"]==g["boundary"]+5]
            assert len(tail)==12 and all(x["stable_other"] for x in tail)
            assert [x["step"] for x in tail]==list(range((g["boundary"]+5)*12+1,(g["boundary"]+6)*12+1))
            assert match["streak"]["FR_foot"]>=3
    assert all(r["contract"][k]==v for k,v in {"native_budget":3360,"effort":23.5,"velocity":30.}.items())
    receipt_error=0.;clip_error=0.
    for a in r["entry_tracking"]:
        req=np.asarray(a["feedforward"])+np.asarray(a["pd_position"])+np.asarray(a["pd_velocity"])
        receipt_error=max(receipt_error,float(np.max(np.abs(req-a["requested"]))))
        clip_error=max(clip_error,float(np.max(np.abs(np.clip(req,a["physical_lo"],a["physical_hi"])-a["applied"]))))
    assert max(receipt_error,clip_error)<1e-8
    fr=next((x for x in decisions if x["crossing"]==["FR_foot"]),None)
    actual_end=r["rows"][-1]
    return dict(seed=r["seed"],pose=r["pose"],domain=r["domain"],variant=r["variant"],shape=r["shape"],
      qualified=r["qualified"],numeric_valid=r["numeric_valid"],steps=r["steps"],status=r["status"],
      peak_nonfoot_N=r["peak_nonfoot_N"],peak_applied_Nm=r["peak_applied_Nm"],side_steps=r["side_steps"],settled=r["settled"],rear_final=r["rear_final"],
      flags=r["nonconverged"],solves=r["known_convergence"],decisions=decisions,fr=fr,root_x_last=actual_end["x"],rear_x_last=actual_end["body_lo"][0],
      rawsha=str(ar["original_raw_sha"]),query_count=int(ar["query_count"]),
      actual_proof_queries=proof_count,actual_proof_queries_full=4*r["proof_rows_full"],invalid_proofs=bad,max_recompute_err_m=max_error,
      contact_clone_forwards=r["contact_resolved"]["forward_calls"],contact_clone_distance_queries=r["contact_resolved"]["distance_calls"],
      reserve=reserve,wait=wait,released=released,dwell_samples=len(dwn),stable_dwell_samples=sum(x["stable_other"] for x in dwn),
      mpc_seconds=[a["seconds"] for a in r["solves"]],receipt_count=len(r["entry_tracking"]),
      max_decomp_error=receipt_error,max_clip_error=clip_error,contract=r["contract"])

def p95(x):return float(np.percentile(x,95)) if x else None

def summarize(rows):
    a={}
    for mode in ("endpoint","planned_dwell"):
        group=[r for r in rows if r["variant"]==mode]
        decisions=[x for r in group for x in r["decisions"]];fr=[x for x in decisions if x["crossing"]==["FR_foot"]]
        m=[x for r in group for x in r["mpc_seconds"]]
        a[mode]=dict(n=len(group),strict=sum(r["qualified"] for r in group),numeric_valid=sum(r["numeric_valid"] for r in group),
            status=dict(Counter(r["status"] for r in group)),steps=sum(r["steps"] for r in group),settled=sum(r["settled"] for r in group),rear_final=sum(r["rear_final"] for r in group),
            peak_nonfoot_N=max(r["peak_nonfoot_N"] for r in group),peak_applied_Nm=max(r["peak_applied_Nm"] for r in group),
            side_steps=np.sum([r["side_steps"] for r in group],axis=0).tolist(),flags=sum(r["flags"] for r in group),solves=sum(r["solves"] for r in group),
            actual_release_by_leg={n:sum(x["actual_release"] is not None for x in decisions if n in x["crossing"]) for n in LEGS},
            support_by_leg={n:sum(x["actual_support"] for x in decisions if n in x["crossing"]) for n in LEGS},
            clearance_by_leg={n:sum(x["clearance"] for x in decisions if n in x["crossing"]) for n in LEGS},
            fr_streaks=[x["streak"]["FR_foot"] for x in fr],fr_edge_min_m=min((x["edge"]["FR_foot"] for x in fr),default=None),
            actual_all_four=sum(len(r["decisions"])==4 and all(a["actual_release"] is not None and a["actual_support"] and a["clearance"] for a in r["decisions"]) for r in group),
            reserve=sum(len(r["reserve"]) for r in group),wait=sum(len(r["wait"]) for r in group),
            used_dwell_releases=sum(sum(x["used_dwell"] for x in r["released"]) for r in group),
            native_dwell_samples=sum(r["dwell_samples"] for r in group),stable_dwell_samples=sum(r["stable_dwell_samples"] for r in group),
            root_x_median=float(np.median([r["root_x_last"] for r in group])),rear_x_median=float(np.median([r["rear_x_last"] for r in group])),
            mpc_p95_seconds=p95(m),mpc_overrun=sum(x>STAGE for x in m),
            actual_proof_queries=sum(r["actual_proof_queries"] for r in group),actual_proof_queries_full=sum(r["actual_proof_queries_full"] for r in group),
            ordinary_queries=sum(r["query_count"] for r in group))
    pairs=[]
    for seed,pose in sorted(set((r["seed"],r["pose"]) for r in rows)):
        old,new=[next(r for r in rows if r["seed"]==seed and r["pose"]==pose and r["variant"]==m) for m in ("endpoint","planned_dwell")]
        assert old["contract"]==new["contract"]
        pairs.append(dict(seed=seed,pose=pose,domain=old["domain"],old_strict=old["qualified"],new_strict=new["qualified"],
            old_fr_release=bool(old["fr"] and old["fr"]["actual_release"] is not None),new_fr_release=bool(new["fr"] and new["fr"]["actual_release"] is not None),
            old_side=old["side_steps"],new_side=new["side_steps"],old_nonfoot_N=old["peak_nonfoot_N"],new_nonfoot_N=new["peak_nonfoot_N"],
            root_x_delta=new["root_x_last"]-old["root_x_last"],rear_x_delta=new["rear_x_last"]-old["rear_x_last"],rawsha_equal=old["rawsha"]==new["rawsha"]))
    return dict(attempts=len(rows),native_steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in rows),
       total_proof_queries=sum(r["actual_proof_queries"] for r in rows),total_full_proof_queries=sum(r["actual_proof_queries_full"] for r in rows),
       contact_clone_forwards=sum(r["contact_clone_forwards"] for r in rows),contact_clone_distance_queries=sum(r["contact_clone_distance_queries"] for r in rows),
       max_proof_recompute_error_m=max(r["max_recompute_err_m"] for r in rows),variants=a,paired=pairs,rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("dirs",type=Path,nargs="+");a=p.parse_args()
    for d in a.dirs:
        rows=[audit_one(d,unpack(f)) for f in sorted(d.glob("*.json.xz"))]
        summary=summarize(rows)
        (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
        print(d,json.dumps({k:v for k,v in summary.items() if k!="rows"},indent=2),flush=True)
if __name__=="__main__":main()
