# SPDX-License-Identifier: Apache-2.0
"""Normal-origin endpoint, prior, coordinated A and late-risk B trials."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
from training_public.terrain_higher_fixture_v147 import fixture,NINE
from training_public.terrain_time_alignment_trial_v160 import FIVE
from training_public.terrain_ssqp_common_v118 import DOMAINS
from training_public.terrain_event_dwell_v194 import DwellPlan
from training_public.terrain_coordinated_dwell_v200 import CoordinatedPlan,LateRiskPlan
import training_public.terrain_ssqp_strip_v127 as strip
import training_public.terrain_event_transfer_v140 as event
SPLITS={"design":20000,"late_design":20000,"test":20100,"parity":20150}

def worker(t):
    up,cache,split,domain,seed,pose,variant,out,shape=t
    spec=NINE if shape=="nine" else FIVE
    opt=dict(exit_x=1.332 if shape=="nine" else 1.342,record_all_geometry=True,record_support=True,record_geom=False,
      capture_end_state=True,record_entry_tracking=True,tracking_end_stage=250,contact_resolve=True,record_prospective_certificate=True,
      event_transfer="sweep_certified_resolved",planner_limit_mode="native",record_torque_components=True,time_alignment_mode="endpoint")
    if shape=="nine":opt.update(entry_x=.708,entry_region=True)
    original=event.EventTransferPlan;instances=[]
    def factory(*args,**kw):
        typ={"prior_dwell":DwellPlan,"coordinated":CoordinatedPlan,"late_risk":LateRiskPlan}[variant]
        p=typ(*args,**kw);instances.append(p);return p
    with fixture(spec):
        try:
            if variant!="endpoint":event.EventTransferPlan=factory
            r=strip.run_one((up,cache,split,domain,seed,pose,"oracle_region",opt))
        finally:event.EventTransferPlan=original
    if variant=="prior_dwell":
        assert len(instances)==1;r["dwell_events"]=instances[0].dwell_events;r["dwell_native"]=instances[0].dwell_native
    elif variant in ("coordinated","late_risk"):
        assert len(instances)==1;r["coordinated_events"]=instances[0].coordinated_events
        r["coordinated_native"]=instances[0].coordinated_native;r["realized_waits"]=instances[0].realized_waits
    r["variant"]=variant;r["shape"]=shape
    cap=r.pop("all_leg_trace");z=cap["raw_aabb"];raw=z[...,0];b=z[...,1];dist=np.where(b>0,b,raw)
    idx=cap["foot_idx"];mask=dist.copy()
    for j in range(4):mask[:,j,idx[j]]=np.inf
    mi=mask.argmin(axis=2);n=len(z)
    boundaries=sorted({e["boundary"] for e in r.get("overlap_receipts",[]) if e["crossing"]})
    steps=np.asarray(cap["steps"]);stage=(steps-1)//12;selected=np.zeros(n,dtype=bool)
    for bound in boundaries:selected|=(stage>=bound-7)&(stage<=bound+6)
    ix=np.flatnonzero(selected);wit=np.empty((len(ix),4,2,2),np.float64)
    for j in range(4):
        wit[:,j,0]=z[ix,j,mi[ix,j]];wit[:,j,1]=z[ix,j,idx[j]]
    stem=f"{split}_{seed}_{pose}_{variant}"
    np.savez_compressed(out/(stem+".npz"),raw_aabb=wit,foot_idx=np.ones(4,np.int32),nonfoot_geom_idx=mi[ix].astype(np.int8),
      full_original_foot_idx=idx,query_count=np.asarray(dist.size,np.int64),native_zero_count=np.asarray(np.sum((raw==0)&(b>0)),np.int64),
      original_raw_sha=np.asarray(sha256(z.tobytes()).hexdigest()),loads=cap["loads"][ix],feet=cap["feet"][ix],steps=steps[ix])
    r["all_leg_trace_file"]=stem+".npz";r["all_leg_trace_meta"]={k:cap[k] for k in ("labels","plans")}
    r["all_leg_trace_meta"].update(stored_windows=boundaries,total_samples=n,stored_samples=len(ix),
      full_load_sha=sha256(cap["loads"].tobytes()).hexdigest(),full_feet_sha=sha256(cap["feet"].tobytes()).hexdigest())
    last_decision={e["boundary"]:e["stage"] for e in r["overlap_receipts"] if e["actual_release"] is not None or e["rejected"]}
    proof=cap["prospective_proof"];r["proof_rows_full"]=len(proof)
    r["prospective_proof"]=[a for a in proof if any(b-4<=a["stage"]<last_decision.get(b,b+10) for b in boundaries)]
    r["proof_rows"]=len(r["prospective_proof"]);r["proof_scope"]="all gate-window primitive receipts, redundant postdecision omitted"
    r["entry_tracking"]=[a for a in r["entry_tracking"] if any(b-4<=a["stage"]<=b+6 for b in boundaries)]
    r["entry_tracking_scope"]="recorded transfer windows only; full primary guard"
    return r
def main():
    p=argparse.ArgumentParser()
    for n in ("upstream","cache","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--split",choices=SPLITS,required=True);p.add_argument("--workers",type=int,default=3)
    p.add_argument("--candidate",choices=("coordinated","late_risk"),default="late_risk")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);first=SPLITS[a.split];shape="five" if a.split=="parity" else "nine"
    groups=[(d,first+i*10) for i,d in enumerate(DOMAINS)];poses=("mpc_nominal",) if a.split in ("design","late_design") else ("mpc_nominal","reference_default")
    arms=("endpoint","prior_dwell","coordinated") if a.split=="design" else ("late_risk",) if a.split=="late_design" else ("prior_dwell",a.candidate)
    # late_design uses same exact prior dev seed, pose and split label; path
    # distinct so not falsely counted as a new matched independent cohort.
    tasks=[(a.upstream.resolve(),a.cache.resolve(),"design" if a.split=="late_design" else a.split,d,seed,pose,v,a.out.resolve(),shape)
      for d,seed in groups for pose in poses for v in arms]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            e=[(x["boundary"],x["crossing"],x["actual_release"],x["support"],x["clearance"]) for x in r["overlap_receipts"] if x["actual_release"] is not None or x["rejected"]]
            print(r["seed"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],r["peak_nonfoot_N"],r["side_steps"],"events",e,
                "waits",r.get("realized_waits"),"coord",[(x["kind"],x["boundary"],x["stage"],x.get("missing",x.get("grade",{}).get("missing"))) for x in r.get("coordinated_events",[])],flush=True)
            (a.out/r["all_leg_trace_file"].replace(".npz",".json.xz")).write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
