# SPDX-License-Identifier: Apache-2.0
"""v191 development revision and v192 locked independent qualification."""
import argparse,hashlib,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from training_public.rescue_mission_ood_v190 import native,summarize
from training_public.rescue_fixture_ood_v190 import case,OOD_DIAG,OOD_TEST,NOMINAL_TEST
from training_public.rescue_active_v191 import BUDGET_REVISION
from training_public.rescue_active_v185 import ACTIVE
from training_public.rescue_task_v182 import CONF,GATE_SHA
from training_public.nav_frontier_diagnose_v175 import read,save
from benchmark.fetch_assets import ensure_assets


def locks(reference):
    root=Path(__file__).resolve().parent
    return dict(source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in (
        "rescue_fixture_ood_v190.py","rescue_mission_ood_v190.py","rescue_mission_budget_v192.py","rescue_active_v191.py",
        "rescue_active_qualified_v186.py","rescue_active_v185.py","rescue_task_v182.py","rescue_session_v181.py")},
        v190_lock_sha256=hashlib.sha256((reference/"lock.json").read_bytes()).hexdigest(),
        v190_diagnosis_sha256=hashlib.sha256((reference/"diagnosis_rows.json.gz").read_bytes()).hexdigest(),
        development=list(OOD_DIAG),independent_ood=list(OOD_TEST),independent_nominal=list(NOMINAL_TEST),
        ood_cases=[case(s,"ood_test") for s in OOD_TEST],nominal_cases=[case(s,"nominal_retention") for s in NOMINAL_TEST],
        change=BUDGET_REVISION,base_active_config=ACTIVE,mission_config=CONF,frozen_gate_sha256=GATE_SHA,
        comparator="unchanged v186 B",development_reference="reuse frozen v190 diagnosis rows only; rerun candidate",
        note="One pretest revision; no holdout tuning or detector threshold change")


def summary_rows(rows,baseline,candidate):
    q=summarize(rows,baseline,candidate)
    q["candidate_deferred_renders"]=sum(e["event"]["kind"]=="budget_render_deferred" for r in rows if r["mode"]==candidate for e in r["transitions"])
    q["candidate_final_expiry_handoffs"]=sum(e["event"]["kind"]=="budget_final_expiry_handoff" for r in rows if r["mode"]==candidate for e in r["transitions"])
    for p in q["pairs"]:
        r=next(r for r in rows if r["group"]==p["group"] and r["seed"]==p["seed"] and r["mode"]==candidate)
        p["deferred_renders"]=sum(e["event"]["kind"]=="budget_render_deferred" for e in r["transitions"])
        p["final_expiry_handoff"]=any(e["event"]["kind"]=="budget_final_expiry_handoff" for e in r["transitions"])
    return q


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True);p.add_argument("--split",choices=("development","test"),required=True)
    p.add_argument("--workers",type=int,default=3);a=p.parse_args();cache=ensure_assets(a.cache);a.out.mkdir(exist_ok=True,parents=True)
    lock=a.out/"lock.json";expected=json.loads(json.dumps(locks(a.reference)))
    if lock.exists():
        if json.loads(lock.read_text())!=expected:raise ValueError("candidate lock mismatch")
    elif a.split=="development":
        lock.write_text(json.dumps(expected,indent=2)+"\n")
    else:raise FileNotFoundError("development candidate must be locked before test")
    jobs=[(str(cache.resolve()),s,"candidate",str(a.out.resolve()),"ood_diagnosis") for s in OOD_DIAG] if a.split=="development" else [
        (str(cache.resolve()),s,m,str(a.out.resolve()),group) for group,seeds in (("ood_test",OOD_TEST),("nominal_retention",NOMINAL_TEST))
        for s in seeds for m in ("frozen","candidate")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(native,jobs))
    save(a.out/f"{a.split}_rows.json.gz",rows)
    ref=[r for r in read(a.reference/"diagnosis_rows.json.gz") if r["mode"]=="frozen"] if a.split=="development" else []
    if a.split=="development":
        q=summary_rows(ref+rows,"frozen","candidate")
    else:
        q={g:summary_rows([r for r in rows if r["group"]==g],"frozen","candidate") for g in ("ood_test","nominal_retention")}
    q["primary_new_attempts"]=len(rows);q["reused_development_frozen"]=len(ref)
    (a.out/f"{a.split}_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for r in rows:(a.out/f"partial_{r['group']}_{r['seed']}_{r['mode']}.json.gz").unlink()
    print(json.dumps(q,indent=2),flush=True)

if __name__=="__main__":main()
