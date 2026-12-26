# SPDX-License-Identifier: Apache-2.0
"""Same-recovery paired 45D versus 235D gait handoff; disjoint fresh seeds."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import policy_session
from training_public.rough_reference_v04 import fetch_reference,verify_graph
from training_public.terrain_getup_student_v06 import load as load_student
from training_public.terrain_recovery_handoff_v06 import trial,C

SEEDS=list(range(60920,60928))
def run(out,cache,student,ref):
    torch.set_num_threads(1);cache=ensure_assets(cache)
    actor=load_student(student);path=fetch_reference(ref);verify_graph(path)
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    policy=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
    arms={}
    for gait,p in (("frozen",policy_session(cache)),("terrain",policy)):
        rows=[trial(cache,p,cond,seed,actor,gait=gait) for cond in C["conditions"] for seed in SEEDS]
        metrics={k:{"recovery":sum(r["recovery"]["success"] for r in rows if filt(r)),"handoff_success":sum(r["handoff_success"] for r in rows if filt(r)),"total":sum(filt(r) for r in rows)}
                  for k,filt in [("all",lambda r:True),("side_left",lambda r:r["condition"]=="side_left"),("side_right",lambda r:r["condition"]=="side_right"),("flat",lambda r:r["terrain"]=="open"),("strip",lambda r:r["terrain"]=="rubble")]}
        arms[gait]={"summary":metrics,"trials":rows};print(gait,metrics,flush=True)
    # Same student, same initial seed: recovery measurements must agree exactly.
    assert all(a["recovery"]==b["recovery"] for a,b in zip(arms["frozen"]["trials"],arms["terrain"]["trials"]))
    out.write_text(json.dumps({"scope":"simulation-only identical student recovery followed by paired 45D or 235D low-level forward gait; no reset; distinct new seeds","config":{**C,"seeds":SEEDS},"arms":arms,"recovery_receipt_parity":True},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--student-checkpoint",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.student_checkpoint,a.reference_cache)
