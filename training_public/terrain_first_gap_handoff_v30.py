# SPDX-License-Identifier: Apache-2.0
"""Validation-motivated continuation ablation, frozen before test results.
Use exact v30 first_reacquire prefix with unchanged v21 baseline second/goal
instead of v27 lower guard; no additional learned policy or reset. The
validation comparison motivates this arm; independent test is the evidence.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_first_gap_v30 as r
from training_public import terrain_goal_course_v21 as v
from training_public import terrain_supported_continuation_v14 as p
ARM='reacquire_baseline_handoff'
def worker(task,callback=None):
    cache,ref,seed,domain,_=task;old=p.prefix;holder=[]
    def first(e):holder.append(e);return r.prefix(e,True)
    p.prefix=first
    try:z=v.worker((cache,ref,seed,domain,'baseline'))
    finally:p.prefix=old
    z['arm']=ARM;z['first_feedback']=holder[0].first_v30_diag;return z

def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s,by in r.SEEDS.items():
            z=list(pool.map(worker,[(cache,ref,n,d,ARM) for d,ss in by.items() for n in ss]));(out/f'{s}_{ARM}.json.xz').write_bytes(lzma.compress(json.dumps(z,separators=(',',':')).encode(),preset=6));print(s,r.stats(z)['all'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');a.add_argument('--workers',type=int,default=2);b=a.parse_args();cache=ensure_assets(b.cache);run(cache,fetch_reference(cache/'rough_reference_v04'),b.out,b.workers)
