# SPDX-License-Identifier: Apache-2.0
"""Independent native full-course continuation check of frozen v32 selector.
Predeclared extra arm before v33 test results: use only v32's learned scalar
in the actual first prefix, frozen v27 lower second/goal. No new training or
world-model control; same independent seed and physical guard contract.
"""
import argparse,hashlib,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_terminal_capture_v33 as r
from training_public import terrain_success_selector_v32 as s
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_corridor_route_v27 as v27
ARM='learned_v32_lower'
WEIGHT=ROOT/'models/terrain_success_selector_v32.npz'
def worker(task):
    cache,ref,seed,domain,arm=task;actor=s.load_actor(WEIGHT);old=v14.prefix;holder=[]
    def p(e):
        holder.append(e);return r.observed_prefix(e,lambda q:s.first_prefix(q,actor))
    v14.prefix=p
    try:z=v27.candidate((cache,ref,seed,domain,'lower_guard'))
    finally:v14.prefix=old
    z['arm']=ARM;z['first_measure']=holder[0].v33_measure;z['first_feedback']=holder[0].first_v30_diag;z['capture_controller']=None;return z

def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,by in r.SEEDS.items():
            rr=list(pool.map(worker,[(cache,ref,n,d,ARM) for d,ss in by.items() for n in ss]));(out/f'{split}_{ARM}.json.xz').write_bytes(lzma.compress(json.dumps(rr,separators=(',',':')).encode(),preset=6));print(split,r.metrics(rr)['all'],flush=True)
    (out/'model_sha.json').write_text(json.dumps({'arm':ARM,'checkpoint_sha256':hashlib.sha256(WEIGHT.read_bytes()).hexdigest(),'note':'no weights changed, no model selection by v33 heldout'},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=2);a=p.parse_args();c=ensure_assets(a.cache);run(c,fetch_reference(c/'rough_reference_v04'),a.out,a.workers)
