# SPDX-License-Identifier: Apache-2.0
"""Independent v36 native full route of frozen v35 profile selector.
Predeclared before main v36 validation/test outcomes; exact v35 model SHA,
unchanged v27 lower second/goal continuation, same low-friction-heavy seed
cohorts and actual physics guards. Exploratory, no default promotion.
"""
import argparse,json,lzma,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_low_friction_reserve_v36 as r
from training_public import terrain_slip_selector_v35 as s
from training_public import terrain_terminal_capture_v33 as v33
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_corridor_route_v27 as v27
ARM='learned_v35_lower';WEIGHT=ROOT/'models/terrain_slip_selector_v35.npz';FROZEN_SHA='75e9aebc6078f626f804fe1046cc4be553bc3cfa57321016c558e3c756756074'
def worker(task):
    cache,ref,seed,domain,arm=task;assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==FROZEN_SHA;actor=s.load_actor(WEIGHT);base=s.v32.load_actor(s.BASE_WEIGHT);old=v14.prefix;holder=[]
    def p(e):holder.append(e);return v33.observed_prefix(e,lambda q:s.first_prefix(q,actor,base))
    v14.prefix=p
    try:z=v27.candidate((cache,ref,seed,domain,'lower_guard'))
    finally:v14.prefix=old
    e=holder[0];diag=e.v35_diag.copy();samples=diag.pop('samples');diag['sample_count']=len(samples);diag['samples_sha256']=hashlib.sha256(json.dumps(samples,separators=(',',':')).encode()).hexdigest();z['arm']=ARM;z['first_measure']=e.v33_measure;z['first_feedback']=e.first_v30_diag;z['slip_profile']=diag;z['reserve_controller']=None;return z

def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,by in r.SEEDS.items():
            rr=list(pool.map(worker,[(cache,ref,n,d,ARM) for d,ss in by.items() for n in ss]));(out/f'{split}_{ARM}.json.xz').write_bytes(lzma.compress(json.dumps(rr,separators=(',',':')).encode(),preset=6));print(split,r.metrics(rr)['all'],'low_friction',r.metrics(rr)['low_friction'],flush=True)
    (out/'v35_model_sha.json').write_text(json.dumps({'arm':ARM,'checkpoint_sha256':FROZEN_SHA,'scope':'fixed v35 checkpoint, no weight or selection change based on v36 heldout'},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=2);a=p.parse_args();c=ensure_assets(a.cache);run(c,fetch_reference(c/'rough_reference_v04'),a.out,a.workers)
