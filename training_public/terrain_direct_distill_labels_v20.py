# SPDX-License-Identifier: Apache-2.0
"""Regenerate exact native BC labels and hash-match original training receipts."""
import argparse,gzip,json,hashlib
from pathlib import Path
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_direct_distill_v20 as d
def run(cache,path,report,out):
    torch.set_num_threads(1);old=json.load(gzip.open(report,'rt'))['BC'];out.mkdir(parents=True,exist_ok=True)
    rows,labels=d.evaluate(cache,path,d.SEEDS['bc'],0,None,teach=True,collect=True,trace=False)
    assert rows==old['teacher'] and len(labels)==old['labels']
    index={}
    for j in range(0,len(d.SEEDS['bc']),5):
        seeds=d.SEEDS['bc'][j:j+5];r=[q for q in labels if q[0] in seeds];s=np.asarray([q[0] for q in r]);x=np.asarray([q[1] for q in r],np.float32);y=np.asarray([q[2] for q in r],np.float32)
        for k in seeds:assert hashlib.sha256(x[s==k].tobytes()+y[s==k].tobytes()).hexdigest()==old['per_seed_hashes'][str(k)]
        p=out/f'terrain_direct_distill_labels_v20_{j//5}.npz';np.savez_compressed(p,seed=s,x=x,action=y);b=p.read_bytes();assert len(b)<900000
        index[p.name]=dict(rows=len(s),seeds=seeds,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
    (out/'terrain_direct_distill_labels_index_v20.json').write_text(json.dumps(index,indent=2))
    print('Exact regenerated labels',len(labels),index,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.receipt,a.output)
