# SPDX-License-Identifier: Apache-2.0
"""Posthoc paired trace parity and stratified bootstrap contrast intervals.
Independent seed is the resampling unit, not route frames. Modified-course
effects are system-level diagnostic contrasts; no extra simulation."""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from training_public import terrain_geometry_factorial_v112 as t
PAIRS=(('original','strips_only'),('original','boxes_only'),('strips_only','flat'),('boxes_only','flat'))
def audit(rows):
    groups=t.groups(rows);parity={}
    for a,b in PAIRS:
        zz=[(r[a],r[b]) for r in groups.values()]
        match=lambda x,y:x['first_trace_sha256']==y['first_trace_sha256'] if 'first_trace_sha256' in x else x['first_trace']==y['first_trace']
        parity[f'{a}/{b}']=dict(n=len(zz),exact_first=sum(match(x,y) for x,y in zz),same_first_status=sum(x['first_status']==y['first_status'] for x,y in zz),valid_pairs=sum(x['numeric_valid'] and y['numeric_valid'] for x,y in zz))
    def intervals(metric):
        blocks=[]
        for dom in t.t.DOMAINS:
            arr=np.array([[int(r[a]['numeric_valid'] and (r[a]['first_status']=='SUCCESS' if metric=='first' else r[a]['success'])) for a in t.ARMS] for (_,d),r in groups.items() if d==dom],int)
            blocks.append(arr)
        rng=np.random.default_rng(114997)
        samples=np.asarray([np.concatenate([block[rng.integers(0,len(block),len(block))] for block in blocks]).mean(axis=0) for _ in range(2000)])
        values=dict(remove_strips_boxes_present=samples[:,2]-samples[:,0],remove_strips_boxes_absent=samples[:,3]-samples[:,1],remove_boxes_strips_present=samples[:,1]-samples[:,0],remove_boxes_strips_absent=samples[:,3]-samples[:,2],interaction=samples[:,0]-samples[:,1]-samples[:,2]+samples[:,3])
        return {k:np.quantile(v,[.025,.975]).tolist() for k,v in values.items()}
    return dict(trace_parity=parity,first_stratified_seed_bootstrap=intervals('first'),goal_stratified_seed_bootstrap=None if rows[0]['split']=='design' else intervals('goal'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out={}
    for stage in ('v112','v113','v114'):
        rows=[r for p in sorted(a.out.glob(stage+'_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))];out[stage]=audit(rows)
    t.c.o.write(a.out/'v114_matched_audit.json',out)
