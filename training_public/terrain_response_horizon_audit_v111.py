# SPDX-License-Identifier: Apache-2.0
"""Posthoc descriptive response scale relative to natural baseline drift.
Only complete matched branch endpoints; no fitted policy or new dynamics."""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from training_public import terrain_response_horizon_v109 as t

def audit(rows):
    out={}
    for surf in ('flat','obstacle'):
        rr=[r for r in rows if r['surface']==surf and r['arm']=='frozen']
        for h in t.DUR:
            samples=[]
            for r in rr:
                for s in r['entry']['snapshots']:
                    q=t.triplet(s,h)
                    if q is None:continue
                    a,n,p,_=s['branches'];y=lambda b:b['trace'][h-1][t.I['y']]
                    base=y(a)-s['start'][t.F['y']]
                    side=int(s['start'][t.F['outer']]>s['start'][t.F['inner']]);chosen=n if side else p
                    inward=(-1 if side else 1)*(y(chosen)-y(a))
                    samples.append((r['seed'],base,inward,q['margin_gain'],q['y_delta'],q['integral']))
            if not samples:continue
            arr=np.array([s[1:] for s in samples])
            out[f'{surf}/{h}']=dict(n=len(samples),scenes=len({s[0] for s in samples}),median_abs_baseline_drift_m=float(np.median(abs(arr[:,0]))),median_one_sided_inward_displacement_m=float(np.median(arr[:,1])),median_margin_gain_m=float(np.median(arr[:,2])),one_sided_effect_larger_than_abs_baseline_drift=int(np.sum(arr[:,1]>abs(arr[:,0]))),median_signed_differential_m=float(np.median(arr[:,3])),median_command_integral_m=float(np.median(arr[:,4])))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out={}
    for stage in ('v109','v110','v111'):
        rows=[v for p in sorted(a.out.glob(stage+'_*.json.xz')) for v in json.loads(lzma.decompress(p.read_bytes()))];out[stage]=audit(rows)
    t.o.write(a.out/'v111_drift_audit.json',out)
