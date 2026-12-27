# SPDX-License-Identifier: Apache-2.0
"""Descriptive posthoc stratification of exact native short impulse pairs.
No thresholds selected for control, no new physical steps, no causal claim
about slip or load as conditioning factors (not randomized).
"""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from training_public import terrain_counterfactual_v106 as t

def read(root,stage):
    return [r for p in sorted(root.glob(f'{stage}_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))]

def audit(rows):
    f=t.o.F;ss=[(r['seed'],r['domain'],s) for r in rows for s in r['entry']['snapshots'] if t.response(s) is not None]
    def summarize(group):
        if not group:return dict(n=0)
        data=[];gains=[];asym=[];actual=[]
        for seed,domain,s in group:
            z=s['start']['z'];a,n,p,_=s['branches']
            yy=lambda b,k:b['trace'][k]['z'][f['y']]
            d=np.array([yy(p,k)-yy(n,k) for k in range(t.H)])
            # central finite difference measured under two signed pulses;
            # a symmetric ideal tracking response would integrate 2*duty*delta.
            # The scale below is a finite-horizon reference, not a gain model.
            data.append(d);gains.append(t.response(s)['terminal_margin_gain_m'])
            asym.append([yy(p,t.H-1)-yy(a,t.H-1),yy(a,t.H-1)-yy(n,t.H-1)])
            commands=np.array([p['trace'][k]['command'] for k in range(t.PULSE_TICKS)])-np.array([n['trace'][k]['command'] for k in range(t.PULSE_TICKS)])
            actual.append(float(np.sum((t.rot(z[f['yaw']])@commands[:,:2].T)[1])*.02))
        a=np.asarray(data);m=np.asarray(gains);imp=np.asarray(actual)
        return dict(n=len(group),scenes=len(set(x[0] for x in group)),median_y_delta_m=np.median(a,axis=0).tolist(),terminal_y_q10_q50_q90_m=np.quantile(a[:,-1],[.1,.5,.9]).tolist(),median_margin_gain_m=float(np.median(m)),median_positive_negative_y_deviation_m=np.median(asym,axis=0).tolist(),median_command_integral_m=float(np.median(imp)),median_displacement_ratio=float(np.median(a[:,-1]/imp)))
    return dict(all=summarize(ss),loaded_le2=summarize([x for x in ss if x[2]['start']['z'][f['loaded']]<=2]),loaded_ge3=summarize([x for x in ss if x[2]['start']['z'][f['loaded']]>=3]),slip_low=summarize([x for x in ss if x[2]['start']['z'][f['slip']]<.2]),slip_high=summarize([x for x in ss if x[2]['start']['z'][f['slip']]>=.2]),domains={d:summarize([x for x in ss if x[1]==d]) for d in t.t.DOMAINS})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();t.o.write(a.out/'v108_response_audit.json',{s:audit(read(a.out,s)) for s in ('v106','v107','v108')})
