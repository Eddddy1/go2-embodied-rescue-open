# SPDX-License-Identifier: Apache-2.0
"""Offline validation-only threshold calibration; never a live controller."""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from training_public import terrain_overlap_v103 as t

def rows(root,stage):
    return [r for p in sorted(root.glob(f'{stage}_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))]
def scores(rows,model):
    s=t.samples(rows);m=np.asarray([[z[t.F['outer']],z[t.F['inner']]] for _,_,z,_ in s])
    true=np.min(m+np.asarray([y for *_,y in s]),axis=1)<t.C['risk_threshold']
    predicted=np.min(m+np.asarray([t.persist(z) if model is None else t.predict(z,model) for _,_,z,_ in s]),axis=1)
    return s,true,predicted
def calibrate(validation,model):
    _,risk,p=scores(validation,model);_,_,base=scores(validation,None)
    k=int(np.sum(risk&(base<t.C['risk_threshold'])))
    # Smallest threshold with at least the persistence true-positive count.
    # The validation threshold is numerically fixed before test inspection.
    threshold=t.C['risk_threshold'] if not k else max(t.C['risk_threshold'],float(np.nextafter(np.sort(p[risk])[k-1],np.inf)))
    return dict(threshold_m=threshold,validation_target_tp=k)
def lock_matches(a,b):
    # A saved calibration boundary can differ by one ULP across BLAS/CPU
    # runners. Keep the stored threshold and exact label count; tolerate
    # only 1e-12 m of floating arithmetic, not a physical safety relaxation.
    return a['validation_target_tp']==b['validation_target_tp'] and abs(a['threshold_m']-b['threshold_m'])<=1e-12

def report(rows,model,threshold):
    s,risk,p=scores(rows,model);_,_,b=scores(rows,None)
    result={}
    for domain in ('all',*t.t.DOMAINS):
        ix=np.asarray([domain=='all' or x[1]==domain for x in s]);y=risk[ix]
        def count(pred):
            a=pred[ix];return dict(tp=int(np.sum(a&y)),fp=int(np.sum(a&~y)),fn=int(np.sum(~a&y)),tn=int(np.sum(~a&~y)),positive=int(y.sum()),samples=int(ix.sum()))
        result[domain]={'persistence':count(b<t.C['risk_threshold']),'state_uncalibrated':count(p<t.C['risk_threshold']),'state_calibrated':count((p<threshold)|np.isclose(p,threshold,rtol=0.,atol=1e-12))}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--lock-only',action='store_true');a=p.parse_args();root=a.out
    val=rows(root,'v104');state=json.loads((root/'predictors.json').read_text())['state']
    lock=root/'calibration_lock.json'
    if a.lock_only:
        assert not lock.exists();cal=calibrate(val,state);t.write(lock,cal)
    else:
        cal=json.loads(lock.read_text());assert lock_matches(cal,calibrate(val,state))
        t.write(root/'v105_calibration.json',dict(lock=cal,validation=report(val,state,cal['threshold_m']),test=report(rows(root,'v105'),state,cal['threshold_m']),scope='Offline risk screening only. No intervention. Correlated frames, not independent safety trials.'))
