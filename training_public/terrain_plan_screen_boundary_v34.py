# SPDX-License-Identifier: Apache-2.0
"""Separate dev-motivated near-boundary diagnostic, no change to primary.
Dev had one all-risk group and no mixed-risk groups. Increase sampling
density and pre-fix wider but bounded multi-joint plans before collecting
fresh seeds; no primary heldout labels used for design or selection.
"""
import argparse,json,lzma
from pathlib import Path
import numpy as np,mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_plan_screen_v34 as p
SEEDS={'nominal':[34700,34701],'low_friction':[34720,34721,34722,34723],'mass_high':[34740,34741]}
OFFSET=.12
class Dense(p.v28.w24.Recorder):
    def __init__(self,*a,**kw):super().__init__(*a,**kw);self.snaps=[]
    def domain_reset(self,seed,domain):
        s=super().domain_reset(seed,domain);self.snaps=[];return s
    def advance(self):
        k=len(self.actions)
        if self.ready and k>=16 and (k-16)%4==0:
            a=np.empty(mujoco.mj_stateSize(self.model,p.v25.STATE));mujoco.mj_getState(self.model,self.data,a,p.v25.STATE)
            self.snaps.append(dict(control=k,integration=a,reference_last=self.reference_last.copy(),last=self.last.copy(),cmd=self.cmd.copy(),x=float(self.data.qpos[0])))
        return super().advance()
def select(e):
    # At most one snapshot in each 2-D envelope margin stratum; prefer
    # actually outward-moving current states and low margin, no future label.
    bins=[(0.,.025),(.025,.05),(.05,.075),(.075,.10),(.10,.14)]
    selected=[[] for _ in bins]
    for s in e.snaps:
        k=s['control']
        if k<2 or not np.all(np.asarray(e.elapsed[k-2:k])==p.v28.DECIMATION) or not (.20<=s['x']<=1.92):continue
        p.v25.restore(e,s);f=p.v28.w24.features(e)
        if f[41]<.75 or f[2]<.22 or np.max(np.abs(f[39:41]))>.8:continue
        margin=.8-np.max(np.abs(f[39:41]))
        # y velocity toward nearer signed corridor edge as measured now
        outward=float(-f[20] if abs(f[39])>abs(f[40]) else f[20])
        for i,(l,h) in enumerate(bins):
            if l<=margin<h:selected[i].append((s,outward,margin))
    return sorted([min(x,key=lambda q:(-q[1],q[2],q[0]['control']))[0] for x in selected if x],key=lambda s:s['control'])
def plans(prev,lo,hi):
    prev=np.asarray(prev,np.float64);assert prev.shape==(2,12)
    last=prev[-1];slope=np.clip(last-prev[-2],-.035,.035)
    dt=np.minimum(np.arange(1,p.H+1)*.5,2.5)
    base=last+np.clip(dt[:,None]*slope[None],-.10,.10)
    ramp=np.minimum(np.arange(1,p.H+1)/2.,1.)
    result=[base.copy()]
    # Four fixed symmetric/paired action directions: all hips same sign,
    # front thighs in phase, rear thighs in phase, alternating hip sign.
    for ids,gains in (([0,3,6,9],[1,1,1,1]),([1,4],[1,1]),([7,10],[1,1]),([0,3,6,9],[1,-1,1,-1])):
        for sign in (-1,1):
            a=base.copy();a[:,ids]+=sign*OFFSET*ramp[:,None]*np.array(gains)[None];result.append(a)
    req=np.asarray(result);return req,np.clip(req,lo,hi)
def mixed_metrics(rows):
    mixed=[q for q in rows if any(q['safe']) and not all(q['safe'])]
    return p.aggregate(mixed)
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    old=(p.Recorder,p.select,p.plans,p.SEEDS)
    p.Recorder,p.select,p.plans,p.SEEDS=Dense,select,plans,{'boundary':SEEDS}
    try:courses,groups=p.collect(cache,ref,'boundary',workers)
    finally:p.Recorder,p.select,p.plans,p.SEEDS=old
    p.pack(groups,out/'boundary');(out/'boundary/courses.json.xz').write_bytes(lzma.compress(json.dumps(courses,separators=(',',':')).encode()))
    groups=p.unpack(out/'boundary');rows,timing=p.score(groups)
    (out/'boundary/ranks.json.xz').write_bytes(lzma.compress(json.dumps(rows,separators=(',',':')).encode()))
    summary={m:{'all':p.aggregate(q),'mixed_risk':mixed_metrics(q),'domains':{d:p.aggregate([x for x in q if x['domain']==d]) for d in SEEDS}} for m,q in rows.items()}
    r=dict(scope=__doc__,seeds=SEEDS,offset_rad=OFFSET,horizon=p.H,top_k=p.K,plans=p.NPLAN,native=p.counts(courses,groups),ranking=summary,serial_inference_plus_ranking_seconds=timing,native_branch_seconds_sum=sum(g['native_seconds'] for g in groups),route_promotion=False)
    (out/'summary.json').write_text(json.dumps(r,indent=2));print('boundary',r['native'],{m:(z['all'],z['mixed_risk']) for m,z in summary.items()},flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',required=True,type=Path);a.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');a.add_argument('--workers',type=int,default=2);q=a.parse_args();c=ensure_assets(q.cache);run(c,fetch_reference(c/'rough_reference_v04'),q.out,q.workers)
