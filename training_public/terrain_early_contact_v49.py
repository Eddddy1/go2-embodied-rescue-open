# SPDX-License-Identifier: Apache-2.0
"""v49-51: approach-window diagnostics and guarded pre-snag release.
Normal-origin paired courses, preserve v40 reactive fallback and safety.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_contact_release_v40 as v40
from training_public import terrain_prepare_recovery_v43 as v43
from training_public import terrain_support_replant_v46 as v46
from training_public import terrain_second_handoff_v37 as v37
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_cartesian_step_v19 as v19
BASE=v40.ContactController
FRESH={s:{d:list(range(b+20*i,b+20*i+(n if d=='low_friction' else m)))
          for i,d in enumerate(v40.DOMAINS)} for s,b,n,m in
          [('train',49000,6,3),('validation',51000,4,2),('test',51200,8,4)]}
MODES=('old_reverse','v40','early_strict','early_permissive')
PARAMS={'early_strict':dict(max_load=5.,max_speed=.25,min_rise=.028,max_nonfoot=5.,min_upright=.94,min_area=.02),
        'early_permissive':dict(max_load=20.,max_speed=.35,min_rise=.020,max_nonfoot=8.,min_upright=.92,min_area=.015)}
class EarlyController(BASE):
    MODE='early_strict'
    def __init__(self,e,profile='recovery'):
        super().__init__(e,profile);self.early=[];self.scan_count=0;self.qualifying=0;self.approach=[]
    def command(self,passed):
        e=self.e;d=e.data;f,sl,nf=v40.measurements(e);lo,hi=e.envelope.bounds(d);x=float(d.qpos[0])
        near=not passed and lo[0]<v37.strip_xmax(e) and x>=v37.v14.TARGET1-.08
        if near and not self.skill.active:
            self.scan_count+=1
            p=PARAMS[self.MODE];R=v19.heading(d,e.base);feet=d.geom_xpos[e.foot_ids].copy()
            options=[]
            for i in range(4):
                g=float(e.ground(feet[i,:2]));dest=feet[i,:2]+R[:2,0]*v40.P[0]['stride']
                ahead=float(e.ground(dest));others=np.delete(np.arange(4),i)
                triangle=v46.area(feet[others,:2])
                n=int(np.sum(f[others]>5.))
                rise=ahead-g
                spread=float(np.ptp([e.ground(dest+np.array([xx,yy])) for xx,yy in ((0.,0.),(.012,0.),(-.012,0.),(0.,.012),(0.,-.012))]))
                if n==3 and f[i]<=p['max_load'] and rise>=p['min_rise'] and triangle>=p['min_area'] and spread<=.028:
                    options.append((rise,-float(f[i]),i,triangle,spread))
            allow=bool(v40.allowed(e) and nf<p['max_nonfoot'] and d.xmat[e.base,8]>p['min_upright'] and np.linalg.norm(d.qvel[:3])<p['max_speed'])
            self.approach.append([float(d.time),x,float(nf),int(np.sum(f>5.)),float(d.xmat[e.base,8]),float(np.linalg.norm(d.qvel[:3])),float(np.max(sl[f>5.])) if np.any(f>5.) else 0.,len(options),int(allow)])
            if options and allow:self.qualifying+=1
            if options and allow and self.skill.attempted<v40.C['attempts'] and self.recover_phase is None:
                rise,neg,i,triangle,spread=max(options)
                if self.skill.start(i):
                    self.early.append(dict(time=float(d.time),x=x,leg=i,rise=float(rise),load=float(f[i]),nonfoot=float(nf),area=triangle,spread=spread,other_loaded=3,
                        upright=float(d.xmat[e.base,8]),speed=float(np.linalg.norm(d.qvel[:3]))))
                    self.hist.append(x);self.diag['controls']+=1;return np.zeros(3)
        return super().command(passed)
    def diagnostics(self):
        return super().diagnostics()|dict(early=self.early,scan_count=self.scan_count,qualifying=self.qualifying,
            approach_fields=['time','x','nonfoot_N','foot_count','upright','speed','slip_mps','geometry_options','allowed'],approach=self.approach)
def worker(task):
    cache,ref,seed,domain,arm=task
    if arm=='old_reverse':
        r=v37.worker((cache,ref,seed,domain,'recovery'),first_arm='inward_slip',detail=True)
        r['arm']=arm;return r
    if arm=='v40':return v43.worker(task)
    old=v40.ContactController
    class Controller(EarlyController):MODE=arm
    v40.ContactController=Controller
    try:r=v40.worker((cache,ref,seed,domain,'contact_'+arm,0))
    finally:v40.ContactController=old
    r['arm']=arm;return r
def diagnostics(rows):
    # Posthoc pre-snag 5/10/20-control windows from frozen baseline actual
    # trajectories. Descriptive only, not selected from held-out split.
    ans=[]
    for r in rows:
        a=r['second_measure'].get('trace',[])
        if not a:continue
        onset=next((i for i,q in enumerate(a) if q[15]>=12.),None)
        if onset is None:continue
        item=dict(seed=r['seed'],domain=r['domain'],status=r['status'],onset_control=onset,onset=a[onset],windows={})
        for h in (5,10,20):
            if onset<h:continue
            w=np.asarray(a[onset-h:onset]);item['windows'][str(h)]=dict(
                prior_nonfoot_max=float(w[:,15].max()),foot_count_min=float(w[:,13].min()),
                min_upright=float(w[:,4].min()),max_slip=float(w[:,14].max()),progress=float(w[-1,1]-w[0,1]),
                last_vx=float(w[-1,6]))
        ans.append(item)
    return ans
def local(rows):
    ds=[r.get('second_controller') or {} for r in rows]
    f=[d.get('foot_skill') or {} for d in ds]
    return dict(early=sum(bool(d.get('early')) for d in ds),early_lift=sum(bool(d.get('early')) and any(e.get('to_phase')=='LIFT' for e in q.get('events',[])) for d,q in zip(ds,f)),
        early_strict=sum(bool(d.get('early')) and q.get('status')=='STRICT_STEP_SUCCESS' for d,q in zip(ds,f)),
        early_course_success=sum(bool(d.get('early')) and r['success'] and r['numeric_valid'] for d,r in zip(ds,rows)),
        all_attempts=sum(q.get('attempted',0) for q in f),all_strict=sum(q.get('status')=='STRICT_STEP_SUCCESS' for q in f),
        scan=sum(d.get('scan_count',0) for d in ds),qualifying=sum(d.get('qualifying',0) for d in ds))
def run(cache,ref,out,split,workers,selected=None):
    arms=MODES if split=='train' else ('old_reverse','v40',selected)
    tasks=[(cache,ref,n,d,a) for d,ns in FRESH[split].items() for n in ns for a in arms]
    with ProcessPoolExecutor(max_workers=workers) as p:rows=list(p.map(worker,tasks))
    mm={}
    for a in arms:
        z=[r for r in rows if r['arm']==a];v43.save(out,split,a,z);mm[a]=v40.metrics(z)['all']|{'early':local(z)}
        print(split,a,mm[a],flush=True)
    if split=='train':
        d=diagnostics([r for r in rows if r['arm']=='old_reverse'])
        (out/'approach_diagnosis.json').write_text(json.dumps(d,indent=2))
        def key(a):
            q=mm[a];return (q['numeric_valid'],-q['contacts']-q['exits']-q['falls'],q['goal_success'],q['early']['early_strict'],q['early']['early_lift'],-MODES.index(a))
        (out/'selection.json').write_text(json.dumps(dict(selected=max(MODES[2:],key=key),dev_best=max(MODES,key=key),metrics=mm),indent=2))
def summarize(out):
    choice=json.loads((out/'selection.json').read_text());sel=choice['selected'];r=dict(params=PARAMS,selection=choice,split={},promoted=False,gate=False)
    for s in FRESH:
        arms=MODES if s=='train' else ('old_reverse','v40',sel)
        z={a:v43.read(out,s,a) for a in arms};b=z['old_reverse']
        for a,x in z.items():
            assert v30.match_setup(x,b)
            assert all(all(q[k]==p[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff','first_measure','first_feedback')) for q,p in zip(x,b))
        common=[all(x[i]['numeric_valid'] for x in z.values()) for i in range(len(b))]
        r['split'][s]=dict(all={a:v40.metrics(x) for a,x in z.items()},common={a:v40.metrics([q for q,c in zip(x,common) if c]) for a,x in z.items()},common_n=sum(common),local={a:local(x) for a,x in z.items()},native_courses=sum(map(len,z.values())),native_substeps=sum(q['native_substeps'] for x in z.values() for q in x))
    r['gate']=all(v40.gate(r['split'][s][q][sel],r['split'][s][q][a]) for s in ('validation','test') for q in ('all','common') for a in ('old_reverse','v40'))
    (out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=('train','validation','test','all'),default='all');a=p.parse_args()
    cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    for s in FRESH if a.split=='all' else (a.split,):
        selected=json.loads((a.out/'selection.json').read_text())['selected'] if s!='train' else None
        run(cache,ref,a.out,s,a.workers,selected)
    if (a.out/'test_old_reverse.json.xz').exists():summarize(a.out)
