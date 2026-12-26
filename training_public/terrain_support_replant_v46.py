# SPDX-License-Identifier: Apache-2.0
"""v46-48: area-aware unloaded support replant before the snag-foot release.
Local geometry is a proposal only; actual force, posture and native route
guards decide success. No restored state in any scored course.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,mujoco
from training_public import terrain_prepare_recovery_v43 as v43
from training_public import terrain_contact_release_v40 as v40
from training_public import terrain_second_handoff_v37 as v37
from training_public import terrain_cartesian_step_v19 as v19
from training_public import terrain_first_gap_v30 as v30
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
BASE_RELEASE=v40.Release
DOMAINS=v40.DOMAINS
FRESH={s:{d:list(range(b+20*i,b+20*i+(n if d=='low_friction' else m)))
          for i,d in enumerate(DOMAINS)} for s,b,n,m in
          [('train',46000,6,3),('validation',48000,4,2),('test',48200,8,4)]}
MODES=('old_reverse','v40','center','replant','replant_wide')
CFG=dict(min_area=.015, min_area_gain=.004, max_ground_spread=.025,
         min_other_load=5., max_support_foot_load=5., reach=.07,
         wide_reach=.10, rise=.027, move_controls=20, lower_controls=18,
         max_prepare=70, margin=.065, max_shift=.025, max_height_delta=.07)
def area(tri):
    t=np.asarray(tri);u=t[1]-t[0];v=t[2]-t[0]
    return float(abs(u[0]*v[1]-u[1]*v[0])*.5)
def propose(e,selected,mode):
    d=e.data;f,_,nf=v40.measurements(e);feet=d.geom_xpos[e.foot_ids].copy()
    others=np.delete(np.arange(4),selected);tri=feet[others,:2];base=area(tri)
    R=v19.heading(d,e.base)
    result=dict(initial_area=base,initial_loads=f.tolist(),selected=int(selected),
        candidate_count=0,accepted=0,chosen=None,reason='NO_ELIGIBLE_UNLOADED_OTHER')
    cap=CFG['wide_reach'] if mode=='replant_wide' else CFG['reach']
    eligible=[int(i) for i in others if f[i]<=5. and np.sum(f[np.delete(others,np.where(others==i)[0][0])]>5.)==2]
    if not eligible:return result
    lo,hi=e.envelope.bounds(d);com=d.subtree_com[e.base,:2];best=None
    result['reason']='NO_GEOMETRIC_CANDIDATE'
    for i in eligible:
        pos=int(np.where(others==i)[0][0]);foot=feet[i];rad=float(e.model.geom_size[e.foot_ids[i],0])
        for dx in (-cap,-cap/2,0.,cap/2,cap):
            for dy in (-cap,-cap/2,0.,cap/2,cap):
                if not .025<=np.hypot(dx,dy)<=cap+1e-8:continue
                result['candidate_count']+=1;xy=foot[:2]+R[:2,:2]@np.array([dx,dy])
                if not v37.LOW[0]+rad+CFG['margin']<xy[1]<v37.LOW[1]-rad-CFG['margin']:continue
                # Ground query returns scene geometry; use multiple points to
                # reject uncertain edges, not a claimed real perception model.
                heights=np.array([e.ground(xy+np.array([x,y])) for x,y in ((0.,0.),(.015,0.),(-.015,0.),(0.,.015),(0.,-.015))])
                if not np.isfinite(heights).all() or np.ptp(heights)>CFG['max_ground_spread']:continue
                z=float(heights[0]+rad+.002)
                if abs(z-foot[2])>CFG['max_height_delta']:continue
                new=tri.copy();new[pos]=xy;A=area(new)
                if A<CFG['min_area'] or A<base+CFG['min_area_gain']:continue
                shift=new.mean(0)-com;shift*=min(1.,CFG['max_shift']/max(np.linalg.norm(shift),1.e-8))
                shift[1]=np.clip(shift[1],min(0.,v37.LOW[0]+CFG['margin']-lo[1]),max(0.,v37.LOW[1]-CFG['margin']-hi[1])) if lo[1]+CFG['margin']<hi[1] else shift[1]
                bary=float(min(v40.barycentric(com+shift,new)))
                if bary<-.12:continue
                result['accepted']+=1
                score=bary+6.*A-.25*np.hypot(dx,dy)-2.*np.ptp(heights)
                entry=dict(leg=i,original=foot.tolist(),goal=[*xy.tolist(),z],new_area=A,bar=bary,
                           shift=shift.tolist(),spread=float(np.ptp(heights)),score=float(score))
                if best is None or score>best['score']:best=entry
    if best is not None:result['chosen']=best;result['reason']='PROPOSED'
    return result
class Replant(v43.Instrumented):
    MODE='replant'
    def __init__(self,e,p):
        super().__init__(e,p);self.plan=None;self.replant_trace=[];self.replant_good=0;self.replant_dwell=0
        self.p['prepare']=CFG['max_prepare']
    def start(self,leg):
        if not super().start(leg):return False
        self.plan=propose(self.e,leg,self.MODE)
        if self.plan['chosen'] is None:
            # No admissible relocation: use exact v40 preparation, not a
            # longer blind search. Preserve original v40 body shift and rise.
            self.p=dict(v40.P[self.profile]);centroid=np.delete(self.anchors[:,:2],self.leg,axis=0).mean(0)
            shift=centroid-self.com;shift*=min(1.,self.p['shift']/max(np.linalg.norm(shift),1.e-8))
            self.body_goal=self.root.copy();self.body_goal[:2]+=shift;self.body_goal[2]+=self.p['rise']
        else:
            self.body_goal=self.root.copy();self.body_goal[2]+=CFG['rise'];self.old_anchors=self.anchors.copy()
        return True
    def target(self):
        if self.plan is None or self.plan['chosen'] is None or self.phase!='PREPARE':
            return BASE_RELEASE.target(self)
        p=self.plan['chosen'];e=self.e;d=e.data;m=e.model;t=self.phase_tick+1;i=p['leg']
        feet=self.old_anchors.copy();body=self.root.copy();body[2]+=CFG['rise']*v19.smooth(t/20)
        start=np.array(p['original']);goal=np.array(p['goal']);move=CFG['move_controls'];lower=CFG['lower_controls']
        peak=max(start[2],goal[2])+.025
        feet[i,:2]=start[:2]+(goal[:2]-start[:2])*v19.smooth(t/move)
        feet[i,2]=start[2]+(peak-start[2])*v19.smooth(t/max(1,move//2)) if t<=move else peak+(goal[2]-peak)*v19.smooth((t-move)/lower)
        if t>move+lower:
            body[:2]+=np.array(p['shift'])*v19.smooth((t-move-lower)/16)
            feet[i,2]-=.006*v19.smooth((t-move-lower)/12)
        R=d.xmat[e.base].reshape(3,3);out=d.qpos[e.qa].copy()
        for q,gid in enumerate(e.foot_ids):
            ix=slice(3*q,3*q+3);is_replant=q==i and t<=move+lower
            if q!=i:
                h=float(e.ground(feet[q,:2])+m.geom_size[gid,0]+.003)
                feet[q,2]+=np.clip(h-feet[q,2],-.035,.025)*v19.smooth(t/20)
            desired=R.T@(feet[q]-d.qpos[:3]) if is_replant else self.R.T@(feet[q]-body)
            cur=R.T@(d.geom_xpos[gid]-d.qpos[:3]);J=np.zeros((3,m.nv));mujoco.mj_jacGeom(m,d,J,None,int(gid));J=R.T@J[:,e.va[ix]]
            dq=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(3),np.clip(desired-cur,-.12,.12))
            out[ix]+=np.clip(dq,-.20,.20)
            if not is_replant:out[ix]+=np.clip(J.T@(R.T@np.array([0.,0.,-40.]))/self.kp,-.12,.12)
        return np.clip(out,e.lo_lim,e.hi_lim)
    def observe(self):
        if self.phase=='PREPARE' and self.plan and self.plan['chosen'] is not None:
            p=self.plan['chosen'];e=self.e;d=e.data;f,_,nf=v40.measurements(e)
            leg=p['leg'];xy=d.geom_xpos[e.foot_ids[leg],:2];err=float(np.linalg.norm(xy-np.array(p['goal'][:2])))
            a=area(np.delete(d.geom_xpos[e.foot_ids,:2],self.leg,axis=0))
            good=err<=.025 and f[leg]>5. and a>=CFG['min_area'] and nf<12.
            self.replant_dwell=self.replant_dwell+1 if good else 0
            self.replant_good=max(self.replant_good,self.replant_dwell)
            self.replant_trace.append(dict(control=self.total+1,xy=xy.tolist(),goal_error=err,
                load=float(f[leg]),area=a,nonfoot=float(nf),dwell=self.replant_dwell))
        old=self.phase
        super().observe()
        if old=='PREPARE' and self.phase=='LIFT' and self.plan and self.plan['chosen'] is not None:
            # Carry actual physical stance/body continuously, no teleport.
            self.anchors=self.e.data.geom_xpos[self.e.foot_ids].copy()
            self.body_goal=self.e.data.qpos[:3].copy()
    def receipt(self):
        return super().receipt()|dict(plan=self.plan,replant_trace=self.replant_trace,replant_good_dwell=self.replant_good)
def worker(task):
    cache,ref,seed,domain,arm=task
    if arm in ('old_reverse','v40','center'):return v43.worker(task)
    cls=v40.Release
    class Skill(Replant):MODE=arm
    v40.Release=Skill
    try:r=v40.worker((cache,ref,seed,domain,'contact_'+arm,0))
    finally:v40.Release=cls
    r['arm']=arm;return r
def diagnostic(out):
    src=ROOT/'evidence/prepare_recovery_v43'
    ans=[]
    for split,arm in [('diagnostic','v40'),('train','v40'),('validation','v40'),('test','v40')]:
        for r in v43.read(src,split,arm):
            f=(r.get('second_controller') or {}).get('foot_skill') or {}
            if not f.get('attempted'):continue
            q=f['prepare_audit'];leg=f['onset']['selected_leg'];s=np.delete(np.asarray(q[0]['feet'])[:,:2],leg,axis=0)
            ans.append(dict(split=split,seed=r['seed'],status=f['status'],initial_area=area(s),
                terminal_area=area(np.delete(np.asarray(q[-1]['feet'])[:,:2],leg,axis=0)),
                initial_other_support=q[0]['values']['other'],
                any_three_stable=sum(not x['hard'] and not x['ready'] for x in q[1:]),
                min_nonfoot=min(x['values']['nonfoot'] for x in q)))
    out.mkdir(parents=True,exist_ok=True);(out/'historical_geometry.json').write_text(json.dumps(ans,indent=2))
def local(rows):
    receipts=[(r.get('second_controller') or {}).get('foot_skill') or {} for r in rows]
    f=[s for s in receipts if s.get('attempted')]
    plans=[s for s in f if s.get('plan') and s['plan']['chosen'] is not None]
    return dict(attempts=len(f),plans=len(plans),proposed_candidate_count=sum(s['plan']['candidate_count'] for s in f if s.get('plan')),
        accepted_candidate_count=sum(s['plan']['accepted'] for s in f if s.get('plan')),
        physical_replant_dwell6=sum(s.get('replant_good_dwell',0)>=6 for s in plans),
        entered_lift=sum(any(e.get('to_phase')=='LIFT' for e in s['events']) for s in f),
        strict_step=sum(s['status']=='STRICT_STEP_SUCCESS' for s in f),
        controls=sum(s['total'] for s in f))
def run(cache,ref,out,split,workers,selected=None):
    arms=MODES if split=='train' else ('old_reverse','v40','center',selected)
    tasks=[(cache,ref,n,d,a) for d,ns in FRESH[split].items() for n in ns for a in arms]
    with ProcessPoolExecutor(max_workers=workers) as p:rows=list(p.map(worker,tasks))
    mm={}
    for a in arms:
        z=[r for r in rows if r['arm']==a];v43.save(out,split,a,z);mm[a]=v40.metrics(z)['all']|{'replant':local(z)}
        print(split,a,mm[a],flush=True)
    if split=='train':
        def key(a):
            q=mm[a];return (q['numeric_valid'],-q['contacts']-q['falls']-q['exits'],q['goal_success'],
                q['replant']['strict_step'],q['replant']['physical_replant_dwell6'],-MODES.index(a))
        selected=max(MODES[3:],key=key)
        (out/'selection.json').write_text(json.dumps(dict(selected=selected,dev_best=max(MODES,key=key),metrics=mm),indent=2))
def summarize(out):
    j=json.loads((out/'selection.json').read_text());sel=j['selected'];r=dict(config=CFG,selection=j,split={},promoted=False,gate=False)
    for s in FRESH:
        arms=MODES if s=='train' else ('old_reverse','v40','center',sel);z={a:v43.read(out,s,a) for a in arms};b=z['old_reverse']
        for a,x in z.items():
            assert v30.match_setup(x,b)
            assert all(all(q[k]==p[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff','first_measure','first_feedback')) for q,p in zip(x,b))
        common=[all(x[i]['numeric_valid'] for x in z.values()) for i in range(len(b))]
        r['split'][s]=dict(all={a:v40.metrics(x) for a,x in z.items()},common={a:v40.metrics([q for q,c in zip(x,common) if c]) for a,x in z.items()},common_n=sum(common),local={a:local(x) for a,x in z.items()},native_courses=sum(map(len,z.values())),native_substeps=sum(q['native_substeps'] for x in z.values() for q in x))
    r['gate']=all(v40.gate(r['split'][s][q][sel],r['split'][s][q][a]) for s in ('validation','test') for q in ('all','common') for a in ('old_reverse','v40','center'))
    (out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=('diagnostic','train','validation','test','all'),default='all');a=p.parse_args()
    if a.split in ('diagnostic','all'):diagnostic(a.out)
    if a.split!='diagnostic':
        cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
        for s in FRESH if a.split=='all' else (a.split,):
            selected=json.loads((a.out/'selection.json').read_text())['selected'] if s!='train' else None
            run(cache,ref,a.out,s,a.workers,selected)
        if (a.out/'test_old_reverse.json.xz').exists():summarize(a.out)
