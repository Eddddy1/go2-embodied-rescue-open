# SPDX-License-Identifier: Apache-2.0
"""v43: instrument live PREPARE, preserving all v40 control and guards.
v44: calibrate support-aware body centering/ground seeking using fresh development
courses; v45: freeze candidate and test whole routes from normal origin.
No physical state reset, no relaxed acceptance, no learned model claim.
"""
import argparse, json, lzma
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, mujoco, torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_contact_release_v40 as v40
from training_public import terrain_second_handoff_v37 as v37
from training_public import terrain_cartesian_step_v19 as v19
from training_public import terrain_first_gap_v30 as v30

DIAGNOSTIC=[(40000,'nominal'),(40022,'low_friction'),(40200,'nominal'),
            (40222,'low_friction'),(40260,'strip_high'),(40424,'low_friction'),(40480,'combined')]
FRESH={s:{d:list(range(b+20*i,b+20*i+(n if d=='low_friction' else m)))
          for i,d in enumerate(v40.DOMAINS)} for s,b,n,m in
          [('train',44000,6,3),('validation',45000,4,2),('test',45200,8,4)]}
MODES=('v40','center','seek')
CONFIG=dict(center_shift=.035,center_rise=.018,seek_rise=.028,
            seek_depth=.018,seek_cap=.045,seek_rate=.0015,
            margin_reserve=.065,velocity_damping=.10,prepare=60)

def observe_gates(s):
    e=s.e;d=e.data;lo,hi=e.envelope.bounds(d)
    f,sl,nf=v40.measurements(e)
    bar=v40.barycentric(d.subtree_com[e.base,:2],np.delete(d.geom_xpos[e.foot_ids,:2],s.leg,axis=0))
    other=int(np.sum(np.delete(f,s.leg)>5.))
    values=dict(outer=float(lo[1]-v37.LOW[0]),inner=float(v37.LOW[1]-hi[1]),
        upright=float(d.xmat[e.base,8]),z=float(d.qpos[2]),rear=float(lo[0]-(v37.B1[0]+v37.B1[2]+.05)),
        yaw=float(v40.yaw(e)),speed=float(np.linalg.norm(d.qvel[:3])),nonfoot=float(nf),
        other=other,bar=float(min(bar)))
    hard=[k for k,ok in [('outer',values['outer']>=.04),('inner',values['inner']>=.04),
        ('upright',values['upright']>.86),('height',values['z']>.20),
        ('rear',values['rear']>=0),('yaw',abs(values['yaw'])<.24)] if not ok]
    ready=[k for k,ok in [('three_supports',other==3),('support_polygon',values['bar']>=.015),
        ('speed',values['speed']<.14),('nonfoot',nf<12.)] if not ok]
    return dict(control=s.total,phase=s.phase,values=values,hard=hard,ready=ready,
        loads=f.tolist(),slip=sl.tolist(),com=d.subtree_com[e.base,:2].tolist(),
        feet=d.geom_xpos[e.foot_ids].tolist(),
        ground=[float(e.ground(d.geom_xpos[i,:2])+e.model.geom_size[i,0]) for i in e.foot_ids])

class Instrumented(v40.Release):
    MODE='v40'
    def __init__(self,e,profile):
        super().__init__(e,profile)
        self.audit=[];self.extra=np.zeros(4);self.p=dict(self.p)
        if self.MODE!='v40': self.p['prepare']=CONFIG['prepare']
    def start(self,leg):
        if not super().start(leg):return False
        if self.MODE!='v40':
            self.body_goal=self.root.copy()
            self.body_goal[2]+=CONFIG['center_rise' if self.MODE=='center' else 'seek_rise']
        self.audit.append(observe_gates(self))
        return True
    def target(self):
        if self.MODE=='v40' or self.phase!='PREPARE':
            return super().target()
        e=self.e;d=e.data;m=e.model
        f,_,_=v40.measurements(e)
        # Recompute COM target in the measured other-foot triangle. Respect
        # the current physical envelope rather than commanding an outward shift.
        tri=np.delete(self.anchors[:,:2],self.leg,axis=0)
        desired=tri.mean(0)-d.subtree_com[e.base,:2]
        n=np.linalg.norm(desired);desired*=min(1.,CONFIG['center_shift']/max(n,1e-8))
        lo,hi=e.envelope.bounds(d)
        lower=v37.LOW[0]+CONFIG['margin_reserve']-lo[1]
        upper=v37.LOW[1]-CONFIG['margin_reserve']-hi[1]
        desired[1]=np.clip(desired[1]-CONFIG['velocity_damping']*d.qvel[1],min(lower,0),max(upper,0)) if lower<=upper else 0.
        desired[0]=np.clip(desired[0]-CONFIG['velocity_damping']*d.qvel[0],-.03,.03)
        body=d.qpos[:3].copy()
        body[:2]+=desired
        body[2]=self.root[2]+(self.body_goal[2]-self.root[2])*v19.smooth((self.phase_tick+1)/20)
        feet=self.anchors.copy()
        R=d.xmat[e.base].reshape(3,3);out=d.qpos[e.qa].copy()
        for i,gid in enumerate(e.foot_ids):
            ix=slice(3*i,3*i+3)
            ground=float(e.ground(feet[i,:2])+m.geom_size[gid,0])
            if self.MODE=='seek' and i!=self.leg:
                # Only lower an unloaded support foot, stop seeking on contact.
                if f[i]<=5.: self.extra[i]=min(CONFIG['seek_cap'],self.extra[i]+CONFIG['seek_rate'])
                else:self.extra[i]=max(0.,self.extra[i]-CONFIG['seek_rate']*.5)
            target_z=ground+.002-(self.extra[i] if i!=self.leg else 0.)
            feet[i,2]+=np.clip(target_z-feet[i,2],-.055,.025)*v19.smooth((self.phase_tick+1)/20)
            goal=self.R.T@(feet[i]-body)
            cur=R.T@(d.geom_xpos[gid]-d.qpos[:3])
            J=np.zeros((3,m.nv));mujoco.mj_jacGeom(m,d,J,None,int(gid));J=R.T@J[:,e.va[ix]]
            delta=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(3),np.clip(goal-cur,-.12,.12))
            out[ix]+=np.clip(delta,-.23,.23)
            # Same bounded support preload as v40.
            out[ix]+=np.clip(J.T@(R.T@np.array([0.,0.,-40.]))/self.kp,-.12,.12)
        return np.clip(out,e.lo_lim,e.hi_lim)
    def observe(self):
        if self.phase=='PREPARE':
            a=observe_gates(self);a['control']=self.total+1
            self.audit.append(a)
        return super().observe()
    def receipt(self):
        r=super().receipt();r['prepare_audit']=self.audit;r['mode']=self.MODE
        return r

def worker(task):
    cache,ref,seed,domain,arm=task
    old=v40.Release
    class Skill(Instrumented): MODE=arm
    v40.Release=Skill
    try:
        r=v40.worker((cache,ref,seed,domain,'old_reverse' if arm=='old_reverse' else 'contact_'+arm,0))
    finally:v40.Release=old
    r['arm']=arm
    return r

def read(out,split,arm):
    return json.loads(lzma.decompress((out/f'{split}_{arm}.json.xz').read_bytes()))
def save(out,split,arm,rows):
    out.mkdir(parents=True,exist_ok=True)
    b=lzma.compress(json.dumps(rows,separators=(',',':'),allow_nan=False).encode())
    assert len(b)<880000
    (out/f'{split}_{arm}.json.xz').write_bytes(b)

def audit(rows):
    result=[]
    for r in rows:
        s=(r.get('second_controller') or {}).get('foot_skill') or {}
        a=s.get('prepare_audit',[])
        if not a:continue
        result.append(dict(seed=r['seed'],domain=r['domain'],status=r['status'],skill=s['status'],
            selected=s['onset']['selected_leg'],controls=len(a)-1,initial=a[0],last=a[-1],
            hard=Counter(k for q in a[1:] for k in q['hard']),
            ready=Counter(k for q in a[1:] for k in q['ready']),
            max_support=max(q['values']['other'] for q in a),
            ready_controls=sum(not q['hard'] and not q['ready'] for q in a[1:]),
            min_margin=min(min(q['values']['outer'],q['values']['inner']) for q in a),
            min_nonfoot=min(q['values']['nonfoot'] for q in a),
            entered_lift=any(q.get('to_phase')=='LIFT' for q in s['events'])))
    return result
def run(cache,ref,out,split,workers,selected=None):
    pairs=DIAGNOSTIC if split=='diagnostic' else [(n,d) for d,ss in FRESH[split].items() for n in ss]
    arms=('v40',) if split=='diagnostic' else ('old_reverse',*MODES) if split=='train' else tuple(dict.fromkeys(('old_reverse','v40',selected)))
    tasks=[(cache,ref,n,d,a) for n,d in pairs for a in arms]
    with ProcessPoolExecutor(max_workers=workers) as p:rows=list(p.map(worker,tasks))
    for a in arms:
        z=[r for r in rows if r['arm']==a];save(out,split,a,z)
        print(split,a,'metrics',v40.metrics(z)['all'],'audit',[(q['seed'],q['skill'],q['ready_controls'],dict(q['hard']),dict(q['ready'])) for q in audit(z)],flush=True)
    if split=='diagnostic':
        base=ROOT/'evidence/contact_release_v40'
        for r in rows:
            refsplit='train_contact0' if r['seed']<40200 else 'validation_contact_selected' if r['seed']<40400 else 'test_contact_selected'
            old=next(q for q in json.loads(lzma.decompress((base/f'{refsplit}.json.xz').read_bytes())) if q['seed']==r['seed'])
            assert all(r[k]==old[k] for k in ('first_trace_sha256','second_trace_sha256','goal_trace_sha256','status','native_substeps'))
        (out/'diagnostic.json').write_text(json.dumps(dict(native_courses=len(rows),native_substeps=sum(r['native_substeps'] for r in rows),exact_replay=len(rows),audit=audit(rows)),indent=2))
    elif split=='train':
        # Freeze a candidate by development only; prefer conservative v40 if tied.
        mm={a:v40.metrics([r for r in rows if r['arm']==a])['all'] for a in MODES}
        aa={a:audit([r for r in rows if r['arm']==a]) for a in MODES}
        def key(a):
            m=mm[a]
            return (m['numeric_valid'],-m['falls']-m['contacts']-m['exits'],m['goal_success'],
                m['contact_skill']['strict_step_success'],sum(q['entered_lift'] for q in aa[a]),-MODES.index(a))
        # Evaluate strongest *new* candidate even if train gate fails, for falsification;
        # promotion still requires independent strict gate.
        selected=max(MODES[1:],key=key)
        (out/'selection.json').write_text(json.dumps(dict(selected=selected,promoted=False,
            dev_best=max(MODES,key=key),rule='numeric, risk, full goals, local success, measured lift; choose best new for independent falsification',metrics=mm),indent=2))
    return rows
def summarize(out):
    choice=json.loads((out/'selection.json').read_text());sel=choice['selected']
    rep=dict(config=CONFIG,selected=sel,promoted=False,gate=False,split={},diagnostic=json.loads((out/'diagnostic.json').read_text()))
    for s in FRESH:
        arms=('old_reverse',*MODES) if s=='train' else ('old_reverse','v40',sel)
        rr={a:read(out,s,a) for a in arms}
        for a,z in rr.items():
            assert v30.match_setup(z,rr['old_reverse'])
            for r,old in zip(z,rr['old_reverse']):
                assert all(r[k]==old[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff','first_measure','first_feedback'))
        common=[all(z[i]['numeric_valid'] for z in rr.values()) for i in range(len(rr['old_reverse']))]
        rep['split'][s]=dict(all={a:v40.metrics(z) for a,z in rr.items()},
            common={a:v40.metrics([r for r,ok in zip(z,common) if ok]) for a,z in rr.items()},
            common_n=sum(common),audit={a:audit(z) for a,z in rr.items()},
            native_courses=sum(map(len,rr.values())),native_substeps=sum(r['native_substeps'] for z in rr.values() for r in z))
    rep['gate']=all(v40.gate(rep['split'][s][q][sel],rep['split'][s][q][a])
        for s in ('validation','test') for q in ('all','common') for a in ('old_reverse','v40'))
    (out/'summary.json').write_text(json.dumps(rep,indent=2,allow_nan=False))
    return rep
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--split',choices=('diagnostic','train','validation','test','all'),default='all')
    a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    for s in ('diagnostic','train','validation','test') if a.split=='all' else (a.split,):
        selected=json.loads((a.out/'selection.json').read_text())['selected'] if s in ('validation','test') else None
        run(cache,ref,a.out,s,a.workers,selected)
    if all((a.out/f).exists() for f in ('diagnostic.json','selection.json','test_v40.json.xz','validation_v40.json.xz')):summarize(a.out)
