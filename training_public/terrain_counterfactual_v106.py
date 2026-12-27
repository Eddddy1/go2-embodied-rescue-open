# SPDX-License-Identifier: Apache-2.0
"""First obstacle native snapshot-matched action impulse diagnostics.
Branches are offline, copied from normal-origin trajectories, never used
as live controller inputs. Same original motor/termination constraints.
"""
import argparse,copy,json,lzma
from pathlib import Path
import mujoco,numpy as np,torch
from training_public import terrain_overlap_v103 as o
from training_public.terrain_contact_v04 import ContactProbe
from training_public.terrain_crab_entry_v13 import move as native_move
from training_public.terrain_motion_model_v11 import rot,yaw,LO,HI
from training_public.terrain_envelope_v10 import digest
t=o.t;v14=o.v14;v27=o.v27;v32=o.v32;v37=o.v37;v21=t.v21
PULSE=.055;H=5;PULSE_TICKS=2;STRIDE=36;MAX_SNAPSHOTS=5
SEEDS={s:{d:list(range(b+20*i,b+20*i+n)) for i,d in enumerate(t.DOMAINS)}
       for s,b,n in [('fit',106000,5),('validation',107000,4),('test',108000,8)]}
STATE=mujoco.mjtState.mjSTATE_INTEGRATION

def state(e):
    x=np.empty(mujoco.mj_stateSize(e.model,STATE));mujoco.mj_getState(e.model,e.data,x,STATE);return x

def signature(e):
    return digest(np.r_[state(e),e.reference_last,e.last,e.cmd,e.t,e.substeps,e.max_edge,e.peak_force,e.sample_peak_total_force,e.sample_min_dist,e.sample_n,int(e.numeric_invalid)])

def clone(e):
    # Copy MjData itself, not just qpos/qvel: warmstarts, derived fields,
    # contacts, sensors, integration state and time are retained. The model
    # and deterministic ONNX session are read-only during the PREFIX.
    # Copy all mutable Python arrays/counters/RNG; rebuild contact scratch.
    if e.active or e.course_phase!='PREFIX' or e.controllers:raise ValueError('only frozen prefix')
    b=copy.copy(e);b.__dict__={}
    for k,v in e.__dict__.items():
        if k in ('advance','contact_probe'):continue
        if k in ('model','reference','policy','envelope'):b.__dict__[k]=v
        elif k=='data':b.data=copy.copy(v)
        else:b.__dict__[k]=copy.deepcopy(v)
    b.contact_probe=ContactProbe(b)
    assert b.data is not e.data and signature(b)==signature(e)
    assert np.array_equal(b.data.qacc_warmstart,e.data.qacc_warmstart)
    return b

def pulse(c,psi,delta):
    if delta==0:return np.asarray(c).copy()
    world=rot(psi)@c[:2];world[1]+=delta
    return np.clip(np.r_[rot(psi).T@world,c[2]],LO,HI)

def sample(e,c):
    z=o.measure(e,c,None);f,sl,nf,_=e.contact_probe.sample()
    return dict(z=z,load=f.tolist(),slip=sl.tolist(),foot_z=e.data.geom_xpos[e.foot_ids,2].tolist(),min_margin=min(z[o.F['outer']],z[o.F['inner']]))

def branch(e,c,delta):
    b=clone(e);initial=signature(b);n0=b.substeps;psi=yaw(b);trace=[];st='RUNNING'
    for i in range(H):
        cmd=pulse(c,psi,delta if i<PULSE_TICKS else 0)
        st,_=native_move(b,cmd,1);trace.append(dict(control=i+1,signature=signature(b),status=st,command=cmd.tolist(),**sample(b,cmd)))
        if st!='RUNNING' or b.numeric_invalid:break
    return dict(delta=delta,initial=initial,steps=b.substeps-n0,valid=not b.numeric_invalid,status=st,trace=trace)

class Observer:
    def __init__(self,study=True,active=False):
        self.study=study;self.active=active;self.trace=[];self.snapshots=[];self.i=-1;self.last=-STRIDE;self.pulse=0.;self.remaining=0;self.cooldown=0
    def wrap(self,e,c,n,move):
        if n!=1:return move(e,c,n)
        z=o.measure(e,c,None);self.i+=1
        if self.study and o.eligible(z) and self.i-self.last>=STRIDE and len(self.snapshots)<MAX_SNAPSHOTS and not e.numeric_invalid:
            self.last=self.i;sig=signature(e);b=[branch(e,c,x) for x in (0.,-PULSE,PULSE,0.)]
            assert b[0]==b[3] and signature(e)==sig
            # Parent actual next tick must be identical to copied zero branch.
            st,rows=move(e,c,n);actual=signature(e);assert actual==b[0]['trace'][0]['signature'] and st==b[0]['trace'][0]['status']
            self.snapshots.append(dict(index=self.i,start=sample_from(z),state_sha256=sig,branches=b,parent_next_sha256=actual,parent_next_status=st))
            self.trace.append(z);return st,rows
        # Optional prospective treatment, never uses future branch outcomes.
        # Only near a measured at-risk boundary, original forward demand,
        # support and actual outward movement; no changes to guards.
        cmd=np.asarray(c).copy()
        if self.active and o.eligible(z):
            f=o.F;m=np.array([z[f['outer']],z[f['inner']]]);side=int(np.argmin(m));sign=1 if side==0 else -1
            if self.remaining==0 and self.cooldown==0 and m[side]<.055 and m[1-side]>.065 and sign*z[f['vy']]<-.025 and z[f['loaded']]>=2 and z[f['up']]>.90 and z[f['nonfoot']]<8 and z[f['slip']]<.35:
                self.pulse=sign*PULSE;self.remaining=PULSE_TICKS;self.cooldown=12
            if self.remaining:
                cmd=pulse(c,z[f['yaw']],self.pulse);self.remaining-=1
                z[-1]=int(np.max(np.abs(cmd-c))>1e-12)
        else:self.remaining=0
        self.cooldown=max(0,self.cooldown-1);self.trace.append(z)
        return move(e,cmd,n)
    def receipt(self):
        return dict(controls=len(self.trace),active=sum(z[-1] for z in self.trace),overlap=sum(o.eligible(z) for z in self.trace),trace=self.trace,snapshots=self.snapshots,branch_steps=sum(b['steps'] for s in self.snapshots for b in s['branches']))

def sample_from(z):return dict(z=z,min_margin=min(z[o.F['outer']],z[o.F['inner']]))

def worker(task):
    cache,ref,seed,domain,arm,split=task;torch.set_num_threads(1);obs=Observer(study=arm=='frozen',active=arm=='pulse');actor=v32.load_actor(v37.WEIGHT)
    if split=='test':
        r=v37.worker((cache,ref,seed,domain,'recovery'),first_arm=lambda e:t.prefix(e,actor,obs))
    else:
        e,setup=v27.make_course(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.;origin=e.data.qpos[:2].copy();st,tr,_=t.prefix(e,actor,obs)
        r=dict(seed=seed,domain=domain,terrain='fixed' if seed%2==0 else 'irregular',setup=setup,initial_xy=origin.tolist(),first_status=st,status=st,success=st=='SUCCESS',numeric_valid=not e.numeric_invalid,native_substeps=e.substeps,final_xy=e.data.qpos[:2].tolist(),peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,peak_total_normal_N=e.sample_peak_total_force,first_feedback=e.first_v30_diag,first_trace=tr)
    r.update(split=split,arm=arm,entry=obs.receipt());return r

def response(s):
    a,n,p,dup=s['branches'];f=o.F
    if not all(b['valid'] and b['status']=='RUNNING' and len(b['trace'])==H for b in (a,n,p)):return None
    yy=lambda b,k: b['trace'][k]['z'][f['y']]
    vv=lambda b,k: b['trace'][k]['z'][f['vy']]
    m=lambda b,k: b['trace'][k]['min_margin']
    # Direction of central finite difference in y and vy, not observational regression.
    y=[yy(p,k)-yy(n,k) for k in range(H)];v=[vv(p,k)-vv(n,k) for k in range(H)]
    side=int(s['start']['z'][f['outer']]>s['start']['z'][f['inner']]);chosen=n if side else p
    gain=m(chosen,H-1)-m(a,H-1)
    return dict(y_delta_m=y,vy_delta_mps=v,terminal_margin_gain_m=gain,positive_response=y[-1]>1e-4,margin_improvement=gain>1e-4)

def summarize(rows):
    out=dict(routes=len(rows),route_steps=sum(r['native_substeps'] for r in rows),branch_steps=sum(r['entry']['branch_steps'] for r in rows),route_valid=sum(r['numeric_valid'] for r in rows),arms={})
    for domain in ('all',*t.DOMAINS):
        rr=[r for r in rows if (domain=='all' or r['domain']==domain) and r['arm']=='frozen']
        ss=[s for r in rr for s in r['entry']['snapshots']];res=[x for s in ss if (x:=response(s)) is not None]
        adverse=sum(s['branches'][0]['status']=='RUNNING' and s['branches'][0]['valid'] and any(b['status']!='RUNNING' or not b['valid'] for b in s['branches'][1:3]) for s in ss)
        out[domain]=dict(scenes=len(rr),snapshots=len(ss),complete_valid_triplets=len(res),branches=4*len(ss),new_adverse=adverse,positive_response=sum(x['positive_response'] for x in res),margin_improvement=sum(x['margin_improvement'] for x in res),median_y_delta_m=np.median([x['y_delta_m'] for x in res],axis=0).tolist() if res else None,median_vy_delta_mps=np.median([x['vy_delta_mps'] for x in res],axis=0).tolist() if res else None,median_margin_gain_m=float(np.median([x['terminal_margin_gain_m'] for x in res])) if res else None)
    for a in sorted({r['arm'] for r in rows}):out['arms'][a]=t.metric([r for r in rows if r['arm']==a])
    return out

def qualify(q):
    # Require every domain, independent validation, directional and margin
    # consistency, no newly induced physical stop. Otherwise no live pulse.
    return all(q[d]['complete_valid_triplets']>=8 and q[d]['positive_response']>=.8*q[d]['complete_valid_triplets'] and q[d]['margin_improvement']>=.7*q[d]['complete_valid_triplets'] and q[d]['new_adverse']==0 for d in t.DOMAINS)

def save(out,stage,rows):
    for i in range(0,len(rows),4):
        p=out/f'{stage}_{i//4:03d}.json.xz';p.write_bytes(lzma.compress(json.dumps(rows[i:i+4],separators=(',',':'),allow_nan=False).encode(),preset=3));assert p.stat().st_size<900000
    q=summarize(rows);o.write(out/f'{stage}_summary.json',q);return q

def tasks(cache,ref,split,arms):
    return [(cache,ref,s,d,a,split) for d,ss in SEEDS[split].items() for s in ss for a in arms]

def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    train=t.batch(worker,tasks(cache,ref,'fit',('frozen',)),workers);save(out,'v106',train)
    val=t.batch(worker,tasks(cache,ref,'validation',('frozen',)),workers);q=save(out,'v107',val);ok=qualify(q);o.write(out/'admission.json',dict(admitted=ok,rule='per domain >=8 complete triplets, 80% positive y response, 70% safer terminal margin, zero newly adverse branches'))
    test=t.batch(worker,tasks(cache,ref,'test',('frozen','pulse') if ok else ('frozen',)),workers);save(out,'v108',test)
    o.write(out/'decision.json',dict(admitted=ok,decision=t.decision(test,'pulse') if ok else None,promoted=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=t.ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=6);a=p.parse_args();cache=t.ensure_assets(a.cache);ref=t.fetch_reference(cache/'rough_reference_v04');run(cache,ref,a.out,a.workers)
