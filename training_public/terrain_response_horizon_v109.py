# SPDX-License-Identifier: Apache-2.0
"""Fixed-amplitude native time-scale ablation in flat and obstacle-prefix
conditions. Identical copied integration states within each intervention
quadruple; flat vs obstacle trajectories are not matched instantaneous states.
No post-release response claim; 4/10/20-tick endpoints of sustained branches.
"""
import argparse,json,lzma
from pathlib import Path
import mujoco,numpy as np,torch
from training_public import terrain_counterfactual_v106 as c
from training_public.terrain_crab_entry_v13 import move as native_move
o,t,v14,v27,v32,v37=c.o,c.t,c.v14,c.v27,c.v32,c.v37
DUR=(4,10,20);H=max(DUR);PULSE=c.PULSE
MIN_EFFECT=.01;STRIDE=44;MAX_SNAP=3
SEEDS={s:{d:list(range(b+20*i,b+20*i+n)) for i,d in enumerate(t.DOMAINS)}
       for s,b,n in [('fit',109000,3),('validation',110000,3),('test',111000,6)]}
# Dense trace: status, signature, y, vy, forward distance, outer/inner,
# heading, upright, loaded feet/slip/nonfoot and actual signed command.
FIELDS=('status','sha','y','vy','x','outer','inner','yaw','up','loaded','slip','nonfoot','cmd_x','cmd_y','cmd_yaw','valid')
I={k:i for i,k in enumerate(FIELDS)}
F=o.F

def sustain(e,cmd,delta):
    b=c.clone(e);start=c.signature(b);n0=b.substeps;psi=c.yaw(b);u=c.pulse(cmd,psi,delta);trace=[];st='RUNNING'
    for _ in range(H):
        st,_=native_move(b,u,1);z=o.measure(b,u,None)
        trace.append([st,c.signature(b),*[z[F[k]] for k in ('y','vy','x','outer','inner','yaw','up','loaded','slip','nonfoot','cmd_x','cmd_y','cmd_yaw')],int(not b.numeric_invalid)])
        if st!='RUNNING' or b.numeric_invalid:break
    return dict(delta=delta,start=start,command=u.tolist(),steps=b.substeps-n0,status=st,valid=not b.numeric_invalid,trace=trace)

class Observer:
    def __init__(self,study=True,selected=0):
        self.study=study;self.selected=selected;self.trace=[];self.snapshots=[];self.i=-1;self.last=-STRIDE;self.remaining=0;self.sign=0.;self.cooldown=0
    def wrap(self,e,cmd,n,move):
        if n!=1:return move(e,cmd,n)
        z=o.measure(e,cmd,None);self.i+=1;self.trace.append(z)
        if self.study and o.eligible(z) and self.i-self.last>=STRIDE and len(self.snapshots)<MAX_SNAP and not e.numeric_invalid:
            self.last=self.i;sig=c.signature(e);r=[sustain(e,cmd,d) for d in (0.,-PULSE,PULSE,0.)]
            assert r[0]==r[3] and c.signature(e)==sig
            st,rows=move(e,cmd,n);after=c.signature(e)
            assert after==r[0]['trace'][0][I['sha']] and st==r[0]['trace'][0][I['status']]
            self.snapshots.append(dict(index=self.i,start=z,state_sha256=sig,parent_next_sha256=after,parent_next_status=st,branches=r));return st,rows
        u=np.asarray(cmd).copy()
        if self.selected and o.eligible(z):
            m=np.array([z[F['outer']],z[F['inner']]]);side=int(np.argmin(m));sign=1 if side==0 else -1
            ready=z[F['loaded']]>=2 and z[F['up']]>=.90 and z[F['nonfoot']]<8 and z[F['slip']]<.35 and m[1-side]>.065
            if not ready:self.remaining=0
            if ready and self.remaining==0 and self.cooldown==0 and m[side]<.055 and sign*z[F['vy']]<-.025:
                self.remaining=self.selected;self.sign=sign;self.cooldown=self.selected+12
            if self.remaining>0:
                u=c.pulse(cmd,z[F['yaw']],self.sign*PULSE);self.remaining-=1;z[-1]=int(np.max(np.abs(u-cmd))>1e-12)
        else:self.remaining=0
        self.cooldown=max(0,self.cooldown-1);return move(e,u,n)
    def receipt(self):
        return dict(controls=len(self.trace),active=sum(z[-1] for z in self.trace),overlap=sum(o.eligible(z) for z in self.trace),trace=self.trace,snapshots=self.snapshots,branch_steps=sum(b['steps'] for s in self.snapshots for b in s['branches']))

def flatten(e,setup):
    # Same original seed/reset, only disable raised strips and tall boxes
    # before any route control, matching the v100 flat study.
    m,d=e.model,e.data;qp=d.qpos.copy();qv=d.qvel.copy();ids=sorted(set(map(int,[*e.obs_ids,*e.terrain_ids])))
    m.geom_pos[ids,2]=-2.;mujoco.mj_setConst(m,d);d.qpos[:]=qp;d.qvel[:]=qv;mujoco.mj_forward(m,d)
    return setup|{'disabled_geometry':ids,'state_after':c.digest(np.r_[d.qpos,d.qvel])}

def worker(task):
    cache,ref,seed,domain,terrain,arm,split,selected=task;torch.set_num_threads(1);obs=Observer(arm=='frozen',selected if arm=='sustained' else 0);actor=v32.load_actor(v37.WEIGHT)
    if terrain=='obstacle' and split=='test':
        r=v37.worker((cache,ref,seed,domain,'recovery'),first_arm=lambda e:t.prefix(e,actor,obs))
    else:
        e,setup=v27.make_course(cache,ref,seed,domain)
        if terrain=='flat':setup=flatten(e,setup)
        e.substeps=0;e.max_edge=0.;e.peak_force=0.;origin=e.data.qpos[:2].copy();st,trace,_=t.prefix(e,actor,obs)
        r=dict(seed=seed,domain=domain,terrain='fixed' if seed%2==0 else 'irregular',setup=setup,initial_xy=origin.tolist(),first_status=st,status=st,success=st=='SUCCESS',numeric_valid=not e.numeric_invalid,native_substeps=e.substeps,final_xy=e.data.qpos[:2].tolist(),peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,peak_total_normal_N=e.sample_peak_total_force,first_feedback=e.first_v30_diag,first_trace=trace)
    r.update(surface=terrain,split=split,arm=arm,entry=obs.receipt());return r

def horizon_valid(b,h):
    return len(b['trace'])>=h and b['trace'][h-1][I['status']]=='RUNNING' and bool(b['trace'][h-1][I['valid']])

def triplet(s,h):
    a,n,p,_=s['branches']
    if not all(horizon_valid(b,h) for b in (a,n,p)):return None
    y=lambda b:b['trace'][h-1][I['y']]
    vy=lambda b:b['trace'][h-1][I['vy']]
    m=lambda b:min(b['trace'][h-1][I['outer']],b['trace'][h-1][I['inner']])
    chosen=p if s['start'][F['outer']]<=s['start'][F['inner']] else n
    # delta of both opposing signed inputs, and the actual chosen
    # one-sided minimum-margin effect relative to zero branch.
    integral=float((c.rot(s['start'][F['yaw']])@(np.asarray(p['command'][:2])-np.asarray(n['command'][:2])))[1])*.02*h
    return dict(y_delta=y(p)-y(n),vy_delta=vy(p)-vy(n),margin_gain=m(chosen)-m(a),integral=integral,ratio=(y(p)-y(n))/integral)

def summarize(rows):
    result=dict(routes=len(rows),route_steps=sum(r['native_substeps'] for r in rows),branch_steps=sum(r['entry']['branch_steps'] for r in rows),route_valid=sum(r['numeric_valid'] for r in rows),snapshots=sum(len(r['entry']['snapshots']) for r in rows),branch_count=4*sum(len(r['entry']['snapshots']) for r in rows),branch_valid=sum(b['valid'] for r in rows for s in r['entry']['snapshots'] for b in s['branches']),surfaces={})
    def group(rr,h):
        ss=[(r['seed'],s) for r in rr for s in r['entry']['snapshots']];good=[(seed,s,q) for seed,s in ss if (q:=triplet(s,h)) is not None];values=[q for _,_,q in good]
        adverse=sum(horizon_valid(s['branches'][0],h) and any(not horizon_valid(b,h) for b in s['branches'][1:3]) for _,s in ss)
        def stats(g):
            if not g:return None
            return dict(n=len(g),scenes=len(set(seed for seed,_,_ in g)),median_y_delta_m=float(np.median([x['y_delta'] for _,_,x in g])),median_vy_delta_mps=float(np.median([x['vy_delta'] for _,_,x in g])),median_margin_gain_m=float(np.median([x['margin_gain'] for _,_,x in g])),median_displacement_ratio=float(np.median([x['ratio'] for _,_,x in g])),y_q10_q90_m=np.quantile([x['y_delta'] for _,_,x in g],[.1,.9]).tolist())
        return dict(snapshots=len(ss),complete=len(good),new_adverse=adverse,positive=sum(x['y_delta']>0 for x in values),meaningful_margin=sum(x['margin_gain']>=MIN_EFFECT for x in values),all=stats(good),loaded_le2=stats([x for x in good if x[1]['start'][F['loaded']]<=2]),loaded_ge3=stats([x for x in good if x[1]['start'][F['loaded']]>=3]))
    for surf in ('flat','obstacle'):
        allr=[r for r in rows if r['surface']==surf];rr=[r for r in allr if r['arm']=='frozen'];by={}
        for d in ('all',*t.DOMAINS):
            sub=[r for r in rr if d=='all' or r['domain']==d];by[d]={str(h):group(sub,h) for h in DUR}
        result['surfaces'][surf]=dict(arms={a:t.metric([r for r in allr if r['arm']==a]) for a in sorted(set(r['arm'] for r in allr))},groups=by)
    return result

def choose(q):
    # Minimal practical benefit: one-sided inward margin gain >=1 cm
    # in 70% of complete comparisons per domain, no new adverse, coverage
    # >=80%, >=6 complete states in each. Shortest qualifying duration.
    by=q['surfaces']['obstacle']['groups']
    for h in DUR:
        if all((s:=by[d][str(h)])['complete']>=6 and s['complete']>=.8*s['snapshots'] and s['meaningful_margin']>=.7*s['complete'] and s['new_adverse']==0 for d in t.DOMAINS):return h
    return 0

def save(out,stage,rows):
    for i in range(0,len(rows),4):
        p=out/f'{stage}_{i//4:03d}.json.xz';p.write_bytes(lzma.compress(json.dumps(rows[i:i+4],separators=(',',':'),allow_nan=False).encode(),preset=3));assert p.stat().st_size<900000
    q=summarize(rows);o.write(out/f'{stage}_summary.json',q);return q

def tasks(cache,ref,split,selected=0):
    return [(cache,ref,s,d,surf,a,split,selected) for d,ss in SEEDS[split].items() for s in ss for surf in ('flat','obstacle') for a in (('frozen','sustained') if surf=='obstacle' and split=='test' and selected else ('frozen',))]

def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    fit=t.batch(worker,tasks(cache,ref,'fit'),workers);save(out,'v109',fit)
    val=t.batch(worker,tasks(cache,ref,'validation'),workers);q=save(out,'v110',val);h=choose(q);o.write(out/'admission.json',dict(selected_ticks=h,rule='per obstacle domain >=6 complete, >=80% coverage, >=70% >=1cm inward margin gain, zero new adverse; choose shortest duration'))
    test=t.batch(worker,tasks(cache,ref,'test',h),workers);save(out,'v111',test);rr=[r for r in test if r['surface']=='obstacle'];o.write(out/'decision.json',dict(selected_ticks=h,decision=t.decision(rr,'sustained') if h else None,promoted=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=t.ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=6);a=p.parse_args();cache=t.ensure_assets(a.cache);ref=t.fetch_reference(cache/'rough_reference_v04');run(cache,ref,a.out,a.workers)
