# SPDX-License-Identifier: Apache-2.0
"""Simulation-only matched gain perturbation at the native PD motor interface.
Inspired by Wang (arXiv:2612.40820), not a reproduction. The nominal policy
history, reference action, torque/speed limits and original risk stops remain
unchanged. Known-gain oracle is diagnostic, not deployable.
"""
import argparse, json, lzma
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v21, terrain_corridor_route_v27 as v27, terrain_second_handoff_v37 as v37
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public.terrain_envelope_v10 import digest
GAINS=(1.,.85,.7)
ARMS=('frozen','known_gain','measured_lead')
CAP=.10; LEAD=.25; DEAD=.045
SIMPLE={'dev':list(range(97000,97004)), 'test':list(range(97100,97106))}
COURSE={'test':list(range(97400,97408))}
TRACE=('time','x','y','upright','joint_mse','loaded_feet','max_loaded_slip','nonfoot_N','eligible','delta_max_rad')

def measured_delta(previous,target,q,eligible,loads):
    if previous is None or not eligible:return np.zeros(12)
    lag=previous-q;err=target-q
    # No extrapolation at reversals; only loaded joints, finite bounded correction.
    return np.where(np.repeat(loads>5,3)&(lag*err>0)&(np.abs(lag)>=DEAD),np.clip(LEAD*lag,-CAP,CAP),0.)

class Audit:
    def __init__(self,gain,arm):
        if gain not in GAINS or arm not in ARMS:raise ValueError('unknown arm or gain')
        self.gain=gain;self.arm=arm;self.previous=None;self.delta=np.zeros(12);self.trace=[];self.count=0;self.err2=0.;self.sat=0;self.changed=0;self.max_delta=0.;self.max_torque=0.;self.phases=Counter();self.error_phase=Counter();self.sat_phase=Counter()
    def begin(self,e,target):
        d=e.data;lo,hi=e.envelope.bounds(d);load,slip,nf,_=e.contact_probe.sample();q=d.qpos[e.qa].copy();up=float(d.xmat[e.base,8]);margin=.8-max(abs(lo[1]),abs(hi[1]));ok=bool(up>=.92 and margin>=.04 and np.sum(load>5)>=2 and nf<8 and max(slip[load>5],default=0.)<.22 and not e.numeric_invalid)
        self.delta=measured_delta(self.previous,target,q,ok,load) if self.arm=='measured_lead' else np.zeros(12)
        self.delta=np.clip(target+self.delta,e.lo_lim,e.hi_lim)-target;self.previous=target.copy()
        self.trace.append([float(d.time),float(d.qpos[0]),float(d.qpos[1]),up,float(np.mean((target-q)**2)),int(np.sum(load>5)),float(max(slip[load>5],default=0.)),float(nf),int(ok),float(np.max(np.abs(self.delta)))])
    def torque(self,e,target,kp,kd,nominal):
        d=e.data;q=d.qpos[e.qa];v=d.qvel[e.va];err=target-q
        delta=self.delta
        if self.arm=='known_gain':
            # Oracle upper bound: known simulator scale, bounded target lead.
            # This arm alone sees the perturbation value.
            delta=np.clip((1/self.gain-1)*err,-CAP,CAP);delta=np.clip(target+delta,e.lo_lim,e.hi_lim)-target
        mag=float(np.max(np.abs(delta)));self.max_delta=max(self.max_delta,mag);self.changed+=int(mag>1e-12)
        if self.gain==1. and mag==0.:return nominal
        return (kp*self.gain)*(err+delta)-kd*v
    def applied(self,e,target,tau,applied):
        err=float(np.sum((target-e.data.qpos[e.qa])**2));sat=int(np.sum(np.abs(tau-applied)>1e-8));self.err2+=err;self.sat+=sat;self.count+=12;self.max_torque=max(self.max_torque,float(np.max(np.abs(applied))));p=e.course_phase;self.phases[p]+=12;self.error_phase[p]+=err;self.sat_phase[p]+=sat
    def receipt(self):
        return dict(joint_samples=self.count,tracking_rmse_rad=float(np.sqrt(self.err2/max(1,self.count))),saturation_fraction=self.sat/max(1,self.count),corrected_substeps=self.changed,max_delta_rad=self.max_delta,max_applied_torque_Nm=self.max_torque,phase={p:dict(joint_samples=n,rmse_rad=float(np.sqrt(self.error_phase[p]/n)),saturation_fraction=self.sat_phase[p]/n) for p,n in self.phases.items()},trace=self.trace)

def simple(task,audit):
    cache,ref,seed,scene,domain,gain,arm=task
    e,setup=v27.make_course(cache,ref,seed,domain);d,m=e.data,e.model;qp=d.qpos.copy();qv=d.qvel.copy()
    # Stage 97/98 only: original strip geometry or flat ablation, no tall boxes.
    ids=list(e.obs_ids)+(list(e.terrain_ids) if scene=='flat' else [])
    m.geom_pos[ids,2]=-2.;mujoco.mj_setConst(m,d);d.qpos[:]=qp;d.qvel[:]=qv;mujoco.mj_forward(m,d)
    setup=setup|{'scene':scene,'disabled_geometry':sorted(int(i) for i in ids),'state_after':digest(np.r_[d.qpos,d.qvel])}
    e.motor_audit=audit;e.max_edge=0.;e.peak_force=0.;e.substeps=0;e.course_phase='SIMPLE';start=d.qpos[:2].copy();status='TIMEOUT';stable=0
    for k in range(480):
        psi=yaw(e);err=float(start[0]+3.25-d.qpos[0]);vx=float(np.clip(1.8*err-.35*d.qvel[0],-.13,.42));vy=float(np.clip(-2.3*d.qpos[1]-.35*d.qvel[1],-.20,.20));cmd=np.r_[rot(psi).T@np.array([vx,vy]),np.clip(-2.4*psi,-.6,.6)]
        st,row=v21.native(e,cmd,0)
        if st!='RUNNING':status=st;break
        if abs(err)<.18 and abs(d.qpos[1])<.18 and row[5]<.12 and abs(psi)<.2 and row[3]>.92:stable+=1
        else:stable=0
        if stable>=15:status='SUCCESS';break
    return dict(seed=seed,domain=domain,terrain='fixed' if seed%2==0 else 'irregular',scene=scene,setup=setup,initial_xy=start.tolist(),status=status,success=status=='SUCCESS',final_xy=d.qpos[:2].tolist(),native_substeps=e.substeps,numeric_valid=not e.numeric_invalid,peak_obstacle_force_N=e.peak_force,peak_body_edge_m=e.max_edge,peak_total_normal_N=e.sample_peak_total_force)

def worker(task):
    cache,ref,seed,scene,domain,gain,arm=task;torch.set_num_threads(1);audit=Audit(gain,arm)
    if scene=='full':
        orig=v27.make_course
        def make(*args):
            e,setup=orig(*args);e.motor_audit=audit;return e,setup
        v27.make_course=make
        try:r=v37.worker((cache,ref,seed,domain,'recovery'),first_arm='v32_lower')
        finally:v27.make_course=orig
    else:r=simple(task,audit)
    r.update(scene=scene,arm=arm,gain=gain,motor=audit.receipt());return r

def metric(rows):
    return dict(n=len(rows),success=sum(r['success'] and r['numeric_valid'] for r in rows),valid=sum(r['numeric_valid'] for r in rows),first_pass=sum(r.get('first_status')=='SUCCESS' for r in rows),falls=sum('FALL' in r['status'] for r in rows),contacts=sum('CONTACT' in r['status'] for r in rows),exits=sum('EXIT' in r['status'] for r in rows),steps=sum(r['native_substeps'] for r in rows),mean_route_rmse_rad=float(np.mean([r['motor']['tracking_rmse_rad'] for r in rows])),mean_saturation_fraction=float(np.mean([r['motor']['saturation_fraction'] for r in rows])),changed_substeps=sum(r['motor']['corrected_substeps'] for r in rows),statuses=dict(Counter(r['status'] for r in rows)))

def tasks(cache,ref,stage):
    if stage=='v97':return [(cache,ref,s,sc,'nominal',g,a) for s in SIMPLE['dev'] for sc in ('flat','strip') for g in GAINS for a in ARMS[:2]]
    if stage=='v98':return [(cache,ref,s,sc,'nominal',g,a) for s in SIMPLE['test'] for sc in ('flat','strip') for g in GAINS for a in ARMS]
    if stage=='v99':return [(cache,ref,s,'full',d,g,a) for s in COURSE['test'] for d in ('nominal','low_friction') for g in GAINS for a in ARMS]
    raise ValueError(stage)

def summarize(rows,stage):
    groups={}
    for r in rows:groups.setdefault((r['scene'],r['domain'],r['seed'],r['gain']),[]).append(r)
    for rr in groups.values():
        assert all(r['setup']==rr[0]['setup'] and r['initial_xy']==rr[0]['initial_xy'] for r in rr)
        for r in rr:
            assert r['native_substeps']*12==r['motor']['joint_samples']
            assert r['motor']['max_applied_torque_Nm']<=23.5+1e-8 and r['motor']['max_delta_rad']<=CAP+1e-8
    table={}
    for sc,d,g in sorted({(r['scene'],r['domain'],r['gain']) for r in rows}):
        a={a:[r for r in rows if (r['scene'],r['domain'],r['gain'],r['arm'])==(sc,d,g,a)] for a in ARMS};a={k:v for k,v in a.items() if v};base=a['frozen'];q={k:metric(v) for k,v in a.items()}
        for k,v in a.items():
            assert [r['seed'] for r in base]==[r['seed'] for r in v]
            q[k]['success_lost']=sum(b['success'] and b['numeric_valid'] and not(r['success'] and r['numeric_valid']) for b,r in zip(base,v));q[k]['success_gained']=sum(r['success'] and r['numeric_valid'] and not(b['success'] and b['numeric_valid']) for b,r in zip(base,v))
        table[f'{sc}/{d}/{g}']=q
    return dict(stage=stage,arms=ARMS,gains=GAINS,cap=CAP,lead=LEAD,deadband=DEAD,trace_fields=TRACE,routes=len(rows),native_substeps=sum(r['native_substeps'] for r in rows),table=table,promoted=False)

def run(cache,ref,out,stage,workers):
    out.mkdir(parents=True,exist_ok=True);ts=tasks(cache,ref,stage)
    with ProcessPoolExecutor(max_workers=workers) as p:
        rows=[]
        for r in p.map(worker,ts):
            rows.append(r);print(stage,len(rows),r['seed'],r['scene'],r['domain'],r['gain'],r['arm'],r['status'],flush=True)
    for i in range(0,len(rows),12):
        (out/f'{stage}_{i//12:03d}.json.xz').write_bytes(lzma.compress(json.dumps(rows[i:i+12],separators=(',',':'),allow_nan=False).encode(),preset=3))
    report=summarize(rows,stage);(out/f'{stage}_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=6);p.add_argument('--stage',choices=('v97','v98','v99','all'),default='all');a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    for stage in ('v97','v98','v99') if a.stage=='all' else (a.stage,):run(cache,ref,a.out,stage,a.workers)
