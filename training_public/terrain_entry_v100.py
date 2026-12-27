# SPDX-License-Identifier: Apache-2.0
"""Native first-gap admission diagnostics and frozen independent validation.
Inspired by contact/stage separation in arXiv:2612.40524 and 2612.41209.
Not a reproduction, no weight training or hardware deployment. Original
v32 entry and v37 downstream physical contracts remain unchanged.
"""
import argparse,json,lzma
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np,mujoco,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v21,terrain_corridor_route_v27 as v27,terrain_second_handoff_v37 as v37,terrain_first_gap_v30 as v30,terrain_supported_continuation_v14 as v14,terrain_success_selector_v32 as v32
from training_public.terrain_motion_model_v11 import yaw,rot,LO,HI
from training_public.terrain_envelope_v10 import digest
FLAT_ARMS=('old_pd','cruise_pd','capture_hysteresis')
ENTRY_ARMS=('frozen','pre_pose','pre_pose_support')
DOMAINS=('nominal','low_friction','mass_high','combined')
FLAT_SEEDS={'dev':list(range(100000,100006)),'test':list(range(100100,100108))}
ENTRY_SEEDS={'dev':{d:list(range(101000+20*i,101004+20*i)) for i,d in enumerate(DOMAINS)},'test':{d:list(range(102000+20*i,102008+20*i)) for i,d in enumerate(DOMAINS)}}
FLAT_BUDGET=650;DIST=3.25;RADIUS=.18;HOLD=15
C=dict(horizon=.18,pre_distance=.52,min_margin=.035,yaw_rate_cap=.15,lateral_cap=.075,root_margin=.008,min_loaded=3,max_slip=.22,max_nonfoot=8.,min_upright=.92)
TRACE=('time','x','y','yaw','yawrate','vx','vy','upright','actual_margin','projected_margin','loaded_feet','max_slip','nonfoot','support_margin','eligible','active','base_cmd_x','base_cmd_y','base_cmd_yaw','new_cmd_x','new_cmd_y','new_cmd_yaw')

def hull_margin(points,query):
    """Signed distance to convex hull of loaded foot centers; null if <3 distinct points."""
    p=sorted(set(tuple(map(float,x)) for x in points));q=np.asarray(query,float)
    if len(p)<3:return None
    cross=lambda a,b,c:(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower=[];upper=[]
    for item,chain in ((p,lower),(p[::-1],upper)):
        for x in item:
            while len(chain)>=2 and cross(chain[-2],chain[-1],x)<=0:chain.pop()
            chain.append(x)
    poly=np.asarray(lower[:-1]+upper[:-1]);
    if len(poly)<3:return None
    z=np.roll(poly,-1,axis=0)-poly;t=q-poly
    return float(np.min((z[:,0]*t[:,1]-z[:,1]*t[:,0])/np.linalg.norm(z,axis=1)))

def prediction(lo,hi,vy,w,horizon=C['horizon']):
    # Conservative approximation of yaw-expanded lateral bounding box over
    # one short horizon; measured footprint and velocities only.
    width=float(hi[0]-lo[0]);exp=.5*width*abs(np.sin(np.clip(w*horizon,-.5,.5)))
    return float(lo[1]+vy*horizon-exp),float(hi[1]+vy*horizon+exp)

def correction(cmd,psi,lo,hi,vy,w,eligible):
    if not eligible:return np.asarray(cmd).copy()
    plo,phi=prediction(lo,hi,vy,w);margin=min(plo-v30.LANE[0],v30.LANE[1]-phi)
    if margin>=C['min_margin']:return np.asarray(cmd).copy()
    mid=.5*(plo+phi);world=rot(psi)@np.asarray(cmd[:2]);beta=float(np.clip((C['min_margin']-margin)/.055,0,1))
    # Preserve forward demand and the frozen entry/hold decision; adjust
    # lateral and yaw command only within original limits. No teleport.
    desired=v27.project_velocity(3.2*(v30.CENTER-mid)-.35*vy,lo,hi,v30.LANE,horizon=.18,reserve=.025)
    world[1]+=np.clip(desired-world[1],-C['lateral_cap']*beta,C['lateral_cap']*beta)
    turn=float(cmd[2]+np.clip(-.28*w,-C['yaw_rate_cap']*beta,C['yaw_rate_cap']*beta))
    return np.clip(np.r_[rot(psi).T@world,turn],LO,HI)

class Observer:
    def __init__(self,arm):self.arm=arm;self.trace=[]
    def wrap(self,e,c,n,move):
        if n!=1:return move(e,c,n)
        d=e.data;lo,hi,mid,margin=v30.state(e);psi=yaw(e);f,sl,nf,_=e.contact_probe.sample();loaded=f>5;N=int(np.sum(loaded));mx=float(max(sl[loaded],default=0.));sm=hull_margin(d.geom_xpos[e.foot_ids[loaded],:2],d.qpos[:2])
        plo,phi=prediction(lo,hi,float(d.qvel[1]),float(d.qvel[5]));pm=min(plo-v30.LANE[0],v30.LANE[1]-phi)
        world=rot(psi)@np.asarray(c[:2]);
        # Only before the first actual obstacle face; no post-entry lane bias
        # such as v36 and no intervention on hold, terminal or reverse commands.
        basic=bool(v30.FACE_X-C['pre_distance']<=hi[0]<v30.FACE_X and world[0]>.30 and abs(psi)<.22 and d.xmat[e.base,8]>.85 and not e.numeric_invalid)
        support=bool(N>=C['min_loaded'] and sm is not None and sm>=C['root_margin'] and mx<C['max_slip'] and nf<C['max_nonfoot'] and d.xmat[e.base,8]>=C['min_upright'])
        eligible=basic and (self.arm!='pre_pose_support' or support)
        new=correction(c,psi,lo,hi,float(d.qvel[1]),float(d.qvel[5]),eligible and self.arm!='frozen');active=bool(np.max(np.abs(new-c))>1e-12)
        self.trace.append([float(d.time),float(d.qpos[0]),float(d.qpos[1]),psi,float(d.qvel[5]),float(d.qvel[0]),float(d.qvel[1]),float(d.xmat[e.base,8]),margin,pm,N,mx,float(nf),sm,int(eligible),int(active),*map(float,c),*map(float,new)])
        return move(e,new,n)
    def receipt(self):
        z=self.trace;return dict(controls=len(z),eligible=sum(q[14] for q in z),active=sum(q[15] for q in z),min_predicted_margin=min((q[9] for q in z),default=None),min_support_margin=min((q[13] for q in z if q[13] is not None),default=None),trace=z)

def prefix(e,actor,observer):
    old=v14.move
    def wrapped(q,c,n=1):return observer.wrap(q,c,n,old)
    v14.move=wrapped
    try:return v32.first_prefix(e,actor)
    finally:v14.move=old

def flat(task):
    cache,ref,seed,domain,arm,split=task;torch.set_num_threads(1);e,setup=v27.make_course(cache,ref,seed,domain);d,m=e.data,e.model;qp=d.qpos.copy();qv=d.qvel.copy();ids=list(e.obs_ids)+list(e.terrain_ids)
    m.geom_pos[ids,2]=-2.;mujoco.mj_setConst(m,d);d.qpos[:]=qp;d.qvel[:]=qv;mujoco.mj_forward(m,d)
    setup=setup|{'disabled_geometry':sorted(map(int,ids)),'state_after':digest(np.r_[d.qpos,d.qvel])};e.max_edge=0.;e.peak_force=0.;e.substeps=0;e.course_phase='FLAT';start=d.qpos[:2].copy();goal=start[0]+DIST;status='TIMEOUT';stable=0;capture=False;trace=[]
    for k in range(FLAT_BUDGET):
        psi=yaw(e);err=float(goal-d.qpos[0]);vy=float(np.clip(-2.3*d.qpos[1]-.35*d.qvel[1],-.20,.20));vx=float(np.clip(1.8*err-.35*d.qvel[0],-.13,.42 if arm=='old_pd' else .50))
        if arm=='capture_hysteresis':
            if abs(err)<.09 or (err>0 and err-.18*max(0.,d.qvel[0])<.075):capture=True
            if abs(err)>.16:capture=False
            if capture:vx=0.
            elif err>0:vx=float(np.clip(vx,.32,.50))
        cmd=np.clip(np.r_[rot(psi).T@np.array([vx,vy]),np.clip(-2.4*psi,-.6,.6)],LO,HI);st,row=v21.native(e,cmd,0)
        trace.append([*row,float(goal-d.qpos[0]),*cmd.tolist(),int(capture)])
        if st!='RUNNING':status=st;break
        if abs(goal-d.qpos[0])<RADIUS and abs(d.qpos[1])<RADIUS and row[5]<.12 and abs(row[4])<.2 and row[3]>.92:stable+=1
        else:stable=0
        if stable>=HOLD:status='SUCCESS';break
    return dict(seed=seed,domain=domain,terrain='fixed' if seed%2==0 else 'irregular',arm=arm,split=split,setup=setup,initial_xy=start.tolist(),status=status,success=status=='SUCCESS',final_xy=d.qpos[:2].tolist(),native_substeps=e.substeps,numeric_valid=not e.numeric_invalid,peak_obstacle_force_N=e.peak_force,peak_body_edge_m=e.max_edge,peak_total_normal_N=e.sample_peak_total_force,stable_controls=stable,trace=trace)

def entry(task):
    cache,ref,seed,domain,arm,split=task;torch.set_num_threads(1);obs=Observer(arm);actor=v32.load_actor(v37.WEIGHT)
    if split=='dev':
        e,setup=v27.make_course(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.;start=e.data.qpos[:2].copy();st,trace,cmd=prefix(e,actor,obs)
        r=dict(seed=seed,domain=domain,terrain='fixed' if seed%2==0 else 'irregular',setup=setup,initial_xy=start.tolist(),first_status=st,status=st,success=st=='SUCCESS',final_xy=e.data.qpos[:2].tolist(),native_substeps=e.substeps,numeric_valid=not e.numeric_invalid,peak_obstacle_force_N=e.peak_force,peak_body_edge_m=e.max_edge,peak_total_normal_N=e.sample_peak_total_force,first_feedback=e.first_v30_diag,first_trace=trace)
    else:r=v37.worker((cache,ref,seed,domain,'recovery'),first_arm=lambda e:prefix(e,actor,obs))
    r.update(arm=arm,split=split,entry=obs.receipt());return r

def metric(rows):
    return dict(n=len(rows),qualified=sum(r['success'] and r['numeric_valid'] for r in rows),first=sum(r.get('first_status')=='SUCCESS' and r['numeric_valid'] for r in rows),valid=sum(r['numeric_valid'] for r in rows),falls=sum('FALL' in r['status'] for r in rows),exits=sum('EXIT' in r['status'] for r in rows),contacts=sum('CONTACT' in r['status'] for r in rows),steps=sum(r['native_substeps'] for r in rows),active=sum(r.get('entry',{}).get('active',0) for r in rows),active_routes=sum(r.get('entry',{}).get('active',0)>0 for r in rows),statuses=dict(Counter(r['status'] for r in rows)))

def summarize(rows):
    table={};pairs={}
    for r in rows:pairs.setdefault((r['split'],r['domain'],r['seed']),[]).append(r)
    for rr in pairs.values():assert all(r['setup']==rr[0]['setup'] and r['initial_xy']==rr[0]['initial_xy'] for r in rr)
    for split,d in sorted({(r['split'],r['domain']) for r in rows}):
        by={a:[r for r in rows if (r['split'],r['domain'],r['arm'])==(split,d,a)] for a in sorted({r['arm'] for r in rows if (r['split'],r['domain'])==(split,d)})};base=by['frozen'] if 'frozen' in by else by['old_pd'];q={a:metric(rr) for a,rr in by.items()}
        for a,rr in by.items():
            assert [r['seed'] for r in rr]==[r['seed'] for r in base]
            q[a]['lost']=sum(b['success'] and b['numeric_valid'] and not(r['success'] and r['numeric_valid']) for b,r in zip(base,rr));q[a]['gained']=sum(r['success'] and r['numeric_valid'] and not(b['success'] and b['numeric_valid']) for b,r in zip(base,rr))
        table[f'{split}/{d}']=q
    return dict(rows=len(rows),steps=sum(r['native_substeps'] for r in rows),valid=sum(r['numeric_valid'] for r in rows),table=table)

def choose(rows,arms):
    # Development only. Choose least risk, then most first/flat successes;
    # even if no variant qualifies, lock highest-ranked new arm for test.
    def key(a):
        m=metric([r for r in rows if r['arm']==a]);return (m['valid'],-m['falls']-m['contacts']-m['exits'],m['qualified'],m['active'],-arms.index(a))
    return max(arms[1:],key=key)

def save(out,stage,rows):
    for i in range(0,len(rows),12):
        p=out/f'{stage}_{i//12:03d}.json.xz';p.write_bytes(lzma.compress(json.dumps(rows[i:i+12],separators=(',',':'),allow_nan=False).encode(),preset=3));assert p.stat().st_size<900000
    q=summarize(rows);(out/f'{stage}_summary.json').write_text(json.dumps(q,indent=2)+'\n');return q

def batch(func,tasks,workers):
    with ProcessPoolExecutor(max_workers=workers) as p:
        rows=[]
        for r in p.map(func,tasks):rows.append(r);print('result',len(rows),r['split'],r['domain'],r['seed'],r['arm'],r['status'],flush=True)
    return rows

def decision(rows,selected):
    t=summarize(rows)['table'];b=sum(q['frozen']['qualified'] for q in t.values());c=sum(q[selected]['qualified'] for q in t.values());f0=sum(q['frozen']['first'] for q in t.values());f1=sum(q[selected]['first'] for q in t.values());checks={k:dict(retain=q[selected]['lost']==0,risk=all(q[selected][x]<=q['frozen'][x] for x in ('falls','contacts','exits')),numeric=q[selected]['valid']>=q['frozen']['valid'],first=q[selected]['first']>=q['frozen']['first']) for k,q in t.items()};return dict(selected=selected,goal=[b,c],first=[f0,f1],checks=checks,qualified=c>b and f1>f0 and all(all(x.values()) for x in checks.values()),promoted=False)

def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    fdev=batch(flat,[(cache,ref,s,'nominal',a,'dev') for s in FLAT_SEEDS['dev'] for a in FLAT_ARMS],workers);sel=choose(fdev,FLAT_ARMS)
    ftest=batch(flat,[(cache,ref,s,d,a,'test') for d in ('nominal','low_friction') for s in FLAT_SEEDS['test'] for a in ('old_pd',sel)],workers);save(out,'v100',fdev+ftest);(out/'flat_selection.json').write_text(json.dumps(dict(selected=sel,qualification='all 8 nominal test routes strict valid stable goal; same 650-control budget'))+'\n')
    dev=batch(entry,[(cache,ref,s,d,a,'dev') for d,ss in ENTRY_SEEDS['dev'].items() for s in ss for a in ENTRY_ARMS],workers);save(out,'v101',dev);sel=choose(dev,ENTRY_ARMS);(out/'entry_selection.json').write_text(json.dumps(dict(selected=sel,rule='development only; numeric, risk, success, active, fixed ordering'))+'\n')
    test=batch(entry,[(cache,ref,s,d,a,'test') for d,ss in ENTRY_SEEDS['test'].items() for s in ss for a in ('frozen',sel)],workers);save(out,'v102',test);(out/'v102_decision.json').write_text(json.dumps(decision(test,sel),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=6);a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04');run(cache,ref,a.out,a.workers)
