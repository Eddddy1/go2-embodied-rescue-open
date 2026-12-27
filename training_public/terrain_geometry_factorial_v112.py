# SPDX-License-Identifier: Apache-2.0
"""2x2 geometry-factorial diagnosis of frozen Go2 course control.
Ablations are fixture mutations before the first native step, not policies
or claims of original-course performance. Same normal-origin seed, motion
contract, frozen v32/v37 and all existing physical/terminal checks.
"""
import argparse,json,lzma
from pathlib import Path
import mujoco,numpy as np,torch
from training_public import terrain_counterfactual_v106 as c
from training_public import terrain_terminal_capture_v33 as v33
from training_public.terrain_v02 import RAY_GROUP,RAY_DOWN
t,v27,v32,v37,v14=c.t,c.v27,c.v32,c.v37,c.v14
ARMS=('original','strips_only','boxes_only','flat')
SEEDS={s:{d:list(range(b+20*i,b+20*i+n)) for i,d in enumerate(t.DOMAINS)}
       for s,b,n in [('design',112000,2),('validation',113000,3),('test',114000,4)]}
F={k:i for i,k in enumerate(v33.OBS_FIELDS)}
def rays(e,positions):
    out=[]
    for xy in positions:
        origin=np.r_[xy,2.];hit=np.array([-1],np.int32)
        dist=mujoco.mj_ray(e.model,e.data,origin,RAY_DOWN,RAY_GROUP,True,-1,hit)
        out.append(dict(xy=list(map(float,xy)),hit=int(hit[0]),top_m=None if dist<0 else float(origin[2]-dist)))
    return out
def geometry(e,setup,arm):
    m,d=e.model,e.data;box=sorted(map(int,e.obs_ids));strip=sorted(map(int,e.terrain_ids));ids=box+strip;pos=m.geom_pos[ids].copy();size=m.geom_size[ids].copy();quat=m.geom_quat[ids].copy()
    before=c.state(e);initial=c.digest(before);r0=rays(e,pos[:,:2]);off=sorted((box if arm in ('strips_only','flat') else [])+(strip if arm in ('boxes_only','flat') else []))
    # Compute original world shape footprint from the actual reset geometry,
    # before disabling anything; later stages are relative to these bounds.
    footprint=[]
    for i in ids:
        R=d.geom_xmat[i].reshape(3,3);ext=np.abs(R)@m.geom_size[i]
        footprint.append(dict(id=i,kind='box' if i in box else 'strip',lo=(d.geom_xpos[i]-ext).tolist(),hi=(d.geom_xpos[i]+ext).tolist()))
    if off:
        m.geom_pos[off,2]=-2.;mujoco.mj_setConst(m,d);mujoco.mj_setState(m,d,before,c.STATE);mujoco.mj_forward(m,d);mujoco.mj_setState(m,d,before,c.STATE)
    after=c.state(e);assert np.array_equal(before,after),'initial integration state drift'
    r1=rays(e,pos[:,:2]);assert not any(x['hit'] in off for x in r1)
    kept=[i for i in ids if i not in off];ix=[ids.index(i) for i in kept]
    assert np.array_equal(m.geom_pos[kept],pos[ix]) and np.array_equal(m.geom_size[ids],size) and np.array_equal(m.geom_quat[ids],quat)
    audit=dict(arm=arm,box_ids=box,strip_ids=strip,disabled_ids=off,initial_integration_sha256=initial,after_integration_sha256=c.digest(after),original_pos=pos.tolist(),final_pos=m.geom_pos[ids].tolist(),original_size=size.tolist(),original_quat=quat.tolist(),footprint=footprint,center_rays_before=r0,center_rays_after=r1)
    return setup|{'factorial':audit}
def observer_summary(r):
    first=r.get('first_measure',{});z=first.get('last')
    if not z:return {}
    geom=r['setup']['factorial'];off=set(geom['disabled_ids']);lo=z['lo_x'];hi=z['hi_x']
    def overlap(p):return lo<=p['hi'][0] and hi>=p['lo'][0]
    objects=[p for p in geom['footprint'] if overlap(p)]
    trace=np.asarray(first.get('trace',[]))
    qualifying=[]
    for row in trace:
        # Relative to original first-box x span, whether removed or present.
        if row[F['hi_x']]>=v33.FACE_X and row[F['lo_x']]<=v33.FACE_REAR:qualifying.append(row)
    a=np.asarray(qualifying)
    return dict(first_stop_relative_to_original_box='before' if hi<v33.FACE_X else 'after' if lo>v33.FACE_REAR else 'overlap',original_x_overlap_ids=[p['id'] for p in objects],retained_x_overlap_ids=[p['id'] for p in objects if p['id'] not in off],retained_box_overlap=any(p['kind']=='box' and p['id'] not in off for p in objects),retained_strip_overlap=any(p['kind']=='strip' and p['id'] not in off for p in objects),first_overlap_controls=len(a),overlap_mean_abs_vy=float(np.mean(abs(a[:,F['vy']]))) if len(a) else None,overlap_peak_nonfoot_N=float(np.max(a[:,F['nonfoot_N']])) if len(a) else None,overlap_mean_max_slip=float(np.mean(a[:,F['max_slip']])) if len(a) else None,overlap_low_support_fraction=float(np.mean(a[:,F['loaded_feet']]<=2)) if len(a) else None,overlap_min_outer_margin=float(np.min(.8+a[:,F['lo_y']])) if len(a) else None)

def worker(task):
    cache,ref,seed,domain,arm,split=task;torch.set_num_threads(1);actor=v32.load_actor(v37.WEIGHT)
    old=v27.make_course;original_observer=v33.observed_prefix
    def make(cache,ref,seed,domain):
        e,setup=old(cache,ref,seed,domain);return e,geometry(e,setup,arm)
    def observed(e,fn,detail=False):return original_observer(e,fn,True)
    v27.make_course=make;v33.observed_prefix=observed
    try:
        if split=='design':
            e,setup=make(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.;origin=e.data.qpos[:2].copy();st,tr,_=observed(e,lambda q:v32.first_prefix(q,actor))
            r=dict(seed=seed,domain=domain,terrain='fixed' if seed%2==0 else 'irregular',setup=setup,initial_xy=origin.tolist(),first_status=st,status=st,success=st=='SUCCESS',numeric_valid=not e.numeric_invalid,native_substeps=e.substeps,final_xy=e.data.qpos[:2].tolist(),peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,peak_total_normal_N=e.sample_peak_total_force,first_feedback=e.first_v30_diag,first_trace=tr,first_measure=e.v33_measure)
        else:r=v37.worker((cache,ref,seed,domain,'recovery'),first_arm='v32_lower',detail=True)
    finally:v27.make_course=old;v33.observed_prefix=original_observer
    r.update(arm=arm,split=split,factorial_observation=observer_summary(r));return r

def groups(rows):
    by={}
    for r in rows:by.setdefault((r['seed'],r['domain']),{})[r['arm']]=r
    for key,q in by.items():
        assert set(q)==set(ARMS)
        base=q['original'];b=base['setup']['factorial']
        for a,r in q.items():
            f=r['setup']['factorial'];assert {k:v for k,v in r['setup'].items() if k!='factorial'}=={k:v for k,v in base['setup'].items() if k!='factorial'}
            assert f['initial_integration_sha256']==b['initial_integration_sha256']==f['after_integration_sha256']
            assert r['initial_xy']==base['initial_xy'] and f['original_pos']==b['original_pos'] and f['original_size']==b['original_size'] and f['original_quat']==b['original_quat']
    return by
def contrasts(q,metric):
    result={}
    def success(r):
        return int(r['numeric_valid'] and (r['first_status']=='SUCCESS' if metric=='first' else r['success']))
    def summarize(pairs):
        if not pairs:return None
        arr=np.array([[success(r[a]) for a in ARMS] for r in pairs],int)
        # Effect is improvement when a collider family is disabled.
        # Interaction = original - strips only - boxes only + flat.
        v=arr[:,0]-arr[:,1]-arr[:,2]+arr[:,3];s0=arr[:,2]-arr[:,0];s1=arr[:,3]-arr[:,1];b0=arr[:,1]-arr[:,0];b1=arr[:,3]-arr[:,2]
        def desc(x):return dict(mean=float(np.mean(x)),positive=int(np.sum(x>0)),negative=int(np.sum(x<0)),zero=int(np.sum(x==0)))
        return dict(n=len(arr),success={a:int(arr[:,i].sum()) for i,a in enumerate(ARMS)},remove_strips_boxes_present=desc(s0),remove_strips_boxes_absent=desc(s1),remove_boxes_strips_present=desc(b0),remove_boxes_strips_absent=desc(b1),interaction=desc(v))
    for d in ('all',*t.DOMAINS):
        pairs=[p for (_,dom),p in q.items() if d=='all' or dom==d]
        result[d]=dict(all=summarize(pairs),common_valid=summarize([p for p in pairs if all(r['numeric_valid'] for r in p.values())]))
    return result
def summarize(rows):
    by=groups(rows);out=dict(routes=len(rows),steps=sum(r['native_substeps'] for r in rows),valid=sum(r['numeric_valid'] for r in rows),pairs=len(by),first=contrasts(by,'first'),arms={})
    if rows[0]['split']!='design':out['goal']=contrasts(by,'goal')
    for a in ARMS:
        rr=[r for r in rows if r['arm']==a];fail=[r for r in rr if r['first_status']!='SUCCESS' and r['numeric_valid']];factors=[r['factorial_observation'] for r in rr if r['numeric_valid'] and r['factorial_observation']['first_overlap_controls']>0]
        out['arms'][a]=dict(metrics=t.metric(rr),first_fail_stage={s:sum(r['factorial_observation']['first_stop_relative_to_original_box']==s for r in fail) for s in ('before','overlap','after')},first_fail_retained_x_overlap=dict(box=sum(r['factorial_observation']['retained_box_overlap'] for r in fail),strip=sum(r['factorial_observation']['retained_strip_overlap'] for r in fail)),overlap_scenes=len(factors),overlap_scene_mean={k:float(np.mean([x[k] for x in factors])) if factors else None for k in ('overlap_mean_abs_vy','overlap_peak_nonfoot_N','overlap_mean_max_slip','overlap_low_support_fraction','overlap_min_outer_margin')})
    return out
def save(out,stage,rows):
    for i in range(0,len(rows),4):
        p=out/f'{stage}_{i//4:03d}.json.xz';p.write_bytes(lzma.compress(json.dumps(rows[i:i+4],separators=(',',':'),allow_nan=False).encode(),preset=3));assert p.stat().st_size<900000
    q=summarize(rows);c.o.write(out/f'{stage}_summary.json',q);return q
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    for stage,split in [('v112','design'),('v113','validation'),('v114','test')]:
        rows=t.batch(worker,[(cache,ref,s,d,a,split) for d,ss in SEEDS[split].items() for s in ss for a in ARMS],workers);save(out,stage,rows)
    c.o.write(out/'decision.json',dict(scope='factorial diagnostic only; modifications to geometry not controllers',promoted=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=t.ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=6);a=p.parse_args();cache=t.ensure_assets(a.cache);ref=t.fetch_reference(cache/'rough_reference_v04');run(cache,ref,a.out,a.workers)
