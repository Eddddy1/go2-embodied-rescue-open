# SPDX-License-Identifier: Apache-2.0
"""Offline, known-action candidate screening on fresh native first-gap snapshots.
All candidate plans depend ONLY on the preceding two issued joint targets, not
future trajectory targets. Fixed native guards and rank functions; no actor
training/intervention or use of inherited world-risk logits.
"""
import argparse,hashlib,io,json,lzma,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_response_world_v28 as v28
from training_public import terrain_residual_world_v25 as v25
from training_public import terrain_joint_world_v31 as v31
H=8;K=3;OFFSET=.08;NPLAN=9;DT=.02
SEEDS={s:{d:list(range(base+20*i,base+20*i+(4 if d=='low_friction' else 2))) for i,d in enumerate(v28.v21.DOMAINS)} for s,base in [('dev',34100),('test',34400)]}
BOXES=v28.v21.BOXES
MODELS=('geometry','cv','v25','v31')
class Recorder(v28.DenseRecorder):
    pass

def select(e):
    """At most four distinct recorded states/course. Selection uses only
    actual snapshot observations, not candidate branch outcomes or later
    unperturbed route success. Prefer 3 x zones plus smallest outer margin."""
    cand=[]
    for s in e.snaps:
        k=s['control']
        if k<2 or not np.all(np.asarray(e.elapsed[k-2:k])==v28.DECIMATION):continue
        if not (.55<=s['x']<=1.92):continue
        v25.restore(e,s);f=v28.w24.features(e)
        if f[41]<.75 or f[2]<.22 or np.max(np.abs(f[39:41]))>.8:continue
        margin=.8-np.max(np.abs(f[39:41]))
        cand.append((s,float(margin)))
    chosen=[]
    for lo,hi in ((.55,1.),(1.,1.4),(1.4,1.92)):
        z=[q for q in cand if lo<=q[0]['x']<hi]
        if z:chosen.append(min(z,key=lambda q:(q[1],q[0]['control']))[0])
    if cand:
        z=[q for q in cand if q[0]['control'] not in {s['control'] for s in chosen}]
        if z:chosen.append(min(z,key=lambda q:(q[1],q[0]['control']))[0])
    return sorted(chosen,key=lambda s:s['control'])

def plans(prev,lo,hi):
    """Two past targets; damped extrapolation, clipped to +/-0.10 rad
    from most recent, then pre-fixed +/- thigh offset. No feedback."""
    prev=np.asarray(prev,np.float64);assert prev.shape==(2,12)
    last=prev[-1];slope=np.clip(last-prev[-2],-.035,.035)
    dt=np.minimum(np.arange(1,H+1)*.5,2.5)
    baseline=last[None]+dt[:,None]*slope[None]
    baseline=last+np.clip(baseline-last,-.10,.10)
    result=[baseline.copy()]
    ramp=np.minimum(np.arange(1,H+1)/2.,1.)
    for leg in range(4):
        for sign in (-1,1):
            a=baseline.copy();a[:,3*leg+1]+=sign*OFFSET*ramp;result.append(a)
    req=np.asarray(result)
    return req,np.clip(req,lo,hi)

def branch(e,s,requested,targets):
    v25.restore(e,s);states=[v28.w24.features(e)];el=[];normal=[];edge=[];sat=[];st='RUNNING'
    for a in targets:
        st,n,p,b,q=v28.motor(e,a);states.append(v28.w24.features(e));el.append(n);normal.append(p);edge.append(b);sat.append(q)
        if st!='RUNNING':break
    return dict(state=np.asarray(states,np.float32),elapsed=np.asarray(el,np.int16),normal_N=np.asarray(normal),edge_m=np.asarray(edge),torque_saturation=np.asarray(sat,np.int16),status=st)

def collect_one(item):
    cache,ref,seed,domain,arm=item;torch.set_num_threads(1);holder=[];old=v28.v21.CourseProbe
    class R(Recorder):
        def __init__(self,*a,**k):super().__init__(*a,**k);holder.append(self)
    v28.v21.CourseProbe=R
    try:r=v28.v21.worker(item)
    finally:v28.v21.CourseProbe=old
    e=holder[0];setup=r['setup'];gid=e.terrain_ids[2]
    co=np.array([setup['friction_scale'],setup['mass_scale'],setup['strip_height_scale'],*e.model.geom_pos[gid,:2],*e.model.geom_size[gid,:2]],np.float32)
    data=[];actions=np.asarray(e.actions)
    if r['numeric_valid']:
        for s in select(e):
            k=s['control'];prev=actions[k-2:k].astype(np.float64)
            req,targ=plans(prev,e.lo_lim,e.hi_lim)
            start=time.perf_counter();rr=[branch(e,s,q,a) for q,a in zip(req,targ)];seconds=time.perf_counter()-start
            assert all(np.array_equal(rr[0]['state'][0],x['state'][0]) for x in rr)
            data.append(dict(seed=seed,domain=domain,control=k,x=s['x'],integration=s['integration'],reference_last=s['reference_last'],last=s['last'],cmd=s['cmd'],condition=co,previous=prev,lo=e.lo_lim.copy(),hi=e.hi_lim.copy(),requested=req,action=targ,branches=rr,native_seconds=seconds))
    return r,data

def collect(cache,ref,split,workers):
    tasks=[(cache,ref,n,d,'baseline') for d,ss in SEEDS[split].items() for n in ss]
    courses=[];groups=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r,z in pool.map(collect_one,tasks):
            courses.append(r);groups.extend(z);print(split,r['seed'],r['status'],len(z),flush=True)
    return courses,groups

def signed_box_gap(states):
    sep=[]
    for x,y,hx,hy,hz in BOXES:
        sep.append(np.max(np.stack((x-hx-states[...,38],states[...,37]-(x+hx),y-hy-states[...,40],states[...,39]-(y+hy)),-1),-1))
    return np.min(np.stack(sep,-1),-1)

def rank_values(s):
    """Continuous native-feature proxies, not risk-logit calibration."""
    edge=np.max(np.abs(s[...,39:41]),axis=(-1,-2))
    upright=np.min(s[...,41],axis=-1);height=np.min(s[...,2],axis=-1)
    gap=np.min(signed_box_gap(s),axis=-1)
    nonfoot=np.max(s[...,62],axis=-1)
    dx=s[...,-1,0]-s[...,0,0]
    # Unitless hazard severity; threshold zero means predicted conservative
    # near-boundary, geometric overlap, tilt/height or nonfoot contact proxy.
    risk=np.maximum.reduce(((edge-.78)/.02,(.80-upright)/.25,(.21-height)/.02,(.015-gap)/.04,(nonfoot-np.log1p(5.))/3.))
    utility=dx-.12*np.maximum(risk,0)
    return risk,utility

def infer(m,initial,targets,c):
    s=np.repeat(initial[None],NPLAN,axis=0);co=np.repeat(c[None],NPLAN,axis=0);chain=[s.copy()]
    for h in range(H):
        if m=='geometry':z=s.copy()
        elif m=='cv':z=v25.integ(torch.as_tensor(s),torch.as_tensor(s[:,19:37])).numpy()
        else:z=m.predict(s,targets[:,h],co)[0]
        s=z;chain.append(s.copy())
    return np.stack(chain,axis=1)

def actual_labels(g):
    b=g['branches'];safe=np.array([q['status']=='RUNNING' and len(q['elapsed'])==H and np.all(q['elapsed']==v28.DECIMATION) for q in b])
    dx=np.array([q['state'][-1,0]-q['state'][0,0] for q in b])
    edge=np.array([max(np.max(np.abs(q['state'][0,39:41])),max(q['edge_m'])) for q in b])
    useful=safe&(dx>=.02)&(edge<=.79)&np.array([q['state'][-1,41]>=.85 for q in b])
    return safe,useful,dx

def score(groups):
    torch.set_num_threads(1);models={'geometry':'geometry','cv':'cv','v25':v25.load_model(ROOT/'models/terrain_residual_world_v25.npz'),'v31':v31.load_model(ROOT/'models/terrain_joint_world_joint_v31.npz')}
    records={k:[] for k in models}
    timing={k:0. for k in models}
    for g in groups:
        init=g['branches'][0]['state'][0];safe,useful,dx=actual_labels(g)
        for k,model in models.items():
            t=time.perf_counter();pred=infer(model,init,g['action'],g['condition']);risk,utility=rank_values(pred);timing[k]+=time.perf_counter()-t
            if not np.isfinite(pred).all():raise ValueError('nonfinite model prediction')
            # deterministic stable tie-break by predeclared candidate index
            top=np.argsort(-risk,kind='stable')[:K];choice=int(np.argmax(utility))
            errors=[]
            for i,q in enumerate(g['branches']):
                count=int(np.sum(q['elapsed']==v28.DECIMATION))
                if count:
                    true=q['state'][1:count+1];p=pred[i,1:count+1]
                    errors.append(dict(n=count,xy=float(np.abs(p[:,:2]-true[:,:2]).mean()),edge=float(np.abs(np.max(np.abs(p[:,39:41]),1)-np.max(np.abs(true[:,39:41]),1)).mean()),upright=float(np.abs(p[:,41]-true[:,41]).mean()),log_nonfoot=float(np.abs(p[:,62]-true[:,62]).mean()),load_accuracy=float(np.mean((p[:,42:62:5]>np.log(6.))==(true[:,42:62:5]>np.log(6.))))))
            records[k].append(dict(seed=g['seed'],control=g['control'],domain=g['domain'],safe=safe.tolist(),useful=useful.tolist(),progress=dx.tolist(),risk=risk.tolist(),utility=utility.tolist(),top_risk=top.tolist(),choice=choice,errors=errors))
    return records,timing

def aggregate(rows):
    n=len(rows);risks=sum(sum(not x for x in q['safe']) for q in rows);tp=sum(sum(not q['safe'][i] for i in q['top_risk']) for q in rows);useful=sum(any(q['useful']) for q in rows)
    chosen_safe=sum(q['safe'][q['choice']] for q in rows);chosen_useful=sum(q['useful'][q['choice']] for q in rows)
    regret=[];regret_safe=[];errors=[e for q in rows for e in q['errors']]
    for q in rows:
        good=[p for p,s in zip(q['progress'],q['safe']) if s]
        if good:
            # A failed plan receives no progress credit; retain unsafe choice
            # count separately, and report conditional safe-only regret too.
            val=q['progress'][q['choice']] if q['safe'][q['choice']] else 0.
            regret.append(max(0.,max(good)-val))
            if q['safe'][q['choice']]:regret_safe.append(max(good)-val)
    total=sum(e['n'] for e in errors)
    return dict(groups=n,plans=n*NPLAN,actual_risks=risks,risk_tp_topk=tp,risk_topk_recall=tp/risks if risks else None,risk_topk_precision=tp/(n*K) if n else None,oracle_useful_groups=useful,chosen_safe=chosen_safe,chosen_useful=chosen_useful,useful_capture=chosen_useful/useful if useful else None,oracle_safe_groups=len(regret),mean_progress_regret_m=float(np.mean(regret)) if regret else None,safe_choice_mean_regret_m=float(np.mean(regret_safe)) if regret_safe else None,completed_control_predictions=total,errors={k:sum(e[k]*e['n'] for e in errors)/total if total else None for k in ('xy','edge','upright','log_nonfoot','load_accuracy')})

def counts(courses,groups):
    b=[q for g in groups for q in g['branches']]
    return dict(courses=len(courses),numeric_courses=sum(r['numeric_valid'] for r in courses),course_substeps=sum(r['native_substeps'] for r in courses),groups=len(groups),plans=len(b),branch_substeps=sum(int(q['elapsed'].sum()) for q in b),statuses=dict(Counter(q['status'] for q in b)),torque_saturation=sum(int(np.sum(q['torque_saturation'])) for q in b),target_clip_count=sum(int(np.sum(abs(g['requested']-g['action'])>1e-10)) for g in groups),peak_normal_N=max(float(np.max(q['normal_N'])) for q in b),groups_per_domain=dict(Counter(g['domain'] for g in groups)))

def sha(b):return hashlib.sha256(b).hexdigest()
def pack(groups,root):
    root.mkdir(parents=True,exist_ok=False);entries=[];parts=[];buf=[];size=0
    def flush():
        nonlocal buf,size
        if not buf:return
        raw=b''.join(x for _,x in buf);z=lzma.compress(raw,preset=6);p=root/f'groups_{len(parts):02}.bin.xz';assert len(z)<900000;p.write_bytes(z);parts.append(dict(file=p.name,sha256=sha(z),raw_sha256=sha(raw)));offset=0
        for i,b in buf:entries[i].update(part=p.name,offset=offset,length=len(b),sha256=sha(b));offset+=len(b)
        buf=[];size=0
    for i,g in enumerate(groups):
        d={k:g[k] for k in ('integration','reference_last','last','cmd','condition','previous','lo','hi','requested','action')}
        for j,q in enumerate(g['branches']):
            for k in ('state','elapsed','normal_N','edge_m','torque_saturation'):d[f'{j}_{k}']=q[k]
        b=io.BytesIO();np.savez_compressed(b,**d);raw=b.getvalue()
        if size+len(raw)>840000:flush()
        entries.append({k:g[k] for k in ('seed','domain','control','x','native_seconds')}|{'statuses':[q['status'] for q in g['branches']]})
        buf.append((i,raw));size+=len(raw)
    flush();(root/'index.json').write_text(json.dumps(dict(parts=parts,entries=entries),indent=2))
def unpack(root):
    idx=json.loads((root/'index.json').read_text());blocks={}
    for p in idx['parts']:
        z=(root/p['file']).read_bytes();assert sha(z)==p['sha256'];raw=lzma.decompress(z);assert sha(raw)==p['raw_sha256'];blocks[p['file']]=raw
    groups=[]
    for e in idx['entries']:
        raw=blocks[e['part']][e['offset']:e['offset']+e['length']];assert sha(raw)==e['sha256']
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            g={k:e[k] for k in ('seed','domain','control','x','native_seconds')}
            g.update({k:z[k].copy() for k in ('integration','reference_last','last','cmd','condition','previous','lo','hi','requested','action')})
            g['branches']=[dict(status=s,**{k:z[f'{i}_{k}'].copy() for k in ('state','elapsed','normal_N','edge_m','torque_saturation')}) for i,s in enumerate(e['statuses'])]
        groups.append(g)
    return groups

def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False)
    report=dict(scope=__doc__,seeds=SEEDS,horizon=H,top_k=K,plans=NPLAN,offset_rad=OFFSET,split={},route_promotion=False)
    for split in SEEDS:
        courses,groups=collect(cache,ref,split,workers);pack(groups,out/split)
        (out/split/'courses.json.xz').write_bytes(lzma.compress(json.dumps(courses,separators=(',',':')).encode()))
        # Recompute rankings from the lossless restored data, with both
        # predictions and physical outcome available solely for evaluation.
        groups=unpack(out/split);rows,timing=score(groups)
        (out/split/'ranks.json.xz').write_bytes(lzma.compress(json.dumps(rows,separators=(',',':')).encode()))
        summary={m:{'all':aggregate(q),'domains':{d:aggregate([x for x in q if x['domain']==d]) for d in SEEDS[split]}} for m,q in rows.items()}
        report['split'][split]=dict(native=counts(courses,groups),ranking=summary,serial_inference_plus_ranking_seconds=timing,native_branch_seconds_sum=sum(g['native_seconds'] for g in groups))
        print(split,report['split'][split]['native'],{m:z['all'] for m,z in summary.items()},flush=True)
    # Strict screening gate, not a controller gate. Risk recall vs all
    # comparators, safe useful capture vs v25, no low-friction unsafe-choice
    # regression vs v25. Require actual risky and useful options.
    z=report['split']['test']['ranking'];v=z['v31']['all'];b=z['v25']['all'];f=z['v31']['domains']['low_friction'];fb=z['v25']['domains']['low_friction']
    report['screening_gate']=bool(v['actual_risks']>0 and v['oracle_useful_groups']>0 and all(v['risk_topk_recall']>=z[m]['all']['risk_topk_recall'] for m in ('geometry','cv','v25')) and v['chosen_safe']>=b['chosen_safe'] and v['chosen_useful']>=b['chosen_useful'] and v['mean_progress_regret_m']<=b['mean_progress_regret_m'] and f['chosen_safe']>=fb['chosen_safe'] and f['chosen_useful']>=fb['chosen_useful'])
    (out/'summary.json').write_text(json.dumps(report,indent=2));print('gate',report['screening_gate'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=2);a=p.parse_args();c=ensure_assets(a.cache);run(c,fetch_reference(c/'rough_reference_v04'),a.out,a.workers)
