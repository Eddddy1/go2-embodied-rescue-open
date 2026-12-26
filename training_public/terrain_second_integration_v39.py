# SPDX-License-Identifier: Apache-2.0
"""Fresh normal-origin full course integration: frozen first/second candidates.

Same original geometry, 20ms controls/2ms native physics and guards. No model
selection on these cohorts. v38 offline ranking is not applied online unless
it independently qualifies; this script contains no world-model intervention.
"""
import argparse,hashlib,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_low_friction_reserve_v36 as v36
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_goal_course_v21 as v21
DOMAINS=v21.DOMAINS
SEEDS={s:{d:list(range(base+20*i,base+20*i+(low if d=='low_friction' else n))) for i,d in enumerate(DOMAINS)} for s,base,n,low in [('validation',39200,2,6),('test',39400,4,12)]}
BASE_ARMS=('baseline','v32_lower','inward_slip')
NEW_ARMS=('v32_terminal','v32_recovery','slip_recovery')
ARMS=BASE_ARMS+NEW_ARMS

def worker(task):
    cache,ref,seed,domain,arm=task
    if arm in BASE_ARMS:
        return v36.worker(task)
    from training_public import terrain_second_handoff_v37 as v37
    first='inward_slip' if arm=='slip_recovery' else 'v32_lower'
    profile='terminal' if arm=='v32_terminal' else 'recovery'
    # Standard v37 worker interface, retain same candidate independent of seed.
    r=v37.worker((cache,ref,seed,domain,profile),first_arm=first)
    r['arm']=arm
    return r

def save_rows(out,split,arm,rows):
    def write(group,i):
        data=lzma.compress(json.dumps(group,separators=(',',':'),allow_nan=False).encode(),preset=6)
        if len(data)<880000:
            (out/f'{split}_{arm}_part{i}.json.xz').write_bytes(data)
            return i+1
        assert len(group)>1, 'single oversized row'
        j=write(group[:len(group)//2],i)
        return write(group[len(group)//2:],j)
    write(rows,0)

def read_rows(out,split,arm):
    files=sorted(out.glob(f'{split}_{arm}_part*.json.xz'),key=lambda p:int(p.stem.split('part')[-1].split('.')[0]))
    return [r for p in files for r in json.loads(lzma.decompress(p.read_bytes()))]

def run(cache,ref,out,workers,arms,splits):
    out.mkdir(parents=True,exist_ok=True)
    for split in splits:
        for arm in arms:
            tasks=[(cache,ref,s,d,arm) for d,ss in SEEDS[split].items() for s in ss]
            with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(worker,tasks))
            save_rows(out,split,arm,rows)
            print(split,arm,v21.metric(rows), 'LOW',v21.metric([r for r in rows if r['domain']=='low_friction']),flush=True)

def metrics(rows):
    q=[{**r,'first_feedback':r.get('first_feedback') or {}} for r in rows]
    result=v30.stats(q)
    for k,subset in [('all',rows),*((d,[r for r in rows if r['domain']==d]) for d in DOMAINS),*((m,[r for r in rows if r['terrain']==m]) for m in ('fixed','irregular'))]:
        f=[r for r in subset if r['first_status']=='SUCCESS']
        result[k]['second_given_first_n']=len(f)
        result[k]['second_given_first_pass']=sum(r['second_success'] and r['numeric_valid'] for r in f)
        result[k]['goal_given_first_pass']=sum(r['success'] and r['numeric_valid'] for r in f)
    return result

def summarize(out):
    from training_public import terrain_second_handoff_v37 as v37
    result={'scope':__doc__,'seeds':SEEDS,'arms':ARMS,'parameters':v37.C,'v32_weight_sha256':hashlib.sha256(v36.WEIGHT.read_bytes()).hexdigest(),'v37_source_sha256':hashlib.sha256(Path(v37.__file__).read_bytes()).hexdigest(),'summary':{},'promoted':False,'gates':{},'scoped_second_gates':{}}
    for s in SEEDS:
        rr={a:read_rows(out,s,a) for a in ARMS}
        assert all(len(r)==sum(map(len,SEEDS[s].values())) for r in rr.values())
        assert all(v30.match_setup(rr['baseline'],rr[a]) for a in ARMS)
        for a,b in [('v32_terminal','v32_lower'),('v32_recovery','v32_lower'),('slip_recovery','inward_slip')]:
            assert all(all(x[k]==y[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff')) for x,y in zip(rr[a],rr[b])),(s,a,b)
        common=[all(rr[a][i]['numeric_valid'] for a in ARMS) for i in range(len(rr['baseline']))]
        result['summary'][s]={'all':{a:metrics(r) for a,r in rr.items()},'common':{a:metrics([x for x,ok in zip(r,common) if ok]) for a,r in rr.items()},'common_n':sum(common),'attempts':sum(map(len,rr.values())),'native_substeps':sum(x['native_substeps'] for r in rr.values() for x in r)}
    for a in NEW_ARMS:
        result['gates'][a]=all(v30.gate(result['summary'][s][q][a],result['summary'][s][q][b]) for s in SEEDS for q in ('all','common') for b in BASE_ARMS)
        result['scoped_second_gates'][a]=all(v37.second_gate(result['summary'][s][q][a],result['summary'][s][q][b]) for s in SEEDS for q in ('all','common') for b in BASE_ARMS)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=2);p.add_argument('--arms',choices=('base','new','all'),default='all');p.add_argument('--split',choices=('validation','test','all'),default='all');p.add_argument('--summarize-only',action='store_true');a=p.parse_args()
    if not a.summarize_only:
        cache=ensure_assets(a.cache);run(cache,fetch_reference(cache/'rough_reference_v04'),a.out,a.workers,BASE_ARMS if a.arms=='base' else NEW_ARMS if a.arms=='new' else ARMS,tuple(SEEDS) if a.split=='all' else (a.split,))
    if all(read_rows(a.out,s,r) for s in SEEDS for r in ARMS):summarize(a.out)
