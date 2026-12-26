# SPDX-License-Identifier: Apache-2.0
"""Joint long-horizon state/paired-response supervision, offline only.
Uses exactly the archived v24 and v28 TRAIN partitions. v25 physical base and
v28 response model are immutable. Lock both candidates before fresh native data.
"""
import argparse,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from training_public import terrain_response_world_v28 as v28
from training_public import terrain_residual_world_v25 as v25
from training_public.terrain_response_world_pack_v28 import read_courses,read_pairs,pack_fresh
from training_public.terrain_world_screen_pack_v24 import unpack
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
H=8
UPDATES=480
SEEDS={d:list(range(31200+20*i,31202+20*i)) for i,d in enumerate(v28.v21.DOMAINS)}
ARMS=v28.ARMS
VARIANTS=('no_anchor','joint')
MODELS=ROOT/'models'
# Both candidates retain the same bounded physical head and initialization.
# Reduce root linear residual cap by 75%; the direct joint action-response
# channel retains the v28 cap. Train 8-step measured state/response for BOTH.
LINEAR_SCALE=.25

def new_model():
    m=v28.load_model(MODELS/'terrain_response_world_v28.npz')
    m.vel_cap[:3]*=LINEAR_SCALE
    return m

def save_model(m,path):
    np.savez_compressed(path,linear_scale=np.array(LINEAR_SCALE),**{k:v.detach().numpy() for k,v in m.head.state_dict().items()})
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_model(path):
    m=new_model()
    with np.load(path,allow_pickle=False) as z:
        assert float(z['linear_scale'])==LINEAR_SCALE
        w={k:z[k].copy() for k in z.files if k!='linear_scale'}
    if not all(np.isfinite(a).all() for a in w.values()):raise ValueError('nonfinite head')
    m.head.load_state_dict({k:torch.from_numpy(a) for k,a in w.items()})
    m.eval()
    return m

def training_data(out):
    raw=out/'v24_raw'
    unpack(ROOT/'evidence/world_screen_v24',raw)
    ix=json.loads((raw/'index.json').read_text())
    eps24=v28.w24.episodes(raw,'train',ix)
    eps28=read_courses(ROOT/'evidence/response_world_v28/train')
    pp=read_pairs(ROOT/'evidence/response_world_v28/train')
    assert all(k.startswith('train_') for k,r,z in eps24+eps28)
    assert all(q['episode'].startswith('train_') for q in pp)
    assert not (set(sum(SEEDS.values(),[])) & {r['seed'] for _,r,z in eps24+eps28})
    return eps24,eps28,pp

def fit(eps24,eps28,pairs,variant,path):
    torch.set_num_threads(1)
    torch.manual_seed(3101)
    rng=np.random.default_rng(3101)
    m=new_model()
    opt=torch.optim.AdamW(m.head.parameters(),lr=.00015,weight_decay=.0001)
    def windows(eps):
        return [(z,i) for _,r,z in eps if r['numeric_valid'] for i in range(len(z['action'])-7)
                if np.all(z['elapsed'][i:i+8]==v28.DECIMATION)]
    win24=windows(eps24);win28=windows(eps28)
    pp=[q for q in pairs if v28.complete(q)]
    bins={(l,t):[i for i,p in enumerate(pp) if p['loaded']==l and p['transition']==t] for l in (False,True) for t in (False,True)}
    assert all(bins.values())
    tt=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32)
    w=torch.ones(63);w[:3]=3.;w[7:19]=2.;w[19:37]=1.5
    hub=lambda x:nn.functional.smooth_l1_loss(x,torch.zeros_like(x))
    def state(pred,truth):return hub((pred-truth)/m.base.xs*w)
    curve=[]
    for k in range(UPDATES):
        zz=[win24[i] for i in rng.integers(len(win24),size=24)]+[win28[i] for i in rng.integers(len(win28),size=24)]
        s=tt([z['state'][i:i+9] for z,i in zz]);a=tt([z['action'][i:i+8] for z,i in zz]);co=tt([z['condition'] for z,i in zz])
        pred=s[:,0];orig=pred;loss=0.;anchor=0.
        for j in range(8):
            pred,_=m(pred,a[:,j],co)
            with torch.no_grad():orig,_=m.base(orig,a[:,j],co)
            loss+=state(pred,s[:,j+1])
            if j in (0,3,7):
                # Actual measured endpoint loss in metres, plus state retention
                # to frozen structured base. Penalize the long-horizon deviation
                # directly rather than relying solely on a normalized state loss.
                den=(.0002,.0015,.004)[(0,3,7).index(j)]
                anchor+=hub((pred[:,:2]-s[:,j+1,:2])/den)+.75*hub((pred[:,:2]-orig[:,:2])/den)
        loss=loss/8;anchor=anchor/3
        ix=np.concatenate([rng.choice(v,6,replace=True) for v in bins.values()])
        q=[pp[i] for i in ix]
        co=tt([p['condition'] for p in q]);sm=tt([p['minus']['state'][0] for p in q]);sp=sm.clone()
        am=tt([p['minus']['action'] for p in q]);ap=tt([p['plus']['action'] for p in q])
        tm=tt([p['minus']['state'][1:] for p in q]);tp=tt([p['plus']['state'][1:] for p in q])
        ji=torch.tensor([7+p['joint'] for p in q]);row=torch.arange(len(q));pl=0.;rl=0.
        for j in range(8):
            sm,_=m(sm,am[:,j],co);sp,_=m(sp,ap[:,j],co)
            if j in (0,3,7):
                pl+=.5*(state(sm,tm[:,j])+state(sp,tp[:,j]))
            if j in (3,7):
                den=.025 if j==3 else .045
                rl+=hub(((sp-sm)[row,ji]-(tp[:,j]-tm[:,j])[row,ji])/den)
                rl+=.15*hub(((sp-sm)[:,:2]-(tp[:,j]-tm[:,j])[:,:2])/.0015)
        total=loss+.35*pl/3+1.25*rl/2
        if variant=='joint':total+=.35*anchor
        opt.zero_grad();total.backward();nn.utils.clip_grad_norm_(m.head.parameters(),1.);opt.step()
        if k%80==0 or k==UPDATES-1:
            curve.append(dict(update=k+1,total=float(total.detach()),state=float(loss.detach()),anchor=float(anchor.detach()),paired_state=float(pl.detach()/3),paired_response=float(rl.detach()/2)))
            print('fit',variant,curve[-1],flush=True)
    return dict(updates=UPDATES,windows_v24=len(win24),windows_v28=len(win28),complete_pairs=len(pp),strata={f'{int(l)}_{int(t)}':len(a) for (l,t),a in bins.items()},curve=curve,checkpoint_sha256=save_model(m,path))

def collect(cache,reference,out,workers):
    # Reuse the audited native v28 collector, but lock a disjoint seed block.
    old=v28.SEEDS
    v28.SEEDS={'test':SEEDS}
    try:return v28.collect(cache,reference,out,'test',workers)
    finally:v28.SEEDS=old

def gates(st,re,counts,name='joint'):
    state=all(st[name][str(h)][k]<=min(1.05*st['v25'][str(h)][k],st['cv'][str(h)][k],st['v24'][str(h)][k]) for h in (1,4,8) for k in ('xy_mae_m','joint_mae_rad','orientation_mae_deg'))
    response=all(re[name][f'{h}_{i}'].get('n',0)>0 and re[name][f'{h}_{i}']['response_joint_mae_rad']<min(re['v24'][f'{h}_{i}']['response_joint_mae_rad'],re['v25'][f'{h}_{i}']['response_joint_mae_rad']) and (re[name][f'{h}_{i}']['sign_accuracy'] or 0.)>=.65 for h in (4,8) for i in (0,1))
    numeric=counts['numeric_valid']==counts['courses'] and all(counts['branch_stops'][k]==0 for k in ('NUMERICAL','CONTACT','BODY_CLEARANCE_EXIT','FALL'))
    return dict(state_gate=state,action_response_gate=response,native_pair_numeric_risk_gate=numeric,qualified=state and response and numeric)

def evaluate(out,eps,pp,training):
    base=v25.load_model(MODELS/'terrain_residual_world_v25.npz')
    old,norm=v28.w24.load_world(MODELS/'terrain_world_screen_v24.npz')
    heads={'v28':v28.load_model(MODELS/'terrain_response_world_v28.npz')}
    heads.update({a:load_model(out/f'terrain_joint_world_{a}_v31.npz') for a in VARIANTS})
    st,re,sr=v28.metrics(base,old,norm,heads,eps,pp)
    counts=v28.counts(eps,pp)
    return dict(scope='offline known-action physical prediction, not policy optimization',seeds=SEEDS,arms=ARMS,perturbation_rad=v28.DELTA,linear_scale=LINEAR_SCALE,training=training,test_native=counts,test_state=st,test_response=re,test_response_strata=sr,gates={v:gates(st,re,counts,v) for v in VARIANTS},route_promotion=False)

def run(cache,reference,out,workers,phase='all'):
    torch.set_num_threads(1)
    if phase in ('all','fit'):
        out.mkdir(parents=True,exist_ok=False)
        e24,e28,p=training_data(out)
        training={v:fit(e24,e28,p,v,out/f'terrain_joint_world_{v}_v31.npz') for v in VARIANTS}
        (out/'training.json').write_text(json.dumps(training,indent=2))
    if phase=='fit':return
    training=json.loads((out/'training.json').read_text())
    for v in VARIANTS:
        assert hashlib.sha256((out/f'terrain_joint_world_{v}_v31.npz').read_bytes()).hexdigest()==training[v]['checkpoint_sha256']
    # End of training: checkpoint files and seeds fixed; no selection by test.
    e,q=collect(ensure_assets(cache),fetch_reference(reference),out/'test',workers);v28.save_pairs(out/'test',q)
    report=evaluate(out,e,q,training)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print('final',report['test_native'],report['gates'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache')
    p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--phase',choices=('all','fit','test'),default='all')
    a=p.parse_args()
    run(a.cache,a.reference_cache,a.out,a.workers,a.phase)
