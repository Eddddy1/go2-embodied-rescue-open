# SPDX-License-Identifier: Apache-2.0
"""v58-60 frozen dual model + bounded, zero initialized logit residual.
Controlled equal-size adapter comparison; no test scene influences fit.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from training_public import support_view_uncertainty_v55 as data
from training_public import support_v03 as v3
ROOT=data.ROOT
GROUPS={g:list(range(b,b+n)) for g,b,n in [('train_nominal',58000,10),('train_stress',58100,10),('cal_nominal',58200,8),('cal_stress',58300,8),('test_nominal',60000,8),('test_stress',60100,8),('test_extreme',60200,8)]}
CONF=dict(data.CONF,groups=GROUPS,seed=5802,epochs=35,delta_bound=1.,residual_l2=.35)
FIT=('train_nominal','train_stress','cal_nominal','cal_stress')
TEST=('test_nominal','test_stress','test_extreme')
MODES=('fused_residual','uncertainty_residual')
def base():
    m,mn,sd=v3.load_weights(ROOT/'models/support_v03_dual_weights.npz')
    for p in m.parameters():p.requires_grad_(False)
    return m,mn,sd
def base_logits(b,q):
    m,mn,sd=b
    with torch.no_grad():return m((torch.from_numpy(q['x'].reshape(-1,151))-mn)/sd)
def inputs(q,mode):
    x=q['extra'].reshape(-1,166).copy()
    if mode=='fused_residual':x[:,151:]=0
    return torch.from_numpy(x)
def net():
    m=torch.nn.Sequential(torch.nn.Linear(166,32),torch.nn.ReLU(),torch.nn.Linear(32,3))
    torch.nn.init.zeros_(m[-1].weight);torch.nn.init.zeros_(m[-1].bias)
    return m
def delta(m,x,mn,sd):return CONF['delta_bound']*torch.tanh(m((x-mn)/sd))
def probs(b,m,q,mode,mn,sd):
    m.eval()
    with torch.no_grad():return (base_logits(b,q)+delta(m,inputs(q,mode),mn,sd)).softmax(-1).numpy().reshape(*q['labels'].shape,3)
def load(path):
    m=net();s=m.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(s)|{'mean','std'}:raise ValueError('invalid residual keys')
        mn,sd=z['mean'],z['std']
        if mn.shape!=(166,) or sd.shape!=(166,) or not np.isfinite(mn).all() or not np.isfinite(sd).all() or (sd<=0).any():raise ValueError('invalid normalizer')
        for k,v in s.items():
            a=z[k]
            if a.shape!=tuple(v.shape) or not np.isfinite(a).all():raise ValueError('invalid adapter tensor')
            s[k]=torch.from_numpy(a.copy())
        m.load_state_dict(s)
    return m.eval(),torch.from_numpy(mn.copy()),torch.from_numpy(sd.copy())
def gate_pass(m):
    return all(m['wilson_naive_95'][k][1]<=.025 and max(a[k+'_rate'] for a in m['per_scene'].values())<=.025 for k in ('unsafe_false_supported','unknown_false_supported'))
def train(out):
    torch.set_num_threads(2)
    b=base();tr=[data.read(out,g) for g in FIT[:2]];ca=[data.read(out,g) for g in FIT[2:]]
    z=torch.cat([base_logits(b,q) for q in tr]);y=torch.from_numpy(np.concatenate([q['labels'].ravel() for q in tr]))
    baseline=v3.predict(b[0],ca[0]['x'],b[1],b[2]);base_cfg=json.loads((ROOT/'evidence/support_v03_dual_results.json').read_text())['selected']
    cal=[(q['x'],q['labels'],q['scene'],q['gstats']) for q in ca]
    p0=[v3.predict(b[0],q['x'],b[1],b[2]) for q in ca]
    oldcal={name:v3.with_ci(q['labels'],v3.gated_probs(p,q['gstats'],base_cfg['gate']),base_cfg['threshold'],q['scene'],CONF['bootstrap_samples']) for name,q,p in zip(FIT[2:],ca,p0)}
    score,g,t,m=v3.select(cal,p0,CONF)
    result={'frozen_original':dict(gate=base_cfg['gate'],threshold=base_cfg['threshold'],calibration=oldcal),'frozen_recalibrated':dict(gate=g,threshold=t,calibration=m,score=list(score))}
    for mode in MODES:
        torch.manual_seed(CONF['seed']);rng=np.random.default_rng(CONF['seed'])
        x=torch.cat([inputs(q,mode) for q in tr]);mn=x.mean(0);sd=x.std(0).clamp_min(.025)
        model=net();init=float((probs(b,model,ca[0],mode,mn,sd)-baseline).max())
        assert np.array_equal(probs(b,model,ca[0],mode,mn,sd),baseline)
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.004);w=torch.tensor([2.4,1.,1.5]);curve=[];updates=0
        for ep in range(CONF['epochs']):
            losses=[];model.train()
            for ix in np.array_split(rng.permutation(len(y)),max(1,len(y)//CONF['batch'])):
                d=delta(model,x[ix],mn,sd);loss=torch.nn.functional.cross_entropy(z[ix]+d,y[ix],weight=w)+CONF['residual_l2']*d.square().mean()
                opt.zero_grad();loss.backward();opt.step();updates+=1;losses.append(float(loss.detach()))
            if ep==24:opt.param_groups[0]['lr']*=.5
            curve.append(float(np.mean(losses)))
        pp=[probs(b,model,q,mode,mn,sd) for q in ca];score,g,t,m=v3.select(cal,pp,CONF)
        path=out/(mode+'_weights.npz')
        np.savez_compressed(path,mean=mn.numpy(),std=sd.numpy(),**{k:v.detach().numpy() for k,v in model.state_dict().items()})
        result[mode]=dict(gate=g,threshold=t,calibration=m,score=list(score),updates=updates,curve=curve,zero_init_max_delta=init,trainable_parameters=sum(p.numel() for p in model.parameters()),sha256=v3.sha(path))
        print(mode,score,g,t,updates,flush=True)
    (out/'selection.json').write_text(json.dumps(result,indent=2,allow_nan=False))
def evaluate(out):
    torch.set_num_threads(2)
    b=base();sel=json.loads((out/'selection.json').read_text());r=dict(config=CONF,selection=sel,tests={},promoted=False)
    for g in TEST:
        q=data.read(out,g);p0=v3.predict(b[0],q['x'],b[1],b[2]);records=dict(label=q['labels'],scene=q['scene'],gate_stats=q['gstats'],frozen_prob=p0);results={}
        for mode,conf in sel.items():
            if mode in MODES:
                m,mn,sd=load(out/(mode+'_weights.npz'));p=probs(b,m,q,mode,mn,sd);records[mode+'_prob']=p
            else:p=p0
            results[mode]=v3.with_ci(q['labels'],v3.gated_probs(p,q['gstats'],conf['gate']),conf['threshold'],q['scene'],CONF['bootstrap_samples'])
        np.savez_compressed(out/g/'predictions.npz',**records);r['tests'][g]=results
        print(g,{k:{f:v[f] for f in ('supported_recall','unsafe_false_supported_rate','unknown_false_supported_rate')} for k,v in results.items()},flush=True)
    r['candidate_pass']={mode:all(gate_pass(t[mode]) and t[mode]['supported_recall']>=t['frozen_original']['supported_recall'] for t in r['tests'].values()) for mode in (*MODES,'frozen_recalibrated')}
    (out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    data.GROUPS=GROUPS;data.CONF=CONF
    data.group_data(a.raw,a.out,FIT,a.workers)
    train(a.out)
    data.group_data(a.raw,a.out,TEST,a.workers)
    evaluate(a.out)
    data.pack(a.out)
if __name__=='__main__':main()
