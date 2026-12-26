# SPDX-License-Identifier: Apache-2.0
"""Contact-aware, action-conditioned world-model screening (MimicNow-inspired).

Native course collection is from normal reset under the two frozen v21 arms.
A learned dynamics model predicts 20ms transitions, not ground-truth forces.
The screening task is offline replay of *known* joint-target sequences, not
an autonomous simulated policy rollout. Training/validation/test are grouped
by physical course seed; only native physics determines route success.
"""
import argparse, hashlib, json, time, gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from benchmark.fetch_assets import ROOT, ensure_assets
from benchmark.physics_benchmark import DEFAULT, DECIMATION
from training_public.rough_reference_v04 import C as RC, fetch_reference
from training_public import terrain_goal_course_v21 as v21
from training_public.terrain_gap_probe_v12 import ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop

DOMAINS=v21.DOMAINS
SEEDS={s:{d:list(range(b+20*i,b+20*i+n)) for i,d in enumerate(DOMAINS)} for s,b,n in (("train",24000,4),("validation",24200,2),("test",24400,4))}
ARMS=("baseline","v18")
HORIZON=8
# qpos19, qvel18, AABB xlo/xhi/ylo/yhi, upright, foot features(4x5), nonfoot
NSTATE=63
NCOND=7
NACTION=12
UP=41; XLO=37; XHI=38; YLO=39; YHI=40
# Body geometry reliable region is an additional diagnostic, NOT a permission
# to ignore physical terrain contact; intended support contacts are allowed.
EDGE_MARGIN=.04
OBSTACLE_MARGIN=.04


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def features(e):
    d=e.data;lo,hi=e.envelope.bounds(d);f,nonfoot=e.foot_info()
    # Contact magnitude compressed to mitigate outlier sensitivity. SI units
    # preserved for joint/root/geometry; log1p N for force and load.
    f=f[:,[0,1,2,3,4]].copy();f[:,[0,2]]=np.log1p(np.maximum(f[:,[0,2]],0))
    out=np.r_[d.qpos,d.qvel,lo[0],hi[0],lo[1],hi[1],d.xmat[e.base,8],f.ravel(),np.log1p(max(nonfoot,0))].astype(np.float32)
    if out.shape!=(NSTATE,) or not np.isfinite(out).all():raise ValueError('invalid physical observation')
    return out

class Recorder(v21.CourseProbe):
    def __init__(self,*a,**k):
        super().__init__(*a,**k);self.record_states=[];self.actions=[];self.elapsed=[];self.commands=[];self.internal=[];self.ready=False
    def domain_reset(self,seed,domain):
        out=super().domain_reset(seed,domain);self.record_states=[];self.actions=[];self.elapsed=[];self.commands=[];self.internal=[];self.ready=True
        return out
    def advance(self):
        if not self.ready:return super().advance()
        s=features(self);t=self.substeps;cmd=np.asarray(self.cmd).copy();why=0
        try:super().advance()
        except CollisionStop:why=1;raise
        except ClearanceStop:why=2;raise
        finally:
            # v21 residual contract: clipped nominal + exact realised delta.
            q=np.clip(np.clip(DEFAULT+RC['action_scale_rad']*self.last,self.lo_lim,self.hi_lim)+self.last_delta,self.lo_lim,self.hi_lim)
            ns=features(self)
            why=why or (3 if ns[UP]<.55 or ns[2]<.19 else 0)
            self.record_states.append((s,ns));self.actions.append(q.astype(np.float32));self.elapsed.append(self.substeps-t)
            self.commands.append(cmd.astype(np.float32));self.internal.append(why)


def collect_one(item):
    cache,ref,seed,domain,arm=item;torch.set_num_threads(1);start=time.perf_counter()
    original=v21.CourseProbe; holder=[]
    class R(Recorder):
        def __init__(self,*a,**k):super().__init__(*a,**k);holder.append(self)
    v21.CourseProbe=R
    try:receipt=v21.worker(item)
    finally:v21.CourseProbe=original
    e=holder[0];s=np.asarray(e.record_states,np.float32);actions=np.asarray(e.actions,np.float32);elapsed=np.asarray(e.elapsed,np.int16);err=np.asarray(e.internal,np.int8)
    # Contiguous physical states, including partial terminal control.
    if len(s)==0 or not np.array_equal(s[:-1,1],s[1:,0]):raise RuntimeError('noncontiguous state archive')
    setup=receipt['setup'];strip=e.terrain_ids[2]
    cond=np.array([setup['friction_scale'],setup['mass_scale'],setup['strip_height_scale'],*e.model.geom_pos[strip,:2],*e.model.geom_size[strip,:2]],np.float32)
    data={'state':np.concatenate([s[:,0],s[-1:,1]]),'action':actions,'elapsed':elapsed,'risk':err,'cmd':np.asarray(e.commands,np.float32),'condition':cond}
    if sum(elapsed)!=receipt['native_substeps']:raise RuntimeError('physics substep count mismatch')
    receipt['recorded_controls']=len(actions);receipt['capture_wall_seconds']=time.perf_counter()-start
    return receipt,data


def collect(out,cache,ref,workers):
    out.mkdir(parents=True,exist_ok=True);records={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s in SEEDS:
            tasks=[(cache,ref,n,domain,arm) for domain,ns in SEEDS[s].items() for n in ns for arm in ARMS]
            for i,(r,d) in enumerate(pool.map(collect_one,tasks)):
                key=f'{s}_{r["seed"]}_{r["arm"]}';p=out/(key+'.npz');np.savez_compressed(p,**d)
                # Original native traces retained separately, compact JSON.
                records[key]={'file':p.name,'sha256':sha(p),'receipt':r}
                print(key,r['status'],len(d['action']),flush=True)
            (out/'index.json').write_text(json.dumps(records,separators=(',',':'))+'\n')
    return records

class Dynamics(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(NSTATE+NACTION+NCOND,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,NSTATE+1))
    def forward(self,s,a,c):
        d=self.net(torch.cat((s,a,c),-1));return s+d[:,:NSTATE],d[:,NSTATE]

def episodes(out,split,index):
    result=[]
    for key,r in index.items():
        if not key.startswith(split+'_'):continue
        p=out/r['file'];assert sha(p)==r['sha256'];z=np.load(p,allow_pickle=False)
        result.append((key,r['receipt'],{k:z[k] for k in z.files}))
    return result

def label_windows(z,h=HORIZON):
    # windows include native partial terminal control, no padding with guessed
    # states. Positive = a physically measured contact/exit/fall in the window.
    n=len(z['action']);return [(i,min(h,n-i),int(np.any(z['risk'][i:min(n,i+h)]>0))) for i in range(0,n,4) if n-i>=4]

def tensors(eps):
    x=np.concatenate([z['state'][:-1][z['elapsed']==DECIMATION] for _,r,z in eps if r['numeric_valid']]);a=np.concatenate([z['action'][z['elapsed']==DECIMATION] for _,r,z in eps if r['numeric_valid']]);c=np.concatenate([np.repeat(z['condition'][None],sum(z['elapsed']==DECIMATION),axis=0) for _,r,z in eps if r['numeric_valid']]);return x,a,c

def fit(eps,out,updates=1200):
    torch.set_num_threads(1);torch.manual_seed(2401);rng=np.random.default_rng(2401)
    x,a,c=tensors(eps);norm={}
    for v,k in ((x,'x'),(a,'a'),(c,'c')):norm[k+'m']=v.mean(0);norm[k+'s']=np.maximum(v.std(0),.02)
    win=[];risk=[]
    for _,r,z in eps:
        if not r['numeric_valid']:continue
        for j in range(len(z['action'])-3):
            if np.all(z['elapsed'][j:j+4]==DECIMATION):win.append((z,j));risk.append(int(np.any(z['risk'][j:j+HORIZON]>0)))
    pos=np.flatnonzero(risk);neg=np.flatnonzero(np.asarray(risk)==0)
    net=Dynamics();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4);curve=[]
    tt=lambda v:torch.from_numpy(np.array(v,np.float32))
    for k in range(updates):
        ix=np.r_[rng.choice(neg,96),rng.choice(pos,32)] if len(pos) else rng.integers(len(win),size=128)
        zz=[win[i] for i in ix];state=tt([z['state'][j:j+5] for z,j in zz]);act=tt([z['action'][j:j+4] for z,j in zz]);condition=tt([z['condition'] for z,j in zz]);yr=tt([risk[i] for i in ix])
        state=(state-tt(norm['xm']))/tt(norm['xs']);act=(act-tt(norm['am']))/tt(norm['as']);condition=(condition-tt(norm['cm']))/tt(norm['cs'])
        s=state[:,0];loss=0;rr=[]
        for j in range(4):
            s,l=net(s,act[:,j],condition);loss+=nn.functional.smooth_l1_loss(s,state[:,j+1]);rr.append(l)
        loss=loss/4+.25*nn.functional.binary_cross_entropy_with_logits(torch.max(torch.stack(rr),dim=0).values,yr)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if k%100==0 or k==updates-1:curve.append([k+1,float(loss.detach())])
    p=out/'terrain_world_screen_v24.npz';np.savez_compressed(p,**norm,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    return net,norm,{'updates':updates,'windows_4':len(win),'unsafe_training_windows':len(pos),'native_full_controls':len(x),'loss':curve,'checkpoint_sha256':sha(p)}

def barrier(x):
    # smooth ranking penalty only. Clearance against the two original tall
    # boxes uses a conservative AABB gap (not signed mesh distance).
    edge=.8-np.maximum(np.abs(x[...,YLO]),np.abs(x[...,YHI]));risk=np.maximum(0.,1.-edge/EDGE_MARGIN)
    for cx,cy,hx,hy,_ in v21.BOXES:
        gx=np.maximum(cx-hx-x[...,XHI],x[...,XLO]-cx-hx);gy=np.maximum(cy-hy-x[...,YHI],x[...,YLO]-cy-hy)
        gap=np.maximum(gx,gy);risk=np.maximum(risk,np.maximum(0.,1.-gap/OBSTACLE_MARGIN))
    return np.clip(risk,0,4)

def rank_metrics(score,y):
    order=np.argsort(-np.asarray(score),kind='stable');y=np.asarray(y,int);k=max(1,int(np.ceil(.30*len(y))));pred=y[order[:k]];p=int(sum(y));n=len(y)-p
    # Pairwise AUC rank with ties handled explicitly; sizes small.
    sp=np.asarray(score)[y==1];sn=np.asarray(score)[y==0]
    auc=float(np.mean((sp[:,None]>sn[None,:])+.5*(sp[:,None]==sn[None,:]))) if p and n else None
    return {'windows':len(y),'unsafe':p,'selected':k,'caught':int(sum(pred)),'recall':float(sum(pred)/p) if p else None,'precision':float(np.mean(pred)),'auc':auc}

def evaluate(net,norm,eps):
    net.eval();windows=[];receipts=[]
    for key,r,z in eps:
        receipts.append(r)
        if not r['numeric_valid']:continue
        for i,h,y in label_windows(z):windows.append((key,z,i,h,y))
    if not windows:raise ValueError('no valid native windows')
    x=np.array([z['state'][i] for _,z,i,h,y in windows],np.float32);a=np.array([z['action'][np.minimum(i+np.arange(HORIZON),len(z['action'])-1)] for _,z,i,h,y in windows]);c=np.array([z['condition'] for _,z,i,h,y in windows]);hs=np.array([h for _,z,i,h,y in windows]);y=np.array([y for *_,y in windows]);tt=lambda v:torch.from_numpy(np.array(v,np.float32))
    ss=tt((x-norm['xm'])/norm['xs']);aa=tt((a-norm['am'])/norm['as']);cc=tt((c-norm['cm'])/norm['cs']);pred=[];logit=[]
    start=time.perf_counter()
    with torch.no_grad():
        for j in range(HORIZON):
            ss,l=net(ss,aa[:,j],cc);pred.append(ss.numpy()*norm['xs']+norm['xm']);logit.append(torch.sigmoid(l).numpy())
    elapsed=time.perf_counter()-start;pred=np.stack(pred,axis=1);logit=np.stack(logit,axis=1);mask=np.arange(HORIZON)[None]<hs[:,None];scores=np.max(np.where(mask,logit,-1),axis=1);geom=np.max(np.where(mask,barrier(pred),-1),axis=1)
    prev_geom=barrier(x);# baseline has access only to starting geometry/tilt
    near=np.maximum(prev_geom,np.maximum(0.,(.92-x[:,UP])/.37));records=[]
    for h in (1,4,8):
        ix=[i for i,(_,z,j,hh,y) in enumerate(windows) if hh>=h and np.all(z['elapsed'][j:j+h]==DECIMATION)]
        truth=np.array([windows[i][1]['state'][windows[i][2]+h] for i in ix]);p=pred[ix,h-1,:];err=np.abs(truth-p);persist=np.abs(truth-x[ix]);records.append({'horizon_controls':h,'n':len(ix),'world_xy_mae_m':float(err[:,:2].mean()),'persistence_xy_mae_m':float(persist[:,:2].mean()),'z_mae_m':float(err[:,2].mean()),'upright_mae':float(err[:,UP].mean()),'joint_mae_rad':float(err[:,7:19].mean()),'log_foot_force_mae':float(err[:,42:62:5].mean())})
    detail=[{'episode':k,'start_control':int(i),'horizon':int(h),'unsafe':int(yy),'geom_start':float(near[j]),'world_score':float(scores[j]),'world_geometry_score':float(geom[j])} for j,(k,z,i,h,yy) in enumerate(windows)]
    return {'native_courses':len(receipts),'native_substeps':sum(r['native_substeps'] for r in receipts),'native_capture_wall_seconds_sum':sum(r['capture_wall_seconds'] for r in receipts),'batched_model_inference_seconds':elapsed,'model_inference_scope':'known action windows, not native full course or policy time', 'ranking_current_geometry':rank_metrics(near,y),'ranking_world_only':rank_metrics(scores,y),'ranking_world_geometry':rank_metrics(scores+.25*geom,y),'prediction':records,'course':{arm:v21.stats([r for r in receipts if r['arm']==arm]) for arm in ARMS}},detail

def load_world(path):
    with np.load(path,allow_pickle=False) as w:
        norm={k:w[k].copy() for k in ("xm","xs","am","as","cm","cs")}
        net=Dynamics();net.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in net.state_dict()});net.eval()
    return net,norm

def evaluate_checkpoint(raw,checkpoint,split):
    torch.set_num_threads(1);net,norm=load_world(checkpoint);index=json.loads((raw/'index.json').read_text())
    return evaluate(net,norm,episodes(raw,split,index))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=3);p.add_argument('--reuse',action='store_true');p.add_argument('--evaluate-checkpoint',type=Path);a=p.parse_args()
    if a.evaluate_checkpoint:
        for split in ('validation','test'):
            r,_=evaluate_checkpoint(a.out,a.evaluate_checkpoint,split);print(split,json.dumps(r),flush=True)
        return
    cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    torch.set_num_threads(1);index=json.loads((a.out/'index.json').read_text()) if a.reuse else collect(a.out,cache,ref,a.workers)
    net,norm,train=fit(episodes(a.out,'train',index),a.out);report={'scope':'known native absolute joint-action sequence screening; no BPTT policy optimization, no simulator replacement; high-risk windows are overlapping and correlated; all native course outcomes preserved','source':'https://arxiv.org/abs/2612.39768','seed_splits':SEEDS,'train':train,'screens':{}}
    for split in ('validation','test'):
        r,detail=evaluate(net,norm,episodes(a.out,split,index));report['screens'][split]=r;(a.out/f'{split}_screens.json.gz').write_bytes(gzip.compress(json.dumps(detail,separators=(',',':')).encode(),mtime=0));print(split,json.dumps(r),flush=True)
    (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
