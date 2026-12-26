# SPDX-License-Identifier: Apache-2.0
"""Action-conditioned temporal contact/stability auxiliary learning on actual carried SECOND states."""
import argparse,json,lzma,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np,torch
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_branch_ranker_v38 as b
from training_public import terrain_second_integration_v39 as v39
H=b.H;NPLAN=b.NPLAN;K=b.K;UPDATES=1600
# Independent layout-seed clusters; combined perturbation family completely unseen in fit.
SEEDS={"train":{d:list(range(410000+40*i,410000+40*i+(7 if d=="low_friction" else 4))) for i,d in enumerate(b.v21.DOMAINS) if d!="combined"},
       "validation":{d:list(range(411000+40*i,411000+40*i+(4 if d=="low_friction" else 2))) for i,d in enumerate(b.v21.DOMAINS) if d!="combined"},
       "test":{d:list(range(412000+40*i,412000+40*i+(5 if d=="low_friction" else 3))) for i,d in enumerate(b.v21.DOMAINS)}}
ARMS=("v32_lower","v32_recovery")
def select(e):
    # Only measured current body envelope/outward velocity, no future outcome.
    cand=[];elapsed=np.asarray(e.elapsed)
    for s in e.snaps:
        k=s["control"];f=s["feature"]
        if k<H or not np.all(elapsed[k-H:k]==b.v28.DECIMATION) or f[41]<.75 or f[2]<.22 or np.max(np.abs(f[39:41]))>.8:continue
        margin=.8-np.max(np.abs(f[39:41]));outward=float(-f[20] if abs(f[39])>abs(f[40]) else f[20])
        cand.append((s,float(margin),outward))
    chosen=[]
    # Up to two per margin stratum; separate time >=12 controls, favor
    # oncoming outward movement and actual small envelope margin.
    for lo,hi in ((0,.018),(.018,.04),(.04,.07),(.07,.11),(.11,.8)):
        q=sorted([c for c in cand if lo<=c[1]<hi],key=lambda c:(-c[2],c[1],c[0]["control"]))
        for z in q:
            if all(abs(z[0]["control"]-s["control"])>=12 for s in chosen):chosen.append(z[0]);break
        for z in reversed(q):
            if all(abs(z[0]["control"]-s["control"])>=12 for s in chosen):chosen.append(z[0]);break
    for lo,hi in ((1.65,2.15),(2.15,2.6),(2.6,3.5)):
        q=[c for c in cand if lo<=c[0]["x"]<hi and all(abs(c[0]["control"]-s["control"])>=12 for s in chosen)]
        if q and len(chosen)<12:chosen.append(min(q,key=lambda c:(c[1],-c[2],c[0]["control"]))[0])
    return sorted(chosen,key=lambda s:s["control"])
def collect_one(item):
    cache,ref,seed,domain,arm=item;torch.set_num_threads(1);holder=[];old=b.v21.CourseProbe
    class R(b.Recorder):
        def __init__(self,*a,**k):super().__init__(*a,**k);holder.append(self)
    b.v21.CourseProbe=R
    try:r=v39.worker(item)
    finally:b.v21.CourseProbe=old
    e=holder[0];setup=r["setup"];gid=e.terrain_ids[2];co=np.array([setup["friction_scale"],setup["mass_scale"],setup["strip_height_scale"],*e.model.geom_pos[gid,:2],*e.model.geom_size[gid,:2]],np.float32)
    data=[];actions=np.asarray(e.actions)
    if r["numeric_valid"]:
        for s in select(e):
            k=s["control"];prev=actions[k-H:k].astype(np.float64);req,targ=b.plans(prev,e.lo_lim,e.hi_lim);t=time.perf_counter()
            rr=[b.p.branch(e,s,q,a) for q,a in zip(req,targ)];seconds=time.perf_counter()-t
            assert all(np.array_equal(rr[0]["state"][0],z["state"][0]) for z in rr)
            data.append(dict(seed=seed,domain=domain,arm=arm,control=k,x=s["x"],integration=s["integration"],reference_last=s["reference_last"],last=s["last"],cmd=s["cmd"],condition=co,previous=prev,prior_states=np.asarray(e.record_states[k-H:k],np.float32),prior_commands=np.asarray(e.commands[k-H:k],np.float32),lo=e.lo_lim.copy(),hi=e.hi_lim.copy(),requested=req,action=targ,branches=rr,native_seconds=seconds))
    r["branch_groups"]=len(data);r["second_snapshot_count"]=len(e.snaps);return r,data
def collect(cache,ref,split,workers):
    tasks=[(cache,ref,n,d,a) for d,ss in SEEDS[split].items() for n in ss for a in ARMS];courses=[];groups=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r,z in pool.map(collect_one,tasks):
            courses.append(r);groups.extend(z);print(split,r["seed"],r["arm"],r["status"],len(z),flush=True)
    return courses,groups

# Remove ray-ahead terrain rise from learned input; pose/envelope are simulator
# measurement proxies for odometry/CAD, not layout/friction/setup ground truth.
IDX=np.array([i for i in range(63) if i not in (46,51,56,61)])
LOAD=np.array([42,47,52,57]);SLIP=LOAD+1
def inputs(g):
    s=g["prior_states"][:,1];q=g["previous"];cmd=g["prior_commands"]
    h=np.c_[s[:,IDX],q-s[:,7:19],cmd].astype(np.float32)
    init=g["branches"][0]["state"][0];a=(g["action"]-init[None,None,7:19]).astype(np.float32)
    return np.repeat(h[None],NPLAN,axis=0),a
def targets(g):
    safe,useful,dx=b.labels(g);contact=[];cm=[];reg=[];rm=[]
    for i,q in enumerate(g["branches"]):
        s=q["state"];n=len(q["elapsed"]);load=s[:,LOAD]>np.log1p(5.);c=np.zeros(20,np.float32);m=np.zeros(20,np.float32)
        for j,k in enumerate((4,8,12)):
            if n>=k and q["elapsed"][k-1]==b.v28.DECIMATION:c[j*4:j*4+4]=load[k];m[j*4:j*4+4]=1
        # Full horizon unload and recontact of previously loaded limb.
        if n==H and np.all(q["elapsed"]==b.v28.DECIMATION):
            un=np.any(load[0]&~load[1:],axis=0);re=np.any((~load[:-1])&load[1:],axis=0)
            c[12:16]=un;c[16:20]=re;m[12:]=1
        # All targets derived from actually executed state/action pairs.
        a=g["action"][i,:n]
        track=float(np.mean((a-s[1:,7:19])**2)**.5) if n else 0.
        edge=float(max(np.max(np.abs(s[0,39:41])),max(q["edge_m"])))
        slip=float(np.max(s[:,SLIP]));up=float(np.min(s[:,41]));progress=float(dx[i])
        r=np.array([progress/.10,track/.20,edge/.8,up,slip/.5],np.float32);mask=np.isfinite(r).astype(np.float32);r=np.nan_to_num(r,nan=0.,posinf=0.,neginf=0.)
        if not n:mask[1]=0
        contact.append(c);cm.append(m);reg.append(r);rm.append(mask)
    return np.asarray(~safe,np.float32),np.asarray(useful,np.float32),np.asarray(contact),np.asarray(cm),np.asarray(reg),np.asarray(rm)
class Model(nn.Module):
    def __init__(self):
        super().__init__();dim=len(IDX)+15
        self.register_buffer("hm",torch.zeros(dim));self.register_buffer("hs",torch.ones(dim));self.register_buffer("am",torch.zeros(12));self.register_buffer("as_",torch.ones(12))
        self.hist=nn.GRU(dim,32,batch_first=True);self.act=nn.GRU(12,24,batch_first=True)
        self.hidden=nn.Sequential(nn.Linear(56,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.risk=nn.Linear(32,2);self.contact=nn.Linear(32,20);self.reg=nn.Linear(32,5)
    def forward(self,h,a):
        shape=h.shape[:-2];h=h.reshape(-1,H,h.shape[-1]);a=a.reshape(-1,H,12)
        _,z=self.hist((h-self.hm)/self.hs);_,w=self.act((a-self.am)/self.as_);f=self.hidden(torch.cat((z[-1],w[-1]),-1))
        return self.risk(f).reshape(*shape,2),self.contact(f).reshape(*shape,20),self.reg(f).reshape(*shape,5)
def fit(groups,out,aux):
    torch.manual_seed(4101);torch.set_num_threads(1);rng=np.random.default_rng(4101)
    hx,ax=map(np.asarray,zip(*(inputs(g) for g in groups)));y,u,c,cm,r,rm=map(np.asarray,zip(*(targets(g) for g in groups)))
    mixed=np.where((y.sum(1)>0)&(y.sum(1)<NPLAN))[0]
    if len(mixed)<2 or y.sum()==0 or y.sum()==y.size:raise RuntimeError("insufficient actual mixed-risk groups")
    m=Model();m.hm.copy_(torch.tensor(hx.reshape(-1,hx.shape[-1])).mean(0));m.hs.copy_(torch.tensor(hx.reshape(-1,hx.shape[-1])).std(0).clamp_min(.02));m.am.copy_(torch.tensor(ax.reshape(-1,12)).mean(0));m.as_.copy_(torch.tensor(ax.reshape(-1,12)).std(0).clamp_min(.02))
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.015);curve=[]
    for step in range(UPDATES):
        ix=np.r_[rng.integers(len(hx),size=8),rng.choice(mixed,size=8)];tt=lambda z:torch.tensor(z[ix])
        z,p,reg=m(tt(hx),tt(ax));Y=tt(y);U=tt(u);C=tt(c);CM=tt(cm);R=tt(r);RM=tt(rm)
        logits=z[...,0];utility=z[...,1]
        core=nn.functional.binary_cross_entropy_with_logits(logits,Y)+nn.functional.binary_cross_entropy_with_logits(utility,U)
        pair=Y[:,:,None]*(1-Y[:,None,:]);ranking=(nn.functional.softplus(-(logits[:,:,None]-logits[:,None,:]))*pair).sum()/pair.sum().clamp_min(1)
        # Both arms learn direct risk and usefulness and actual dx; only
        # auxiliary arm predicts future contact, tracking, edge, tilt, slip.
        prog=(nn.functional.smooth_l1_loss(reg[...,0],R[...,0],reduction="none")*RM[...,0]).sum()/RM[...,0].sum().clamp_min(1)
        contact=(nn.functional.binary_cross_entropy_with_logits(p,C,reduction="none")*CM).sum()/CM.sum().clamp_min(1)
        stabil=(nn.functional.smooth_l1_loss(reg[...,1:],R[...,1:],reduction="none")*RM[...,1:]).sum()/RM[...,1:].sum().clamp_min(1)
        loss=core+.5*ranking+.45*prog+(.6*contact+.45*stabil if aux else 0.)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
        if step%100==0 or step==UPDATES-1:curve.append([step+1,*map(float,(loss.detach(),core.detach(),contact.detach(),stabil.detach(),prog.detach()))])
    key="contact" if aux else "direct";path=out/(key+".npz");np.savez_compressed(path,**{k:v.detach().numpy() for k,v in m.state_dict().items()});m.eval()
    return m,dict(updates=UPDATES,curve=curve,mixed_groups=len(mixed),safe=int((1-y).sum()),unsafe=int(y.sum()),useful=int(u.sum()),contact_target_count=int(cm.sum()),positive_contact_targets=int((c*cm).sum()),weight_sha256=b.sha(path.read_bytes()))
def load_model(path):
    m=Model();sd=m.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(sd):raise ValueError("schema")
        for k,v in sd.items():
            a=z[k]
            if a.dtype!=np.float32 or a.shape!=tuple(v.shape) or not np.isfinite(a).all() or (k in ("hs","as_") and np.any(a<=0)):raise ValueError(k)
            sd[k]=torch.tensor(a)
    m.load_state_dict(sd);m.eval();return m

def score(groups,models):
    baselines={"fixed":None,"geometry":None,"cv":None,"v31":b.v31.load_model(ROOT/"models/terrain_joint_world_joint_v31.npz"),"action":b.load_model(ROOT/"models/terrain_branch_ranker_action_v38.npz"),"state":b.load_model(ROOT/"models/terrain_branch_ranker_state_v38.npz")}
    rows,times=b.score(groups,baselines);aux_report={}
    for name,m in models.items():
        rows[name]=[];times[name]=0.;TP=np.zeros(3);FP=np.zeros(3);FN=np.zeros(3);count=np.zeros(3);mae=np.zeros(5);den=np.zeros(5);event_tp=np.zeros(2);event_fp=np.zeros(2);event_fn=np.zeros(2);event_count=np.zeros(2)
        for g in groups:
            t=time.perf_counter();h,a=inputs(g)
            with torch.no_grad():z,c,r=[x.numpy() for x in m(torch.tensor(h),torch.tensor(a))]
            times[name]+=time.perf_counter()-t
            prob=lambda x:1/(1+np.exp(-np.clip(x,-40,40)))
            risk=prob(z[:,0]);use=prob(z[:,1]);util=.1*r[:,0]-.12*risk+.03*use
            safe,useful,dx=b.labels(g);top=np.argsort(-risk,kind="stable")[:K];choice=int(np.argmax(util));ok=np.where(risk<.5)[0];chosen=int(ok[np.argmax(util[ok])]) if len(ok) else -1
            rows[name].append(dict(seed=g["seed"],domain=g["domain"],arm=g["arm"],control=g["control"],safe=safe.tolist(),useful=useful.tolist(),progress=dx.tolist(),risk=risk.tolist(),utility=util.tolist(),top_risk=top.tolist(),choice=choice,abstain_choice=chosen))
            Y,U,C,CM,R,RM=targets(g);pred=prob(c)>.5
            for j in range(3):
                sl=slice(j*4,(j+1)*4);mask=CM[:,sl]>0;t0=C[:,sl]>0;p0=pred[:,sl]
                TP[j]+=np.sum(mask&t0&p0);FP[j]+=np.sum(mask&~t0&p0);FN[j]+=np.sum(mask&t0&~p0);count[j]+=mask.sum()
            for j in range(2):
                sl=slice(12+4*j,16+4*j);mask=CM[:,sl]>0;t0=C[:,sl]>0;p0=pred[:,sl]
                event_tp[j]+=np.sum(mask&t0&p0);event_fp[j]+=np.sum(mask&~t0&p0);event_fn[j]+=np.sum(mask&t0&~p0);event_count[j]+=mask.sum()
            mae+=(np.abs(r-R)*RM).sum(0);den+=RM.sum(0)
        f1=lambda tp,fp,fn:float(2*tp/(2*tp+fp+fn)) if tp+fp+fn else None
        aux_report[name]=dict(contact_f1=[f1(*x) for x in zip(TP,FP,FN)],contact_counts=count.astype(int).tolist(),contact_positive=(TP+FN).astype(int).tolist(),event_f1=[f1(*x) for x in zip(event_tp,event_fp,event_fn)],event_counts=event_count.astype(int).tolist(),event_positive=(event_tp+event_fn).astype(int).tolist(),regression_mae_SI=[float(x/y*z) if y else None for x,y,z in zip(mae,den,(.10,.20,.8,1.,.5))],regression_counts=den.astype(int).tolist())
    return rows,times,aux_report
def intervals(rows,base,mixed=True):
    # Paired layout-cluster bootstrap, not independent branch/group sampling.
    assert all((x["seed"],x["arm"],x["control"])==(y["seed"],y["arm"],y["control"]) for x,y in zip(rows,base))
    pairs=[(a,b0) for a,b0 in zip(rows,base) if not mixed or (any(a["safe"]) and not all(a["safe"]))]
    ids=sorted(set(a["seed"] for a,_ in pairs))
    if not ids:return {"seed_clusters":0,"n":0}
    by={i:[(a,z) for a,z in pairs if a["seed"]==i] for i in ids}
    def vals(rr):
        def one(q):
            j=q["choice"];good=[d for d,s in zip(q["progress"],q["safe"]) if s];reg=max(0.,max(good)-(q["progress"][j] if q["safe"][j] else 0.)) if good else 0.
            return np.array([q["safe"][j],q["useful"][j],reg],float)
        return np.mean([one(a)-one(z) for a,z in rr],axis=0)
    point=vals(pairs);rng=np.random.default_rng(4102);rep=np.array([vals([p for i in rng.choice(ids,len(ids),replace=True) for p in by[i]]) for _ in range(1000)])
    return {"seed_clusters":len(ids),"n":len(pairs),"metrics":["safe_rate_difference","useful_rate_difference","regret_difference_m"],"point":point.tolist(),"ci95":np.quantile(rep,[.025,.975],axis=0).T.tolist()}
def run(cache,ref,out,workers,resume=False):
    out.mkdir(parents=True,exist_ok=resume);report={"scope":__doc__,"seed_groups":SEEDS,"arms":ARMS,"horizon":H,"online_promotion":False,"split":{}}
    for split in SEEDS:
        folder=out/split
        if resume and split=="train" and (out/"fit.json").exists():
            courses=json.loads(lzma.decompress((folder/"courses.json.xz").read_bytes()));groups=b.unpack(folder);fit_info=json.loads((out/"fit.json").read_text());mods={k:load_model(out/(k+".npz")) for k in ("contact","direct")}
            assert all(b.sha((out/(k+".npz")).read_bytes())==fit_info[k]["weight_sha256"] for k in mods)
        else:
            courses,groups=collect(cache,ref,split,workers);b.pack(groups,folder);b.write_report(folder,"courses.json.xz",courses);groups=b.unpack(folder)
            if split=="train":
                mods={};fit_info={}
                for key in ("contact","direct"):mods[key],fit_info[key]=fit(groups,out,key=="contact")
                (out/"fit.json").write_text(json.dumps(fit_info,indent=2));print("FROZEN",fit_info,flush=True)
        if split=="train":report["fit"]=fit_info
        rows,times,aux=score(groups,mods);b.write_report(folder,"ranks.json.xz",rows)
        native=b.p.counts(courses,groups);native.update(mixed_groups=sum(any(b.labels(g)[0]) and not all(b.labels(g)[0]) for g in groups),all_safe_groups=sum(all(b.labels(g)[0]) for g in groups),all_risk_groups=sum(not any(b.labels(g)[0]) for g in groups))
        rankings={k:b.summarize(v) for k,v in rows.items()};ci={k:intervals(rows["contact"],rows[k]) for k in ("v31","action","direct","fixed")}
        report["split"][split]=dict(native=native,ranking=rankings,aux=aux,paired_layout_mixed_ci=ci,times=times);(out/"summary.json").write_text(json.dumps(report,indent=2));print("REPORT",split,native,{k:v["mixed"] for k,v in rankings.items()},flush=True)
    def gate(r):
        a=r["ranking"]["contact"]["mixed"]
        return a["groups"]>=5 and all(a["chosen_safe"]>r["ranking"][k]["mixed"]["chosen_safe"] and a["chosen_useful"]>=r["ranking"][k]["mixed"]["chosen_useful"] and a["risk_topk_recall"]>=r["ranking"][k]["mixed"]["risk_topk_recall"] and a["progress_regret_m"]<=r["ranking"][k]["mixed"]["progress_regret_m"] for k in ("v31","action","direct","fixed")) and r["paired_layout_mixed_ci"]["v31"]["ci95"][0][0]>0
    report["screening_gate"]=all(gate(report["split"][s]) for s in ("validation","test"));(out/"summary.json").write_text(json.dumps(report,indent=2));print("GATE",report["screening_gate"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=3);p.add_argument("--resume",action="store_true");a=p.parse_args();torch.set_num_threads(1);c=ensure_assets(a.cache);run(c,fetch_reference(c/"rough_reference_v04"),a.out,a.workers,a.resume)
