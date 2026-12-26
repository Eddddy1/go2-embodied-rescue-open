# SPDX-License-Identifier: Apache-2.0
"""Native carried second-stage action-conditioned risk/progress learning; offline screening only."""
import argparse,hashlib,io,json,lzma,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,mujoco,torch
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_plan_screen_v34 as p
from training_public import terrain_response_world_v28 as v28
from training_public import terrain_residual_world_v25 as v25
from training_public import terrain_joint_world_v31 as v31
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_corridor_route_v27 as v27
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_success_selector_v32 as v32
H=12;NPLAN=9;K=3;UPDATES=1200
SEEDS={sp:{d:list(range(b+40*i,b+40*i+(n+2 if d=="low_friction" else n))) for i,d in enumerate(v21.DOMAINS)} for sp,b,n in (("train",380000,3),("validation",381000,1),("test",382000,2))}
ARMS=("baseline","v32")
class Recorder(v28.w24.Recorder):
    def __init__(self,*a,**k):super().__init__(*a,**k);self.snaps=[]
    def domain_reset(self,*a):
        r=super().domain_reset(*a);self.snaps=[];return r
    def advance(self):
        k=len(self.actions)
        if self.ready and self.course_phase=="SECOND" and k>=H and k%4==0:
            z=np.empty(mujoco.mj_stateSize(self.model,v25.STATE));mujoco.mj_getState(self.model,self.data,z,v25.STATE)
            self.snaps.append(dict(control=k,integration=z,reference_last=self.reference_last.copy(),last=self.last.copy(),cmd=self.cmd.copy(),x=float(self.data.qpos[0]),feature=v28.w24.features(self).copy()))
        return super().advance()
def select(e):
    # Only current measured states and completed prior controls, no branch
    # outcome or later course outcome. Include far and near boundary.
    cand=[];elapsed=np.asarray(e.elapsed)
    for s in e.snaps:
        k=s["control"];f=s["feature"]
        if k<H or not np.all(elapsed[k-H:k]==v28.DECIMATION) or f[41]<.75 or f[2]<.22 or np.max(np.abs(f[39:41]))>.8:continue
        margin=.8-np.max(np.abs(f[39:41]));outward=float(-f[20] if abs(f[39])>abs(f[40]) else f[20])
        cand.append((s,float(margin),outward))
    chosen=[]
    # One best measured state per margin class, then x zones (max8).
    for lo,hi in ((0,.025),(.025,.05),(.05,.09),(.09,.14),(.14,.8)):
        q=[c for c in cand if lo<=c[1]<hi]
        if q:chosen.append(min(q,key=lambda c:(-c[2],c[1],c[0]["control"]))[0])
    for lo,hi in ((1.65,2.05),(2.05,2.60),(2.60,3.4)):
        q=[c for c in cand if lo<=c[0]["x"]<hi and c[0]["control"] not in {s["control"] for s in chosen}]
        if q:chosen.append(min(q,key=lambda c:(c[1],-c[2],c[0]["control"]))[0])
    return sorted(chosen,key=lambda s:s["control"])
def plans(prev,lo,hi):
    prev=np.asarray(prev,np.float64);assert prev.shape==(H,12)
    last=prev[-1];slope=np.clip(last-prev[-2],-.035,.035)
    ramp=np.minimum(np.arange(1,H+1)*.5,2.5)
    ext=last+np.clip(ramp[:,None]*slope[None],-.10,.10)
    # Past cycle, translated to match last issued target; bounded difference
    # and no future actual targets. Candidate 0 retains prior target.
    cyc=last+np.clip(prev-prev[0],-.16,.16)
    result=[np.repeat(last[None],H,axis=0),ext,cyc]
    env=np.minimum(np.arange(1,H+1)/3.,1.)
    for idx,sc in (([0,3,6,9],[1,1,1,1]),([1,4,7,10],[1,1,-1,-1]),([0,3,6,9],[1,-1,1,-1])):
        for sign in (-1,1):
            a=ext.copy();a[:,idx]+=sign*.12*env[:,None]*np.asarray(sc);result.append(a)
    req=np.asarray(result);return req,np.clip(req,lo,hi)
def collect_one(item):
    cache,ref,seed,domain,arm=item;torch.set_num_threads(1);holder=[];old=v21.CourseProbe;oldp=v14.prefix
    class R(Recorder):
        def __init__(self,*a,**k):super().__init__(*a,**k);holder.append(self)
    v21.CourseProbe=R
    if arm=="v32":
        actor=v32.load_actor(ROOT/"models/terrain_success_selector_v32.npz")
        v14.prefix=lambda e:v32.first_prefix(e,actor)
    try:r=v27.candidate((cache,ref,seed,domain,"lower_guard"))
    finally:v21.CourseProbe=old;v14.prefix=oldp
    r["arm"]=arm;e=holder[0];setup=r["setup"];gid=e.terrain_ids[2];co=np.array([setup["friction_scale"],setup["mass_scale"],setup["strip_height_scale"],*e.model.geom_pos[gid,:2],*e.model.geom_size[gid,:2]],np.float32)
    data=[];actions=np.asarray(e.actions)
    # Parent numerical-invalid course retained with no branch eligibility;
    # this prevents solver-corrupted carried-state training. In valid parent
    # courses, retain all branch outcomes including numerical-invalid.
    if r["numeric_valid"]:
        for s in select(e):
            k=s["control"];prev=actions[k-H:k].astype(np.float64);req,targ=plans(prev,e.lo_lim,e.hi_lim);t=time.perf_counter()
            rr=[p.branch(e,s,q,a) for q,a in zip(req,targ)];seconds=time.perf_counter()-t
            assert all(np.array_equal(rr[0]["state"][0],z["state"][0]) for z in rr)
            data.append(dict(seed=seed,domain=domain,arm=arm,control=k,x=s["x"],integration=s["integration"],reference_last=s["reference_last"],last=s["last"],cmd=s["cmd"],condition=co,previous=prev,prior_states=np.asarray(e.record_states[k-H:k],np.float32),prior_commands=np.asarray(e.commands[k-H:k],np.float32),lo=e.lo_lim.copy(),hi=e.hi_lim.copy(),requested=req,action=targ,branches=rr,native_seconds=seconds))
    r["branch_groups"]=len(data);r["second_snapshot_count"]=len(e.snaps)
    return r,data
def collect(cache,ref,split,workers):
    tasks=[(cache,ref,n,d,a) for d,ss in SEEDS[split].items() for n in ss for a in ARMS];courses=[];groups=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r,z in pool.map(collect_one,tasks):
            courses.append(r);groups.extend(z);print(split,r["seed"],r["arm"],r["status"],len(z),flush=True)
    return courses,groups
def labels(g):
    b=g["branches"];safe=np.array([q["status"]=="RUNNING" and len(q["elapsed"])==H and np.all(q["elapsed"]==v28.DECIMATION) for q in b])
    dx=np.array([q["state"][-1,0]-q["state"][0,0] for q in b])
    edge=np.array([max(np.max(np.abs(q["state"][0,39:41])),max(q["edge_m"])) for q in b])
    useful=safe&(dx>=.02)&(edge<=.79)&np.array([q["state"][-1,41]>=.85 for q in b])
    return safe,useful,dx
def features(g,action=True):
    init=g["branches"][0]["state"][0]
    # No future labels/features. Action plan is known before branch execution.
    states=np.repeat(np.r_[init,g["previous"][-1],g["prior_commands"].mean(0),g["cmd"]][None],NPLAN,axis=0).astype(np.float32)
    if not action:return states
    target=g["action"];delta=target-init[None,None,7:19];past=g["previous"][-1]
    feat=np.concatenate([states,delta[:,0],delta.mean(1),delta[:,-1],delta.std(1),np.max(np.abs(target-past),axis=1)],axis=1)
    return feat.astype(np.float32)
class Ranker(nn.Module):
    def __init__(self,dim):
        super().__init__();self.register_buffer("mean",torch.zeros(dim));self.register_buffer("std",torch.ones(dim));self.net=nn.Sequential(nn.Linear(dim,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2))
    def forward(self,x):return self.net((x-self.mean)/self.std)
def fit(groups,out,action):
    torch.manual_seed(3801);torch.set_num_threads(1);rng=np.random.default_rng(3801)
    X=np.asarray([features(g,action) for g in groups]);Y=np.asarray([~labels(g)[0] for g in groups],np.float32);P=np.asarray([labels(g)[2] for g in groups],np.float32)
    if len(X)<4 or not np.any(Y==0) or not np.any(Y==1):raise RuntimeError("insufficient actual safe/unsafe train branch labels")
    mixed=np.where((Y.sum(1)>0)&(Y.sum(1)<NPLAN))[0]
    if len(mixed)<2:raise RuntimeError("insufficient native mixed-risk groups")
    m=Ranker(X.shape[-1]);m.mean.copy_(torch.tensor(X.reshape(-1,X.shape[-1])).mean(0));m.std.copy_(torch.tensor(X.reshape(-1,X.shape[-1])).std(0).clamp_min(.02));opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);curve=[]
    for i in range(UPDATES):
        # 50% groups sampled from mixed risk, 50% all groups; preserve pure
        # all-risk/all-safe examples. Both ablations receive same groups.
        ix=np.r_[rng.integers(len(X),size=12),rng.choice(mixed,size=12)]
        x=torch.tensor(X[ix]);y=torch.tensor(Y[ix]);p=torch.tensor(P[ix]);z=m(x);logit=z[:,:,0];dx=z[:,:,1]*.10
        loss=nn.functional.binary_cross_entropy_with_logits(logit,y)+.7*nn.functional.smooth_l1_loss(dx,p,beta=.02)
        # Within-group risk ordering, only genuine safe/unsafe pairs.
        pair=y[:,:,None]*(1-y[:,None,:]);rank=(nn.functional.softplus(-(logit[:,:,None]-logit[:,None,:]))*pair).sum()/pair.sum().clamp_min(1)
        loss=loss+.5*rank;opt.zero_grad();loss.backward();opt.step()
        if i%100==0 or i==UPDATES-1:curve.append([i+1,float(loss)])
    path=out/("action.npz" if action else "state.npz");np.savez_compressed(path,**{k:v.detach().numpy() for k,v in m.state_dict().items()});m.eval()
    return m,{"updates":UPDATES,"curve":curve,"mixed_groups":len(mixed),"safe":int(np.sum(Y==0)),"unsafe":int(np.sum(Y==1)),"weight_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
def load_model(path):
    with np.load(path,allow_pickle=False) as z:
        m=Ranker(len(z["mean"]));sd=m.state_dict()
        if set(z.files)!=set(sd):raise ValueError("schema")
        for k,v in sd.items():
            a=z[k]
            if a.dtype!=np.float32 or a.shape!=tuple(v.shape) or not np.isfinite(a).all() or (k=="std" and np.any(a<=0)):raise ValueError(k)
            sd[k]=torch.tensor(a)
    m.load_state_dict(sd);m.eval();return m
def sha(b):return hashlib.sha256(b).hexdigest()
def pack(groups,root):
    root.mkdir(parents=True,exist_ok=False);entries=[];parts=[];buf=[];size=0
    def flush():
        nonlocal buf,size
        if not buf:return
        raw=b''.join(x for _,x in buf);z=lzma.compress(raw,preset=6);p=root/f'groups_{len(parts):02}.bin.xz';assert len(z)<880000;p.write_bytes(z);parts.append(dict(file=p.name,sha256=sha(z),raw_sha256=sha(raw)));offset=0
        for i,b in buf:entries[i].update(part=p.name,offset=offset,length=len(b),sha256=sha(b));offset+=len(b)
        buf=[];size=0
    for i,g in enumerate(groups):
        d={k:g[k] for k in ('integration','reference_last','last','cmd','condition','previous','prior_states','prior_commands','lo','hi','requested','action')}
        for j,q in enumerate(g['branches']):
            for k in ('state','elapsed','normal_N','edge_m','torque_saturation'):d[f'{j}_{k}']=q[k]
        b=io.BytesIO();np.savez_compressed(b,**d);raw=b.getvalue()
        if size+len(raw)>800000:flush()
        entries.append({k:g[k] for k in ('seed','domain','arm','control','x','native_seconds')}|{'statuses':[q['status'] for q in g['branches']]})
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
            g={k:e[k] for k in ('seed','domain','arm','control','x','native_seconds')}
            g.update({k:z[k].copy() for k in ('integration','reference_last','last','cmd','condition','previous','prior_states','prior_commands','lo','hi','requested','action')})
            g['branches']=[dict(status=s,**{k:z[f'{i}_{k}'].copy() for k in ('state','elapsed','normal_N','edge_m','torque_saturation')}) for i,s in enumerate(e['statuses'])]
        groups.append(g)
    return groups


def score(groups,models):
    result={k:[] for k in models}
    times={k:0. for k in models}
    for g in groups:
        safe,useful,dx=labels(g);init=g["branches"][0]["state"][0];cond=g["condition"]
        for name,m in models.items():
            t=time.perf_counter()
            if name in ("action","state"):
                with torch.no_grad():z=m(torch.tensor(features(g,name=="action"))).numpy()
                risk=1/(1+np.exp(-np.clip(z[:,0],-40,40)));pred_dx=.1*z[:,1];utility=pred_dx-.12*risk;accept=risk<.5
            elif name=="fixed":
                risk=np.arange(NPLAN,dtype=float)*0.;utility=-np.arange(NPLAN,dtype=float);accept=np.ones(NPLAN,bool)
            else:
                a=np.repeat(init[None],NPLAN,axis=0);co=np.repeat(cond[None],NPLAN,axis=0);chain=[a.copy()]
                for h in range(H):
                    if name=="geometry":b=a.copy()
                    elif name=="cv":b=v25.integ(torch.tensor(a),torch.tensor(a[:,19:37])).numpy()
                    else:b=m.predict(a,g["action"][:,h],co)[0]
                    a=b;chain.append(a.copy())
                risk,utility=p.rank_values(np.stack(chain,axis=1));accept=risk<0
            times[name]+=time.perf_counter()-t
            assert np.isfinite(risk).all() and np.isfinite(utility).all()
            top=np.argsort(-risk,kind="stable")[:K];choice=int(np.argmax(utility));ok=np.where(accept)[0];chosen=int(ok[np.argmax(utility[ok])]) if len(ok) else -1
            result[name].append(dict(seed=g["seed"],domain=g["domain"],arm=g["arm"],control=g["control"],safe=safe.tolist(),useful=useful.tolist(),progress=dx.tolist(),risk=risk.tolist(),utility=utility.tolist(),top_risk=top.tolist(),choice=choice,abstain_choice=chosen))
    return result,times
def metrics(rows):
    n=len(rows);risks=sum(sum(not v for v in q["safe"]) for q in rows);tp=sum(sum(not q["safe"][j] for j in q["top_risk"]) for q in rows);safe=sum(q["safe"][q["choice"]] for q in rows);use=sum(q["useful"][q["choice"]] for q in rows);regret=[];aregret=[]
    selected=[q for q in rows if q["abstain_choice"]>=0]
    for q in rows:
        good=[d for d,s in zip(q["progress"],q["safe"]) if s]
        if good:
            for key,arr in (("choice",regret),("abstain_choice",aregret)):
                j=q[key];x=q["progress"][j] if j>=0 and q["safe"][j] else 0.;arr.append(max(0.,max(good)-x))
    return dict(groups=n,plans=n*NPLAN,actual_risks=risks,risk_topk_recall=tp/risks if risks else None,risk_topk_precision=tp/(n*K) if n else None,chosen_safe=safe,chosen_useful=use,oracle_safe_groups=sum(any(q["safe"]) for q in rows),oracle_useful_groups=sum(any(q["useful"]) for q in rows),progress_regret_m=float(np.mean(regret)) if regret else None,abstention=n-len(selected),abstain_chosen_safe=sum(q["safe"][q["abstain_choice"]] for q in selected),abstain_chosen_useful=sum(q["useful"][q["abstain_choice"]] for q in selected),abstain_progress_regret_m=float(np.mean(aregret)) if aregret else None)
def summarize(rows):
    return {"all":metrics(rows),"mixed":metrics([q for q in rows if any(q["safe"]) and not all(q["safe"])]),"all_safe":metrics([q for q in rows if all(q["safe"])]),"all_risk":metrics([q for q in rows if not any(q["safe"])]),"domains":{d:metrics([q for q in rows if q["domain"]==d]) for d in v21.DOMAINS}}
def write_report(out,name,rep):
    raw=lzma.compress(json.dumps(rep,separators=(",",":")).encode());p=out/name
    if len(raw)<880000:p.write_bytes(raw)
    else:
        parts=[]
        for i in range(0,len(raw),800000):
            f=out/f"{name}.part{i//800000:02}";z=raw[i:i+800000];f.write_bytes(z);parts.append({"file":f.name,"sha256":sha(z)})
        (out/f"{name}.index.json").write_text(json.dumps({"sha256":sha(raw),"parts":parts},indent=2))
def run(cache,ref,out,workers,resume=False):
    out.mkdir(parents=True,exist_ok=resume);train={}
    report={"scope":__doc__,"horizon":H,"plans":NPLAN,"seed_groups":SEEDS,"split":{},"online_promotion":False}
    for split in SEEDS:
        if resume and split=="train" and (out/"fit.json").exists():
            courses=json.loads(lzma.decompress((out/split/"courses.json.xz").read_bytes()));groups=unpack(out/split);train=json.loads((out/"fit.json").read_text())
            action=load_model(out/"action.npz");state=load_model(out/"state.npz")
            assert all(sha((out/(k+".npz")).read_bytes())==train[k]["weight_sha256"] for k in train)
        else:
            courses,groups=collect(cache,ref,split,workers);pack(groups,out/split);write_report(out/split,"courses.json.xz",courses);groups=unpack(out/split)
            if split=="train":
                action,train["action"]=fit(groups,out,True);state,train["state"]=fit(groups,out,False)
                (out/"fit.json").write_text(json.dumps(train,indent=2));print("FROZEN",train,flush=True)
        if split=="train":report["fit"]=train
        models={"fixed":None,"geometry":None,"cv":None,"v31":v31.load_model(ROOT/"models/terrain_joint_world_joint_v31.npz"),"action":action,"state":state}
        rows,times=score(groups,models);write_report(out/split,"ranks.json.xz",rows)
        native=p.counts(courses,groups);native["mixed_groups"]=sum(any(labels(g)[0]) and not all(labels(g)[0]) for g in groups);native["all_safe_groups"]=sum(all(labels(g)[0]) for g in groups);native["all_risk_groups"]=sum(not any(labels(g)[0]) for g in groups)
        report["split"][split]={"native":native,"ranking":{k:summarize(v) for k,v in rows.items()},"times":times}
        (out/"summary.json").write_text(json.dumps(report,indent=2));print("REPORT",split,native,{k:summarize(v)["mixed"] for k,v in rows.items()},flush=True)
    test=report["split"]["test"]["ranking"];val=report["split"]["validation"]["ranking"]
    def gate(z):
        a=z["action"]["mixed"];b=z["v31"]["mixed"]
        return a["groups"]>=5 and a["chosen_safe"]>b["chosen_safe"] and a["chosen_useful"]>=b["chosen_useful"] and a["risk_topk_recall"]>=b["risk_topk_recall"] and a["progress_regret_m"]<=b["progress_regret_m"] and all(z["action"]["all"][k]>=z["v31"]["all"][k] for k in ("chosen_safe","chosen_useful"))
    report["screening_gate"]=gate(val) and gate(test);(out/"summary.json").write_text(json.dumps(report,indent=2));print("GATE",report["screening_gate"],flush=True)
if __name__=="__main__":
    p0=argparse.ArgumentParser();p0.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p0.add_argument("--out",type=Path,required=True);p0.add_argument("--workers",type=int,default=3);p0.add_argument("--resume",action="store_true");a=p0.parse_args();torch.set_num_threads(1);c=ensure_assets(a.cache);run(c,fetch_reference(c/"rough_reference_v04"),a.out,a.workers,a.resume)
