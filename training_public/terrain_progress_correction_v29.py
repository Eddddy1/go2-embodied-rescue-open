# SPDX-License-Identifier: Apache-2.0
"""Warm-started native progress correction; multi-label curriculum with actual matched futures."""
import argparse,copy,hashlib,json,lzma
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_controllability_v26 as v26
from training_public import terrain_failure_cache_v23 as v23
from training_public.terrain_direct_distill_v20 import load_actor,teacher_action,export_net
from training_public.terrain_envelope_v10 import digest
C={"train":list(range(290700,290716)),"validation":list(range(290940,290952)),"test":list(range(290960,290976)),"budget":48,"uniform_reserved":10,"quota":2,"horizon":32,"updates":800,"workers":3,"seed":290981,"lr":.00012}
ARMS=("prior_curriculum","progress_aware")
OPTIONS=("learner","reference","blend50","blend25")
INIT=ROOT/"models/terrain_controllability_init_controllable_v26b.npz"
def collect(e,seed,flat,actor,episode):
    c,st,dom=v23.settle(e,seed,flat,actor);pool=[];trace=[];origin=e.data.qpos[:2].copy();start=e.substeps;controls=0
    if c is None:return dict(seed=seed,flat=flat,onset=False,status=st,success=False,progress_m=0.,step_pairs=0,native_substeps=e.substeps,max_normal_force_N=e.max_normal,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,warning_count=e.warning_count,controls=0),pool
    o=c.state();st="TIMEOUT"
    for k in range(v23.MAX if not flat else 180):
        cat,tags,meta=v26.strata(e,c)
        if k%8==0 or (any(z in tags for z in ("tilt","edge","snag","stall","support_transition")) and k%4==0):
            s=v23.snap(e,c,seed,flat,seed,episode,k,cat);s.update(tags=tags,measured=meta,observed=o.copy(),prior_action=actor(o).copy());pool.append(s)
        a=actor(o);o,ss,row=v23.step(e,c,o,a);controls+=1
        if k%10==0 or ss!="RUNNING":trace.append([k,*e.data.qpos[:3].tolist(),*e.data.qvel[:2].tolist(),float(e.data.xmat[e.base,8]),e.max_edge,e.max_normal])
        if ss!="RUNNING":st=ss;break
    for s in pool:s["outcome"]=st
    return dict(seed=seed,flat=flat,onset=True,status=st,success=st=="SUCCESS",progress_m=float(e.data.qpos[0]-origin[0]),final_xy=e.data.qpos[:2].tolist(),step_pairs=c.step_pairs,unloads=c.unloads,recontacts=c.recontacts,native_substeps=e.substeps,post_support_substeps=e.substeps-start,max_normal_force_N=e.max_normal,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,warning_count=e.warning_count,cache_states=len(pool),controls=controls,trace=trace),pool
def future(e,s,actor,option):
    c=v23.restore(e,s,actor);o=c.state();d=e.data;x0=float(d.qpos[0]);up0=float(d.xmat[e.base,8]);start=e.substeps;pair0=c.step_pairs;rows=[];st="RUNNING";minup=up0;edge=0.;nf=0.;support=0;zero=0;maxzero=0
    alpha={"learner":0.,"reference":1.,"blend50":.5,"blend25":.25}[option]
    for k in range(C["horizon"]):
        base=actor(o);a=base if alpha==0 else ((1-alpha)*base+alpha*teacher_action(e)).astype(np.float32)
        o,st,row=v23.step(e,c,o,a,status_goal=True);rows.append(row)
        minup=min(minup,float(d.xmat[e.base,8]));lo,hi=e.envelope.bounds(d);edge=max(edge,abs(lo[1]),abs(hi[1]));nf=max(nf,float(row["next_nonfoot"]))
        loaded=int(np.sum(row["next_foot"][:,0]>5));support+=int(loaded>=2);zero=zero+1 if loaded==0 else 0;maxzero=max(maxzero,zero)
        if st!="RUNNING":break
    return {"option":option,"status":st,"controls":len(rows),"native_substeps":e.substeps-start,"progress_m":float(d.qpos[0]-x0),"start_upright":up0,"final_upright":float(d.xmat[e.base,8]),"min_upright":minup,"edge_m":edge,"nonfoot_N":nf,"step_pairs":int(c.step_pairs-pair0),"support_fraction":support/max(1,len(rows)),"max_zero_support_controls":maxzero,"max_normal_N":float(e.max_normal),"trace_sha256":digest(np.asarray([r["next_integration"] for r in rows]))},rows
def is_safe(q):
    return bool(q["status"] in ("RUNNING","SUCCESS") and (q["controls"]==C["horizon"] or q["status"]=="SUCCESS") and q["min_upright"]>.75 and q["final_upright"]>.85 and q["final_upright"]>=q["start_upright"]-.10 and q["edge_m"]<.78 and q["nonfoot_N"]<70. and q["support_fraction"]>=.60 and q["max_zero_support_controls"]<=3)
def useful(q,b):
    return bool(is_safe(q) and (q["status"]=="SUCCESS" and b["status"]!="SUCCESS" or q["progress_m"]>=.03 and (q["progress_m"]-b["progress_m"]>=.015 or b["status"] in v23.RISK) and q["final_upright"]>=b["final_upright"]-.03 and q["step_pairs"]>=b["step_pairs"]-1))
def query(e,s,actor):
    info={"seed":s["seed"],"category":s["cat"],"tags":s["tags"],"learner_outcome":s["outcome"],"cache_step":s["step"],"start":s["measured"],"pre_guard":v26.pre_guard(s),"accepted":False,"safe":False,"useful":False,"chosen":None,"futures":None}
    if not info["pre_guard"]:info["reason"]="PRE_GUARD_ABSTAIN";return info,[],[]
    pairs=[future(e,s,actor,k) for k in OPTIONS];b=pairs[0][0];qs=[q for q,_ in pairs];good=[i for i in range(1,len(OPTIONS)) if useful(qs[i],b)]
    safe=[i for i in range(1,len(OPTIONS)) if is_safe(qs[i])]
    selected=max(good,key=lambda i:(qs[i]["status"]=="SUCCESS",qs[i]["progress_m"],qs[i]["step_pairs"],qs[i]["support_fraction"],-qs[i]["edge_m"])) if good else None
    info.update(safe=bool(safe),useful=bool(good),accepted=bool(good),chosen=None if selected is None else OPTIONS[selected],reason="ACCEPT_PROGRESS" if good else "SAFE_NO_POSITIVE_GAIN" if safe else "NO_SAFE_TEACHER",futures=qs,progress_gain_m=0. if selected is None else qs[selected]["progress_m"]-b["progress_m"])
    return info,pairs,[] if selected is None else pairs[selected][1]
def select(pool,remaining,rng,arm,j,primary_counts,tag_counts,primary_post,post):
    if j<C["uniform_reserved"]:return int(rng.choice(remaining)),"uniform_reserved"
    if arm=="prior_curriculum":
        # Same primary controllability rule as v26, same budget and floor.
        return v26.select(pool,remaining,rng,"controllable",j,primary_counts,primary_post)
    available=[k for k in v26.CATS if any(k in pool[i]["tags"] for i in remaining)]
    unmet=[k for k in available if tag_counts[k]<C["quota"]]
    if unmet:
        k=min(unmet,key=lambda z:(tag_counts[z],v26.CATS.index(z)));return int(rng.choice([i for i in remaining if k in pool[i]["tags"]])),"multitag_quota"
    def score(k):
        u,s,g,n=post[k]
        mean=g/max(1,n);return rng.beta(*u)*rng.beta(*s)*(.3+min(2.,max(0.,mean)/.10))+.20/np.sqrt(1+tag_counts[k])+.06*(k!="tracking")
    k=max(available,key=score);return int(rng.choice([i for i in remaining if k in pool[i]["tags"]])),"progress_posterior"
def write_query(out,arm,j,s,pairs):
    rows=[];options=[]
    for i,(q,r) in enumerate(pairs):rows+=r;options += [i]*len(r)
    data={"teacher":np.array([int(i!=0) for i in options],np.int8),"option":np.asarray(options,np.int8)}
    if rows:
        for k in ("integration","next_integration","obs","action","q_target","status","native_substeps","foot","next_foot","body_bounds","next_body_bounds","upright","next_upright","nonfoot","next_nonfoot"):data[k]=np.asarray([r[k] for r in rows])
    p=out/f"{arm}_r0_{j:02}.npz";np.savez_compressed(p,**data)
    return {"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size,"rows":len(rows),"snapshot":v26.snap_json(s)}
def fit(out,labels,anchor,base):
    torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"]);n=v23.model_from(INIT);op=torch.optim.AdamW(n.parameters(),lr=C["lr"],weight_decay=.0001)
    ax,ay=map(torch.from_numpy,anchor);bx,by=map(lambda a:torch.from_numpy(a.astype(np.float32)),base)
    if labels:
        x=torch.from_numpy(np.asarray([r["obs"] for r in labels],np.float32));y=torch.from_numpy(np.asarray([r["action"] for r in labels],np.float32))
    curve=[]
    for i in range(C["updates"]):
        ia=rng.integers(len(ax),size=64);ib=rng.integers(len(bx),size=32);loss=.3*torch.nn.functional.smooth_l1_loss(n(ax[ia]),ay[ia],beta=.10)+.1*torch.nn.functional.smooth_l1_loss(n(bx[ib]),by[ib],beta=.10)
        if labels:
            ic=rng.integers(len(x),size=64);loss+=.6*torch.nn.functional.smooth_l1_loss(n(x[ic]),y[ic],beta=.10)
        else:loss+=.6*torch.nn.functional.smooth_l1_loss(n(ax[ia]),ay[ia],beta=.10)
        op.zero_grad();loss.backward();op.step()
        if i%100==0 or i==C["updates"]-1:curve.append([i+1,float(loss.detach())])
    export_net(n,out);return curve
def arm_worker(task):
    cache,ref,out,arm,pool,anchor=task;torch.set_num_threads(1);v26.C.update(C);e=v23.new_probe(cache,ref);actor=load_actor(INIT);rng=np.random.default_rng(C["seed"])
    remaining=list(range(len(pool)));primary_count=Counter();tag_count=Counter();primary_post={k:[[1.,1.],[1.,1.]] for k in v26.CATS};post={k:[[1.,1.],[1.,1.],0.,0] for k in v26.CATS};br=[];labels=[];manifest=[]
    for j in range(C["budget"]):
        if not remaining:remaining=list(range(len(pool)))
        i,reason=select(pool,remaining,rng,arm,j,primary_count,tag_count,primary_post,post);remaining.remove(i);s=pool[i]
        info,pairs,l=query(e,s,actor);info.update(id=j,selection=reason);br.append(info);labels+=l
        primary_count[s["cat"]]+=1;tag_count.update(s["tags"])
        u,sa=primary_post[s["cat"]];u[0]+=int(info["useful"]);u[1]+=int(not info["useful"]);sa[0]+=int(info["safe"]);sa[1]+=int(not info["safe"])
        for k in s["tags"]:
            u,sa,g,n=post[k];u[0]+=int(info["useful"]);u[1]+=int(not info["useful"]);sa[0]+=int(info["safe"]);sa[1]+=int(not info["safe"])
            post[k][2]+=max(0.,info.get("progress_gain_m",0.));post[k][3]+=1
        manifest.append(write_query(out/"pairs",arm,j,s,pairs))
    curve=fit(out/f"{arm}_final.npz",labels,anchor,v23.base_labels())
    q={"arm":arm,"attempts":len(br),"pre_guard_abstain":sum(not x["pre_guard"] for x in br),"safe":sum(x["safe"] for x in br),"accepted":sum(x["accepted"] for x in br),"labels":len(labels),"selected_primary":dict(primary_count),"selected_tags":dict(tag_count),"selection_reasons":dict(Counter(x["selection"] for x in br)),"chosen_options":dict(Counter(x["chosen"] for x in br if x["chosen"])),"posterior":post,"primary_posterior":primary_post,"curve":curve,"updates":C["updates"],"branches":br,"manifest":manifest,"native_substeps":sum(y["native_substeps"] for x in br if x["futures"] for y in x["futures"])}
    (out/f"{arm}_training.json.xz").write_bytes(lzma.compress(json.dumps(q).encode()));print(arm,{k:q[k] for k in ("attempts","pre_guard_abstain","safe","accepted","labels","selected_primary","selected_tags","selection_reasons","chosen_options","native_substeps")},flush=True);return arm,q
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache/rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--mode",choices=("train","test"),default="train");a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(a.reference_cache);torch.set_num_threads(1)
    if a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=False);(a.output/"pairs").mkdir();e=v23.new_probe(cache,ref);actor=load_actor(INIT);cases=[];pool=[]
        for ep,s in enumerate(C["train"]):
            flat=(ep%4)<2;info,ss=collect(e,s,flat,actor,ep);cases.append(info);pool+=ss;print("cache",s,info["status"],len(ss),flush=True)
        failed=[s for s in pool if s["outcome"]!="SUCCESS"];eligible=failed or pool
        assert eligible
        anchor=(np.asarray([s["observed"] for s in pool],np.float32),np.asarray([s["prior_action"] for s in pool],np.float32))
        # Compact actual anchor samples; exact per-shard hashes.
        files=[]
        for i in range(0,len(pool),500):
            f=a.output/f"anchor_{i//500:02}.npz";np.savez_compressed(f,observations=anchor[0][i:i+500],actions=anchor[1][i:i+500]);files.append({"file":f.name,"sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"rows":len(anchor[0][i:i+500])})
        common={"config":C,"cases":cases,"rollout":v23.metrics(cases),"cache_states":len(pool),"eligible_states":len(eligible),"failed_only":bool(failed),"candidate_primary":dict(Counter(s["cat"] for s in eligible)),"candidate_tags":dict(Counter(k for s in eligible for k in s["tags"])),"missing_tags":[k for k in v26.CATS if not any(k in s["tags"] for s in eligible)],"anchor_files":files,"anchor_obs_sha256":digest(anchor[0]),"anchor_action_sha256":digest(anchor[1])}
        (a.output/"common.json.xz").write_bytes(lzma.compress(json.dumps(common).encode()))
        with ProcessPoolExecutor(max_workers=2) as pool:result=dict(pool.map(arm_worker,[(cache,ref,a.output,arm,eligible,anchor) for arm in ARMS]))
    models={arm:a.output/f"{arm}_final.npz" for arm in ARMS};models["initial_v26b"]=INIT
    split="validation" if a.mode=="train" else "test"
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:res=dict(pool.map(v26.eval_arm,[(cache,ref,arm,model,C[split]) for arm,model in models.items()]))
    gate=all(v23.gate(res["progress_aware"]["summary"],res[k]["summary"]) for k in models if k!="progress_aware")
    (a.output/(split+".json.xz")).write_bytes(lzma.compress(json.dumps({"config":C,"split":split,"arms":res,"gate":gate}).encode()));print(split,{k:r["summary"] for k,r in res.items()},gate,flush=True)
if __name__=="__main__":main()
