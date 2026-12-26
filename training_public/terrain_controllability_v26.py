# SPDX-License-Identifier: Apache-2.0
"""Controllability-aware actual failed-state curriculum, paired teacher/learner native futures."""
import argparse,copy,gzip,hashlib,json,lzma
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_failure_cache_v23 as v
from training_public.terrain_direct_distill_v20 import load_actor,teacher_action
from training_public.terrain_motion_model_v11 import yaw
from training_public.terrain_envelope_v10 import digest
ARMS=("uniform","thompson","controllable")
CATS=("tilt","edge","snag","stall","support_transition","tracking")
C={"train":[list(range(260700,260712)),list(range(260720,260732))],"validation":list(range(260940,260952)),"test":list(range(260960,260976)),"budget":40,"uniform_reserved":8,"quota":2,"horizon":16,"updates":800,"workers":3,"seed":260981}
def strata(e,c):
    d=e.data;lo,hi=e.envelope.bounds(d);f,nf=e.foot_info();load=int(np.sum(f[:,0]>5));up=float(d.xmat[e.base,8]);edge=float(max(abs(lo[1]),abs(hi[1])));vx=float(d.qvel[0]);snag=float(np.max(f[:,2]))
    tags=[]
    if up<.90 or abs(d.qvel[3])+abs(d.qvel[4])>2.:tags.append("tilt")
    if edge>.68:tags.append("edge")
    if snag>5 and vx<.12:tags.append("snag")
    if c.k>20 and vx<.08:tags.append("stall")
    if load in (2,3) or bool(np.any(c.previous_loaded!=(f[:,0]>5))):tags.append("support_transition")
    if not tags:tags.append("tracking")
    return tags[0],tags,{"upright":up,"edge":edge,"loaded":load,"nonfoot_N":float(nf),"snag_N":snag,"vx":vx}
def collect(e,seed,flat,actor,arm,ri,episode):
    c,st,dom=v.settle(e,seed,flat,actor);pool=[];trace=[];origin=e.data.qpos[:2].copy();start=e.substeps;controls=0
    if c is None:return dict(seed=seed,flat=flat,onset=False,status=st,success=False,progress_m=0.,step_pairs=0,native_substeps=e.substeps,max_normal_force_N=e.max_normal,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,warning_count=e.warning_count,controls=0),pool
    o=c.state();st="TIMEOUT"
    for k in range(v.MAX if not flat else 180):
        cat,tags,meta=strata(e,c)
        if k%8==0 or (cat!="tracking" and k%4==0):
            ss=v.snap(e,c,seed,flat,seed,episode,k,cat);ss.update(tags=tags,measured=meta);pool.append(ss)
        a=actor(o);o,ss,row=v.step(e,c,o,a);controls+=1
        if k%10==0 or ss!="RUNNING":trace.append([k,*e.data.qpos[:3].tolist(),*e.data.qvel[:2].tolist(),float(e.data.xmat[e.base,8]),e.max_edge,e.max_normal])
        if ss!="RUNNING":st=ss;break
    for s in pool:s["outcome"]=st
    return dict(seed=seed,flat=flat,onset=True,status=st,success=st=="SUCCESS",progress_m=float(e.data.qpos[0]-origin[0]),final_xy=e.data.qpos[:2].tolist(),step_pairs=c.step_pairs,unloads=c.unloads,recontacts=c.recontacts,native_substeps=e.substeps,post_support_substeps=e.substeps-start,max_normal_force_N=e.max_normal,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,warning_count=e.warning_count,cache_states=len(pool),controls=controls,trace=trace),pool
def snap_json(s):
    def conv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,dict):return {k:conv(a) for k,a in x.items()}
        if isinstance(x,(tuple,list)):return [conv(a) for a in x]
        return x
    z=conv(s);z["integration_sha256"]=digest(s["integration"]);return z
def from_json(s):
    t=copy.deepcopy(s);t["integration"]=np.array(t["integration"],np.float64)
    assert digest(t["integration"])==t["integration_sha256"]
    for k,dt in (("reference_last",np.float32),("last",np.float64),("cmd",np.float64)):t[k]=np.array(t[k],dt)
    for k,dt in (("prev",np.float32),("in_air",bool),("start_foot",np.float64),("air_forward",np.float64),("previous_loaded",bool)):t["ctrl"][k]=np.array(t["ctrl"][k],dt)
    return t
def future(e,s,actor,teacher):
    c=v.restore(e,s,actor);o=c.state();d=e.data;x0=float(d.qpos[0]);up0=float(d.xmat[e.base,8]);start=e.substeps;pair0=c.step_pairs;rows=[];st="RUNNING";minup=up0;edge=0.;nf=0.
    for k in range(C["horizon"]):
        a=teacher_action(e) if teacher else actor(o)
        o,st,row=v.step(e,c,o,a,status_goal=True);rows.append(row)
        minup=min(minup,float(d.xmat[e.base,8]));lo,hi=e.envelope.bounds(d);edge=max(edge,abs(lo[1]),abs(hi[1]));nf=max(nf,float(row["next_nonfoot"]))
        if st!="RUNNING":break
    return {"status":st,"controls":len(rows),"native_substeps":e.substeps-start,"progress_m":float(d.qpos[0]-x0),"start_upright":up0,"final_upright":float(d.xmat[e.base,8]),"min_upright":minup,"edge_m":edge,"nonfoot_N":nf,"step_pairs":int(c.step_pairs-pair0),"max_normal_N":float(e.max_normal),"trace_sha256":digest(np.asarray([r["next_integration"] for r in rows]))},rows
def pre_guard(s):
    m=s["measured"]
    return bool(m["upright"]>=.76 and m["edge"]<.78 and m["loaded"]>=2 and m["nonfoot_N"]<100. and s["warning_count"]==0)
def paired(e,s,actor):
    info={"seed":s["seed"],"category":s["cat"],"tags":s["tags"],"learner_outcome":s["outcome"],"cache_step":s["step"],"start":s["measured"],"pre_guard":pre_guard(s),"accepted":False,"safe":False,"useful":False}
    if not info["pre_guard"]:info.update(reason="PRE_GUARD_ABSTAIN",teacher=None,learner=None);return info,[],[]
    learner,lr=future(e,s,actor,False);teacher,tr=future(e,s,actor,True)
    safe=teacher["status"] in ("RUNNING","SUCCESS") and (teacher["controls"]==C["horizon"] or teacher["status"]=="SUCCESS") and teacher["min_upright"]>.75 and teacher["final_upright"]>.85 and teacher["final_upright"]>=teacher["start_upright"]-.10 and teacher["edge_m"]<.78 and teacher["nonfoot_N"]<70.
    # compare actual future, not simply easy teacher progress
    gain=teacher["progress_m"]-learner["progress_m"]
    useful=safe and (teacher["status"]=="SUCCESS" and learner["status"]!="SUCCESS" or learner["status"] in v.RISK or (gain>.012 and teacher["final_upright"]>=learner["final_upright"]-.03) or (teacher["final_upright"]>learner["final_upright"]+.025 and gain>=-.010) or (teacher["step_pairs"]>learner["step_pairs"] and gain>=.0))
    info.update(safe=bool(safe),useful=bool(useful),accepted=bool(useful),reason="ACCEPT_USEFUL" if useful else "SAFE_NOT_USEFUL" if safe else "TEACHER_UNSAFE",teacher=teacher,learner=learner,paired_progress_gain_m=gain)
    return info,lr,tr
def select(pool,remaining,rng,arm,j,counts,post):
    available=[k for k in CATS if any(pool[i]["cat"]==k for i in remaining)]
    if arm=="uniform" or (arm=="controllable" and j<C["uniform_reserved"]):
        return int(rng.choice(remaining)),"uniform_reserved" if arm=="controllable" else "uniform"
    if arm=="controllable":
        unmet=[k for k in available if counts[k]<C["quota"]]
        if unmet:
            cat=min(unmet,key=lambda k:(counts[k],CATS.index(k)));return int(rng.choice([i for i in remaining if pool[i]["cat"]==cat])),"coverage_quota"
        def score(k):
            # Separate usefulness and physical safety posteriors; optimism plus
            # exploration bonus prevents only easy tracking labels.
            u,s=post[k];return rng.beta(*u)*rng.beta(*s)+.20/np.sqrt(1+counts[k])+.06*(k!="tracking")
        cat=max(available,key=score);reason="controllability_posterior"
    else:
        cat=max(available,key=lambda k:rng.beta(*post[k][0]));reason="thompson"
    return int(rng.choice([i for i in remaining if pool[i]["cat"]==cat])),reason
def write_pair(out,arm,ri,bid,s,lr,tr):
    # Each selected exact snapshot JSON + actual branch trajectories in
    # numeric arrays; no external weights and no on-policy synthetic states.
    rows=lr+tr;data={}
    if rows:
        for k in ("integration","next_integration","obs","action","q_target","status","native_substeps","foot","next_foot","body_bounds","next_body_bounds","upright","next_upright","nonfoot","next_nonfoot"):data[k]=np.asarray([r[k] for r in rows])
        data["teacher"]=np.array([0]*len(lr)+[1]*len(tr),np.int8)
    else:data["teacher"]=np.empty(0,np.int8)
    p=out/f"{arm}_r{ri}_{bid:02}.npz";np.savez_compressed(p,**data)
    return {"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size,"rows":len(rows),"snapshot":snap_json(s)}
def fit_arm(task):
    cache,path,out,arm=task;torch.set_num_threads(1);e=v.new_probe(cache,path);initial=ROOT/"models/terrain_direct_distill_v20.npz";base=v.base_labels();p=initial;labels=[];rounds=[];rng=np.random.default_rng(C["seed"]);post={k:[[1.,1.],[1.,1.]] for k in CATS};data=out/"pairs";data.mkdir(exist_ok=True)
    manifests=[]
    for ri,seeds in enumerate(C["train"]):
        actor=load_actor(p);pool=[];cases=[]
        for ep,s in enumerate(seeds):
            flat=(ep%4)<2;info,ss=collect(e,s,flat,actor,arm,ri,ep);cases.append(info);pool.extend(ss)
        if not pool:raise RuntimeError("empty actual cache")
        # Same failed-state eligibility policy for all arms; if unavailable
        # include complete episode cache, explicitly reported.
        failed=[s for s in pool if s["outcome"]!="SUCCESS"];eligible=failed or pool;remaining=list(range(len(eligible)));count=Counter();tags=Counter();br=[]
        for j in range(C["budget"]):
            if not remaining:remaining=list(range(len(eligible)))
            i,reason=select(eligible,remaining,rng,arm,j,count,post);remaining.remove(i);s=eligible[i]
            info,lr,tr=paired(e,s,actor);info.update(selection=reason,id=j);br.append(info);k=s["cat"];count[k]+=1;tags.update(s["tags"])
            u,sa=post[k];u[0]+=int(info["useful"]);u[1]+=int(not info["useful"]);sa[0]+=int(info["safe"]);sa[1]+=int(not info["safe"])
            if info["accepted"]:labels.extend(tr)
            manifest=write_pair(data,arm,ri,j,s,lr,tr);manifest.update(round=ri,arm=arm,id=j);manifests.append(manifest)
        new=out/f"{arm}_r{ri}.npz";curve=v.fit(p,new,labels,base,260230+ri);p=new
        q={"round":ri,"rollout":v.metrics(cases),"cases":cases,"cache_states":len(pool),"eligible_states":len(eligible),"failed_only":bool(failed),"candidate_categories":dict(Counter(s["cat"] for s in eligible)),"candidate_tags":dict(Counter(tag for s in eligible for tag in s["tags"])),"missing_categories":[k for k in CATS if not any(s["cat"]==k for s in eligible)],"selected_categories":dict(count),"selected_tags":dict(tags),"selection_reasons":dict(Counter(x["selection"] for x in br)),"attempts":len(br),"accepted":sum(x["accepted"] for x in br),"safe":sum(x["safe"] for x in br),"pre_guard_abstain":sum(not x["pre_guard"] for x in br),"native_teacher_substeps":sum(x["teacher"]["native_substeps"] for x in br if x["teacher"]),"native_learner_substeps":sum(x["learner"]["native_substeps"] for x in br if x["learner"]),"cumulative_labels":len(labels),"posterior":copy.deepcopy(post),"branches":br,"curve":curve,"updates":C["updates"]}
        rounds.append(q);print(arm,ri,{k:q[k] for k in ("rollout","candidate_categories","selected_categories","accepted","safe","pre_guard_abstain","cumulative_labels")},flush=True)
        (out/f"{arm}_training.json.xz").write_bytes(lzma.compress(json.dumps({"arm":arm,"rounds":rounds,"manifest":manifests}).encode()))
    (out/f"{arm}_final.npz").write_bytes(p.read_bytes())
    return arm,rounds
def eval_arm(task):
    cache,path,arm,model,seeds=task;torch.set_num_threads(1);e=v.new_probe(cache,path);actor=load_actor(model);rows=[]
    for ep,s in enumerate(seeds):
        flat=(ep%4)<2;info,_,_,_=v.rollout(e,s,flat,actor,-1,-1,ep,-1,False);rows.append(info)
    return arm,{"summary":v.metrics(rows),"trials":rows}
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache/rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--mode",choices=("train","test"),default="train");a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(a.reference_cache)
    if a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=False)
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            result=dict(pool.map(fit_arm,[(cache,ref,a.output,arm) for arm in ARMS]))
        (a.output/"summary_training.json.xz").write_bytes(lzma.compress(json.dumps({"config":C,"categories":CATS,"arms":result}).encode()))
    models={arm:a.output/f"{arm}_final.npz" for arm in ARMS}
    models.update({"initial":ROOT/"models/terrain_direct_distill_v20.npz","historical_v23_thompson":ROOT/"models/terrain_failure_thompson_v23.npz"})
    split="validation" if a.mode=="train" else "test"
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:res=dict(pool.map(eval_arm,[(cache,ref,arm,m,C[split]) for arm,m in models.items()]))
    passed=all(v.gate(res["controllable"]["summary"],res[k]["summary"]) for k in models if k!="controllable")
    report={"config":C,"categories":CATS,"split":split,"arms":res,"gate":passed}
    (a.output/(split+".json.xz")).write_bytes(lzma.compress(json.dumps(report).encode()));print(split,{k:r["summary"] for k,r in res.items()},passed,flush=True)
if __name__=="__main__":main()
