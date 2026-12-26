# SPDX-License-Identifier: Apache-2.0
"""Contact-triggered hysteretic attenuation around a frozen combined research controller."""
import argparse,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_v03 import MODES
from training_public.terrain_yaw_v05 import Env,load as load_residual
from training_public.terrain_guidance_v05 import metrics,rank,feasible,record
from training_public.rough_reference_guided_v04 import GuidedBaseline,GuidedReference
from training_public.rough_reference_v04 import fetch_reference,verify_graph
from training_public.terrain_distill_v04 import C as PRIOR

C=json.loads((ROOT/"configs/terrain_contact_guard_v06.json").read_text())
NO_GUARD=[.5,1.,1.,.12]

class Guard(Env):
    def __init__(self,cache,path,mode,guide,params):
        super().__init__(cache,path,mode)
        self.guide=np.asarray(guide,np.float32);self.params=np.asarray(params,np.float32)
        if self.params.shape!=(4,) or not np.isfinite(self.params).all() or (self.params<0).any() or (self.params>1).any() or self.params[0]>=.99:
            raise ValueError("invalid guard coefficients")
        self.risk_memory=0.;self.amplitude=1.;self.speed_factor=1.
    def reset(self,*,seed=None,options=None):
        self.risk_memory=0.;self.amplitude=1.;self.speed_factor=1.
        return super().reset(seed=seed,options=options)
    def proprio(self):
        o,R,vel=super().proprio()
        if not hasattr(self,"guide"):return o,R,vel
        k,damp,ki,ky,lim,slow,couple=self.guide
        d=self.data;y=float(d.qpos[1]);yaw=math.atan2(R[1,0],R[0,0]);c,s=math.cos(yaw),math.sin(yaw)
        lateral=float(np.clip(-k*y-damp*d.qvel[1]-ki*self.cross_integral,-lim,lim))
        speed=self.speed*(1-slow*np.clip(abs(y)/.65,0,1))*self.speed_factor
        heading=couple*math.atan2(lateral,max(.1,speed))
        err=math.atan2(math.sin(heading-yaw),math.cos(heading-yaw))
        cmd=np.array([c*speed+s*lateral,-s*speed+c*lateral,np.clip(ky*err,-.8,.8)])
        o[6:9]=np.clip(cmd,[0.,-.4,-.8],[.95,.4,.8])*min(1.,self.t/25.)
        return o,R,vel
    def update_guard(self):
        d=self.data;R=d.xmat[self.base].reshape(3,3)
        _,slip,_,max_slip=self.probe.sample()
        # Quantities are measured on current native physics state, not future
        # contact or geometry labels. Instant attack, gradual release.
        snag=self.probe.terrain_nonfoot
        risk=max(float(np.clip((.96-R[2,2])/.15,0,1)),
                 float(np.clip(snag/120.,0,1)),
                 float(np.clip((max_slip-.35)/.9,0,1)),
                 float(np.clip((abs(d.qpos[1])-.30)/.40,0,1)))
        threshold,amin,smin,release=self.params
        normalized=float(np.clip((risk-threshold)/(1-threshold),0,1))
        self.risk_memory=max(normalized,self.risk_memory*(1-release))
        self.amplitude=float(1-(1-amin)*self.risk_memory)
        self.speed_factor=float(1-(1-smin)*self.risk_memory)
        return self.amplitude

def worker(task):
    cache,path,mode,seed,arm,p,guide=task
    actor=None
    if arm=="frozen":
        e=GuidedBaseline(cache,mode);e.set_gains(PRIOR["shared_guidance"])
    elif arm=="reference":
        e=GuidedReference(cache,mode,path,PRIOR["joint_order"]);e.set_gains(PRIOR["shared_guidance"])
    else:
        e=Guard(cache,path,mode,guide,p);actor=load_residual(ROOT/"models/terrain_yaw_v05.npz")
    o,_=e.reset(seed=seed);scales=[];speeds=[];maxy=0.;minup=1.;maxsnag=0.
    while True:
        if actor is None:a=np.zeros(15,np.float32)
        else:
            amp=e.update_guard();o=e.state();a=actor(o)*amp
            scales.append(amp);speeds.append(e.speed_factor);maxsnag=max(maxsnag,e.probe.terrain_nonfoot)
        o,_,term,trunc,info=e.step(a)
        maxy=max(maxy,abs(float(e.data.qpos[1])));minup=min(minup,float(e.data.xmat[e.base,8]))
        if term or trunc:break
    return {**info,"seed":seed,"terrain":mode,"arm":arm,"max_abs_y":maxy,"min_upright":minup,"max_strip_snag_n":maxsnag if actor else None,
            "mean_residual_scale":float(np.mean(scales)) if scales else None,
            "mean_speed_scale":float(np.mean(speeds)) if speeds else None,
            "active_fraction":float(np.mean(np.array(scales)<.999)) if scales else None}

def evaluate(pool,cache,path,seeds,arm,guide,p=None):
    return list(pool.map(worker,[(cache,path,m,s,arm,p,guide) for m in MODES for s in seeds[m]]))
def run(out,cache,ref,checkpoint=None):
    sets=[set(s for m in MODES for s in C[k][m]) for k in ("train","validation","test")]
    assert len(set.union(*sets))==sum(map(len,sets))
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref);verify_graph(path)
    with np.load(ROOT/"models/terrain_guidance_v05.npz",allow_pickle=False) as z:guide=z["params"]
    rep={"scope":"native simulation only, deterministic measured-risk hysteresis around unchanged v0.5 weights and guidance; distinct cohort","config":C,"train":[],"validation":{}}
    def save():(out/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=3) as pool:
        if checkpoint:
            with np.load(checkpoint,allow_pickle=False) as z:shortlist=[z["params"].tolist()]
        else:
            for i,p in enumerate(C["candidates"]):
                r=evaluate(pool,cache,path,C["train"],f"candidate_{i}",guide,p)
                rep["train"].append({"index":i,"params":p,**record(r)})
                print("TRAIN",i,metrics(r)["all"],flush=True);save()
            shortlist=[r["params"] for r in sorted(rep["train"],key=lambda r:rank(r["trials"]),reverse=True)[:C["shortlist"]]]
        b=[evaluate(pool,cache,path,C["validation"],arm,guide,p) for arm,p in (("frozen",None),("reference",None),("combined",NO_GUARD))]
        rep["validation"]={k:record(r) for k,r in zip(("frozen","reference","combined"),b)}
        vs=[]
        for i,p in enumerate(shortlist):
            r=evaluate(pool,cache,path,C["validation"],f"shortlist_{i}",guide,p)
            vs.append({"params":p,"eligible":feasible(r,b[:2]),**record(r)})
            print("VAL",i,vs[-1]["eligible"],metrics(r)["all"],flush=True)
        rep["validation"]["candidates"]=vs
        eligible=[r for r in vs if r["eligible"]]
        chosen=max(eligible or vs,key=lambda r:rank(r["trials"]))
        p=np.array(chosen["params"],np.float32)
        np.savez_compressed(out/"terrain_contact_guard_v06.npz",params=p)
        rep["validation_gate_passed"]=bool(eligible);rep["research_candidate"]=p.tolist();save()
        rep["test"]={}
        for arm,params in (("frozen",None),("reference",None),("combined",NO_GUARD),("guarded",p)):
            r=evaluate(pool,cache,path,C["test"],arm,guide,params);rep["test"][arm]=record(r)
            print("TEST",arm,metrics(r),flush=True);save()
        rep["test_gate_passed"]=feasible(rep["test"]["guarded"]["trials"],[rep["test"][k]["trials"] for k in ("frozen","reference")])
        rep["selected"]="guarded" if rep["validation_gate_passed"] and rep["test_gate_passed"] else "frozen"
        save()
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();run(a.output,a.cache,a.reference_cache,a.checkpoint)
