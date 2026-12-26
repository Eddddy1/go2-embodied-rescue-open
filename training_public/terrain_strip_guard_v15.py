# SPDX-License-Identifier: Apache-2.0
"""Follow-up diagnostic: restrict low-level residual to third-strip approach.

A guarded residual and a contact-aware single-leg step-initiation mode address
the retrospective v14 stagnation analysis. No additional model fit. Fresh
development, validation, test seeds; v15 student and PPO results are separate.
"""
import argparse,gzip,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,mujoco,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public import terrain_foot_branch_v15 as base
from training_public import terrain_supported_continuation_v14 as v14
from training_public.terrain_obstacle_route_v09 import BOXES
SEEDS={"development":list(range(15600,15608)),"validation":list(range(15620,15628)),"test":list(range(15640,15652))}
ARMS=("baseline","guard","step_initiation")
SELECTED="guard"
class StripProbe(base.FootProbe):
    variant="guard"
    def __init__(self,cache,mode,ref):
        super().__init__(cache,mode,ref);self.stuck_controls=0;self.phase_tick=0;self.phase_leg=-1;self.last_leg=-1;self.phase_count=0;self.phase_steps=0
    def guard(self):
        d=self.data;i=int(self.terrain_ids[2]);R=d.geom_xmat[i].reshape(3,3)
        xmax=float(d.geom_xpos[i,0]+np.abs(R[0])@self.model.geom_size[i]);lo,hi=self.envelope.bounds(d)
        # Ramp residual out after the raised strip rather than perturb gait
        # while passing the second tall box. Purely measured geometry.
        zone=np.clip((xmax+.12-d.qpos[0])/.08,0.,1.)
        body=np.clip((.785-max(abs(lo[1]),abs(hi[1])))/.055,0.,1.)
        if hi[0]>BOXES[1][0]-BOXES[1][2]-.12:
            inner=BOXES[1][1]-BOXES[1][3]
            body=min(body,float(np.clip((inner-hi[1])/.045,0.,1.)))
        return float(zone*body*np.clip((.23-abs(yaw(self)))/.12,0.,1.))
    def delta(self,k,info):
        if k==0:return np.zeros(12)
        factor=self.guard()
        if factor<=0:
            self.phase_tick=0;self.stuck_controls=0;return np.zeros(12)
        regular=super().delta(2,info)*factor
        if self.variant=="guard":return regular
        d=self.data;f,_=info;load=f[:,0];rise=f[:,4];snag=f[:,2]
        stuck=bool(self.cmd[0]>.18 and abs(d.qvel[0])<.08 and d.xmat[self.base,8]>.92)
        self.stuck_controls=self.stuck_controls+1 if stuck else 0
        if self.phase_tick==0 and self.stuck_controls>=15 and np.sum(load>5.)>=3:
            score=np.clip(rise/.13,0.,2.)+np.clip(snag/40.,0.,2.)-.6*np.clip(load/70.,0.,3.)
            if self.last_leg>=0:score[self.last_leg]-=.8
            i=int(np.argmax(score))
            if rise[i]>.025 or snag[i]>5.:
                self.phase_leg=i;self.last_leg=i;self.phase_tick=1;self.phase_count+=1
        if self.phase_tick==0:return regular
        # A brief single-leg unloading/lift, forward reach then release, never
        # apply a body wrench or change a pose. Other stance legs stay on prior.
        i=self.phase_leg;t=self.phase_tick;self.phase_tick+=1;self.phase_steps+=1
        if t<=7:cart=np.array([-.012,.0,.075])*min(1.,t/3.)
        elif t<=18:cart=np.array([.055,0.,.075])
        elif t<=24:cart=np.array([.055,0.,.075])*((25-t)/7.)
        else:self.phase_tick=0;self.stuck_controls=0;return regular
        if d.xmat[self.base,8]<.88 or np.sum(load>5.)<2:
            self.phase_tick=0;self.stuck_controls=0;return regular
        cart*=factor;target=np.r_[rot(yaw(self))@cart[:2],cart[2]]
        gid=int(self.foot_ids[i]);mujoco.mj_jacGeom(self.model,d,self.jac,None,gid);ix=slice(3*i,3*i+3)
        J=self.jac[:,self.va[ix]];delta=J.T@np.linalg.solve(J@J.T+.055**2*np.eye(3),target)
        out=np.zeros(12);out[ix]=np.clip(delta,[-.12,-.34,-.38],[.12,.34,.38])
        return out
def trial(task):
    cache,ref,seed,arm=task
    orig=base.FootProbe;holder=[]
    class Local(StripProbe):
        variant=arm
        def __init__(self,*a,**kw):super().__init__(*a,**kw);holder.append(self)
    base.FootProbe=Local
    try:r,_=base.worker((cache,ref,seed,"baseline" if arm=="baseline" else "heuristic",None))
    finally:base.FootProbe=orig
    r["arm"]=arm;r["phase_count"]=holder[0].phase_count;r["phase_controls"]=holder[0].phase_steps
    return r
def stats(rows):
    s=base.metrics(rows)
    s["all"]["phase_count"]=sum(r["phase_count"] for r in rows);s["all"]["phase_controls"]=sum(r["phase_controls"] for r in rows)
    return s
def run(cache,ref,out,workers):
    cache=ensure_assets(cache);ref=fetch_reference(ref);out.mkdir(parents=True,exist_ok=False);report={"scope":__doc__,"seeds":SEEDS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,seeds in SEEDS.items():
            modes=ARMS if split=="development" else ("baseline",report["selected"])
            entries={};anchor=None
            for arm in modes:
                rows=list(pool.map(trial,[(cache,ref,s,arm) for s in seeds]))
                if anchor is None:anchor=rows
                else:assert v14.matched(anchor,rows)
                entries[arm]=stats(rows);print(split,arm,entries[arm]["all"],flush=True)
                # Keep original native row arrays and per-sample diagnostics.
                (out/f"{split}_{arm}.json.gz").write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"))+"\n").encode(),mtime=0))
            report[split]=entries
            if split=="development":
                qualified=[a for a in ARMS[1:] if v14.gate(entries[a],entries["baseline"])]
                report["selected"]=max(qualified or ARMS[1:],key=lambda a:(entries[a]["all"]["second_pass"],-entries[a]["all"]["contacts"]-entries[a]["all"]["exits"]-entries[a]["all"]["falls"],entries[a]["all"]["strip_rear_clear"],entries[a]["all"]["mean_final_x"]))
                report["development_gate"]=bool(qualified)
            else:report[split+"_gate"]=v14.gate(entries[report["selected"]],entries["baseline"])
            (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    report["strict_gate"]=all(report[k+"_gate"] for k in SEEDS);report["route_promotion"]=False
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=4);a=p.parse_args();run(a.cache,a.reference_cache,a.output,a.workers)
