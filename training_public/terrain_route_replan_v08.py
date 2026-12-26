# SPDX-License-Identifier: Apache-2.0
"""Post-recovery local line reanchor with bounded alignment/watchdog; simulator only."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import STEP
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_route_recovery_v07 import Route,trial,summary,CONFIG as BASE_CONFIG

CONFIG=Path(__file__).with_name("terrain_route_replan_v08.json")
class ReplanRoute(Route):
    def __init__(self,cache,mode,path,c,params):
        self.rp=params;self.anchor=None;self.steer_target=None;self.align_left=0;self.align_good=0;self.resume_age=25;self.retry_used=False;self.retry_origin=None;self.had_recovery=False
        super().__init__(cache,mode,path,c)
    def reset(self,*,seed=None,options=None):
        self.anchor=None;self.steer_target=None;self.align_left=0;self.align_good=0;self.resume_age=25;self.retry_used=False;self.retry_origin=None;self.had_recovery=False
        return super().reset(seed=seed,options=options)
    def reanchor(self,retry=False):
        # A new local line begins at actual recovered pose, not stale checkpoint.
        self.had_recovery=True;self.anchor=self.data.qpos[:2].copy()
        goal=self.waypoints[min(self.wp,len(self.waypoints)-1)].copy()
        dy=float(goal[1]-self.anchor[1])
        dx=max(.25,float(goal[0]-self.anchor[0]),abs(dy)/math.tan(self.rp["heading_limit"]))
        self.steer_target=np.array([min(4.8,self.anchor[0]+dx),goal[1]])
        self.integral=0.;self.last_integral=-1
        self.align_left=self.rp["align_steps"] if not retry else 0
        self.align_good=0;self.resume_age=0 if self.align_left else 25
        self.retry_used=bool(retry);self.retry_origin=float(self.anchor[0]) if retry else None
    def can_retry(self):
        return self.had_recovery and self.rp["retry"] and not self.retry_used and self.data.xmat[self.base,8]>.85
    def retry(self):self.reanchor(True)
    def line(self):
        if self.anchor is None:return super().line()
        diff=self.steer_target-self.anchor;forward=diff/max(1e-6,float(np.linalg.norm(diff)))
        normal=np.array([-forward[1],forward[0]])
        return self.steer_target,forward,normal,self.anchor
    def advance_waypoints(self):
        # Acceptance remains precisely the v07 nominal line and spatial tolerance.
        target=self.waypoints[min(self.wp,len(self.waypoints)-1)]
        start=np.array([0.,0.]) if self.wp==0 else self.waypoints[self.wp-1]
        f=(target-start)/np.linalg.norm(target-start);n=np.array([-f[1],f[0]])
        delta=self.data.qpos[:2]-target
        if delta@f>=-self.c["waypoint_tolerance_m"] and abs(delta@n)<self.c["waypoint_cross_tolerance_m"]:
            self.wp+=1;self.integral=0.;self.last_integral=-1
            self.anchor=None;self.steer_target=None;self.align_left=0;self.resume_age=25
            return True
        return False
    def proprio(self):
        o,R,v=super().proprio()
        # Before the first recovery this is exactly v07. Alignment does not
        # overwrite pose; only bounded commands and ramp are changed.
        if not self.had_recovery:return o,R,v
        yaw=math.atan2(R[1,0],R[0,0]);_,f,_,_=self.line()
        desired=math.atan2(f[1],f[0]);err=math.atan2(math.sin(desired-yaw),math.cos(desired-yaw))
        if self.align_left>0:
            advance=self.rp["align_speed"] if abs(self.data.qpos[1])<.65 else 0.
            o[6:9]=np.array([advance,0.,np.clip(1.8*err,-.65,.65)])*min(1.,self.nav_age/25.)
        elif self.resume_age<25:
            o[6:8]*=.25+.75*self.resume_age/25.
        if self.retry_origin is not None and self.data.qpos[0]-self.retry_origin<.20:
            o[6:8]*=.65
        return o,R,v
    def nav_step(self,wrench):
        super().nav_step(wrench)
        if self.align_left>0:
            _,f,_,_=self.line();R=self.data.xmat[self.base].reshape(3,3)
            yaw=math.atan2(R[1,0],R[0,0]);desired=math.atan2(f[1],f[0])
            err=abs(math.atan2(math.sin(desired-yaw),math.cos(desired-yaw)))
            self.align_good=self.align_good+1 if err<.30 else 0
            self.align_left-=1
            if self.align_good>=8:self.align_left=0
            if self.align_left<=0:self.resume_age=0
        elif self.resume_age<25:self.resume_age+=1

def trial_v08(cache,path,actor,c,mode,seed,recovery,push,params,trace=False,frame_cb=None):
    e=ReplanRoute(cache,mode,path,c,params);e.reset(seed=seed);d=e.data
    state="NAV";status="TIMEOUT";events=[];rows=[];push_steps=0;triggered=False;falls=0;recovered=0;attempts=0;stable=0;settle=0;rec_steps=0;prev=np.zeros(12,np.float32);origin=None
    sign=1 if seed%2==0 else -1;wrench=np.array([0.,sign*push[0],0.,sign*push[1],0.,0.])
    nonfoot_updates=0;nonfoot_peak=0.;minup=1.;fall_detect=0;nav_stall=0;max_x=float(d.qpos[0]);recovery_receipts=[]
    def event(kind,**extra):events.append({"event":kind,"step":int(e.t),"sim_time_s":float(d.time),"x":float(d.qpos[0]),"y":float(d.qpos[1]),"upright":float(d.xmat[e.base,8]),**extra})
    for _ in range(c["max_steps"]):
        if state=="NAV":
            if push is not None and not triggered and (push[0] or push[1]) and d.qpos[0]>=c["push_trigger_x_m"]:
                triggered=True;event("PUSH_START",wrench_world=wrench.tolist(),planned_updates=int(push[2]))
            active=triggered and push_steps<int(push[2])
            e.nav_step(wrench if active else None)
            if active:
                push_steps+=1
                if push_steps==int(push[2]):event("PUSH_END",applied_updates=push_steps)
            up=float(d.xmat[e.base,8]);fell=e.nav_age>15 and (up<.55 or d.qpos[2]<.19)
            fall_detect=fall_detect+1 if fell else 0
            if fall_detect>=3 and not (triggered and push_steps<int(push[2])):
                falls+=1;event("FALL",nav_age=e.nav_age)
                if not recovery:status="FALL";break
                if attempts>=c["max_recovery_attempts"]:status="RETRY_LIMIT";break
                attempts+=1;state="SETTLE";origin=d.qpos[:2].copy();settle=0;stable=0;rec_steps=0;prev[:]=0
                event("RECOVERY_START",attempt=attempts,qpos=d.qpos.tolist(),qvel=d.qvel.tolist())
            elif fall_detect==0:
                while e.wp<len(e.waypoints) and e.advance_waypoints():event("WAYPOINT",index=e.wp)
                if e.wp==len(e.waypoints):status="SUCCESS";break
                if d.qpos[0]>max_x+.015:max_x=float(d.qpos[0]);nav_stall=0
                else:nav_stall+=1
                if nav_stall>=params["retry_after"] and e.can_retry():
                    e.retry();nav_stall=0;max_x=float(d.qpos[0]);event("WATCHDOG_REPLAN",anchor=e.anchor.tolist(),target=e.steer_target.tolist())
                if nav_stall>=250:status="STALL";break
        elif state=="SETTLE":
            e.motor(np.clip(CURLED,e.lo,e.hi),25.,.5);settle+=1
            if settle>=c["settle_steps"]:state="RECOVER";event("STUDENT_START")
        else:
            obs=e.recovery_obs(prev)
            with torch.no_grad():a=actor(torch.from_numpy(obs)[None])[0].numpy()
            prev=np.clip(a,-10,10).astype(np.float32);e.motor(np.clip(CURLED+.25*prev,e.lo,e.hi),30.,.8);rec_steps+=1
            good,stance=e.stance(origin);stable=stable+1 if good else 0
            if stable>=c["stable_steps"]:
                recovered+=1;event("RECOVERED",attempt=attempts,stable_steps=stable,**stance)
                recovery_receipts.append({"attempt":attempts,"success":True,"updates":rec_steps,**stance})
                # Only controller histories reset; qpos, qvel, MjData and sim time are preserved.
                qp=d.qpos.copy();qv=d.qvel.copy();time=d.time
                e.reference_last=np.zeros(12,np.float32);e.last=np.zeros(12);e.blend_start=d.qpos[e.qa].copy();e.nav_age=0;e.integral=0.;e.last_integral=-1
                state="NAV";fall_detect=0;nav_stall=0;max_x=float(d.qpos[0])
                assert np.array_equal(qp,d.qpos) and np.array_equal(qv,d.qvel) and d.time==time
                event("HANDOFF",qpos=qp.tolist(),qvel=qv.tolist(),continuity=True)
                e.reanchor()
                assert np.array_equal(qp,d.qpos) and np.array_equal(qv,d.qvel) and d.time==time
                event("REPLAN",anchor=e.anchor.tolist(),target=e.steer_target.tolist(),remaining_waypoint=e.wp,align_budget=e.align_left,continuity=True)
            elif rec_steps>=c["recover_steps"] or stance["shift"]>=1.5:
                recovery_receipts.append({"attempt":attempts,"success":False,"updates":rec_steps,**stance})
                status="RECOVERY_FAILED";event(status);break
        load,slip,snag,_=e.probe.sample();nonfoot_updates+=snag>5.;nonfoot_peak=max(nonfoot_peak,snag);minup=min(minup,float(d.xmat[e.base,8]))
        if frame_cb is not None and e.t%2==0:frame_cb(e,state)
        if trace:rows.append({"step":e.t,"time_s":float(d.time),"state":state,"x":float(d.qpos[0]),"y":float(d.qpos[1]),"z":float(d.qpos[2]),"up":float(d.xmat[e.base,8]),"nonfoot_N":snag,"loaded_feet":int(np.sum(load>1)),"waypoint":e.wp})
        if not np.isfinite(d.qpos).all() or abs(d.qpos[1])>c["corridor_half_width_m"] or d.qpos[0]<-.5 or d.qpos[0]>=5.:
            status="OUT_OF_CORRIDOR";event(status);break
    return {"seed":seed,"terrain":mode,"recovery_enabled":recovery,"status":status,"success":status=="SUCCESS","waypoints_reached":e.wp,"total_waypoints":len(e.waypoints),"falls":falls,"recovered_falls":recovered,"attempts":attempts,"mode_switches":sum(x["event"] in ("RECOVERY_START","STUDENT_START","HANDOFF") for x in events),"push_updates":push_steps,"push_wrench":wrench.tolist(),"push_duration_s":push_steps*STEP,"elapsed_s":float(d.time),"final_xy":d.qpos[:2].tolist(),"min_upright":minup,"nonfoot_contact_updates":nonfoot_updates,"peak_nonfoot_force_N":nonfoot_peak,"events":events,"recovery_receipts":recovery_receipts,"trace":rows,"replans":sum(x["event"] in ("REPLAN","WATCHDOG_REPLAN") for x in events)}
def cohort(cache,path,actor,c,seeds,push,params):
    rows=[]
    for mode in ("fixed","irregular"):
        for seed in seeds[mode]:
            r=trial(cache,path,actor,c,mode,seed,True,push,True) if params is None else trial_v08(cache,path,actor,c,mode,seed,True,push,params,True)
            rows.append(r)
    return rows

def family(rows):
    return {m:summary([r for r in rows if r["terrain"]==m]) for m in ("fixed","irregular")}
def gate(rows,base):
    if summary(rows)["success"]<=summary(base)["success"]:return False
    a,b=family(rows),family(base)
    return all(a[m]["falls"]<=b[m]["falls"] and a[m]["statuses"].get("OUT_OF_CORRIDOR",0)<=b[m]["statuses"].get("OUT_OF_CORRIDOR",0) for m in a)
def rank(rows):
    s=summary(rows);return(s["success"],-s["statuses"].get("OUT_OF_CORRIDOR",0),-s["falls"],s["waypoints"])
def write_report(out,report):
    # Retain traces separately in compact CSV; report contains full event data.
    def compact(x):
        if isinstance(x,list):return [compact(v) for v in x]
        if isinstance(x,dict):return {k:compact(v) for k,v in x.items() if k!="trace"}
        return x
    (out/"report.json").write_text(json.dumps(compact(report),indent=2)+"\n")
def run(cache,path,actor,c,d,out):
    out.mkdir(parents=True,exist_ok=False);report={"scope":"simulation-only continuous route, matched dynamic perturbation, actual-state reanchor and bounded alignment/watchdog, ideal odometry","route_config":c,"config":d,"development":[]}
    base=cohort(cache,path,actor,c,d["development"],d["push"],None)
    report["development"].append({"candidate":None,"summary":summary(base),"trials":base})
    for i,p in enumerate(d["candidates"]):
        rows=cohort(cache,path,actor,c,d["development"],d["push"],p)
        report["development"].append({"candidate":i,"params":p,"summary":summary(rows),"gate":gate(rows,base),"trials":rows});print("development",i,summary(rows),flush=True);write_report(out,report)
    elig=[x for x in report["development"][1:] if x["gate"]]
    chosen=max(elig or report["development"][1:],key=lambda x:rank(x["trials"]))
    chosen_params=chosen["params"];report["selected_candidate"]=chosen["candidate"];report["development_gate"]=bool(elig)
    for split in ("validation","test"):
        arms={}
        for arm,params in [("v07",None),("v08",chosen_params)]:
            rows=cohort(cache,path,actor,c,d[split],d["push"],params)
            arms[arm]={"summary":summary(rows),"per_family":family(rows),"trials":rows};print(split,arm,summary(rows),flush=True)
        # Identical physical event prefix through first handoff/fall or terminal status.
        for a,b in zip(arms["v07"]["trials"],arms["v08"]["trials"]):
            cutoff=next((i+1 for i,x in enumerate(a["events"]) if x["event"]=="HANDOFF"),len(a["events"]))
            assert a["events"][:cutoff]==b["events"][:cutoff]
        report[split]=arms;report[split+"_gate"]=gate(arms["v08"]["trials"],arms["v07"]["trials"]);write_report(out,report)
    report["selected_default"]="v08" if report["development_gate"] and report["validation_gate"] and report["test_gate"] else "v07"
    with (out/"traces.csv").open("w") as f:
        fields=["split","arm","terrain","seed","step","time_s","state","x","y","z","up","nonfoot_N","loaded_feet","waypoint"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for split in ("validation","test"):
            for arm,v in report[split].items():
                for r in v["trials"]:w.writerows({"split":split,"arm":arm,"terrain":r["terrain"],"seed":r["seed"],**x} for x in r["trace"])
    write_report(out,report)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);run(ensure_assets(a.cache),fetch_reference(a.reference_cache),load(ROOT/"models/terrain_getup_student_v06.npz"),json.loads(BASE_CONFIG.read_text()),json.loads(CONFIG.read_text()),a.output)
