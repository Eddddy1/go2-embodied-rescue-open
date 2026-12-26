# SPDX-License-Identifier: Apache-2.0
"""Live continuous v08 route integration of independently validated recenter controller."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import STEP,policy_session
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_route_replan_v08 import ReplanRoute,trial_v08,summary,BASE_CONFIG,CONFIG as REPLAN_CONFIG
from training_public import terrain_dynamic_fall_v07 as d7
from training_public.terrain_dynamic_recenter_v08 import trial as live_recenter
CONFIG=Path(__file__).with_name("terrain_route_live_recenter_v08.json")
def trial_live(cache,path,actor,c,mode,seed,recovery,push,params,gait,recenter,trace=False,frame_cb=None):
    e=ReplanRoute(cache,mode,path,c,params);e.reset(seed=seed);d=e.data
    state="NAV";status="TIMEOUT";events=[];rows=[];push_steps=0;triggered=False;falls=0;recovered=0;attempts=0;stable=0;settle=0;rec_steps=0;prev=np.zeros(12,np.float32);origin=None
    sign=1 if seed%2==0 else -1;wrench=np.array([0.,sign*push[0],0.,sign*push[1],0.,0.])
    nonfoot_updates=0;nonfoot_peak=0.;minup=1.;fall_detect=0;nav_stall=0;max_x=float(d.qpos[0]);recovery_receipts=[]
    def event(kind,**extra):events.append({"event":kind,"step":int(e.t),"sim_time_s":float(d.time),"x":float(d.qpos[0]),"y":float(d.qpos[1]),"upright":float(d.xmat[e.base,8]),**extra})
    for _ in range(c["max_steps"]):
        if e.t>=c["max_steps"]:break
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
            # Inject the controller into the existing MjData; only simulator time advances.
            class BoundStop(Exception):pass
            class LiveRig(d7.Rig):
                def advance(self,target,kp=25.,kd=.5,wrench=None):
                    nonlocal nonfoot_updates,nonfoot_peak,minup
                    if e.t>=c["max_steps"]:raise BoundStop("TIMEOUT")
                    super().advance(target,kp,kd,wrench);e.t+=1
                    good,ss=e.stance(origin);route_stance.append(good)
                    load,slip,snag,_=e.probe.sample();nonfoot_updates+=snag>5.;nonfoot_peak=max(nonfoot_peak,snag);minup=min(minup,float(d.xmat[e.base,8]))
                    if trace:rows.append({"step":e.t,"time_s":float(d.time),"state":"LIVE_RECOVERY","x":float(d.qpos[0]),"y":float(d.qpos[1]),"z":float(d.qpos[2]),"up":float(d.xmat[e.base,8]),"nonfoot_N":snag,"loaded_feet":int(np.sum(load>1)),"waypoint":e.wp})
                    if not np.isfinite(d.qpos).all() or abs(d.qpos[1])>c["corridor_half_width_m"] or d.qpos[0]<-.5 or d.qpos[0]>=5.:raise BoundStop("OUT_OF_CORRIDOR")
            route_stance=[];rig=LiveRig(e.model);rig.d=d;rig.groups=np.array([0,0,0,0,0,1],np.uint8)
            state0=rig.capture();t0=e.t;time0=float(d.time);assert rig.d is e.data
            event("LIVE_STUDENT_START",continuity=True)
            try:receipt=live_recenter(e.model,state0,actor,gait,recenter,live_rig=rig)
            except BoundStop as exc:
                status=str(exc);event("LIVE_RECOVERY_BOUND_STOP",status=status,updates=e.t-t0,peak_displacement_m=float(max([np.linalg.norm(np.asarray([x["x"],x["y"]])-origin) for x in rows if x["step"]>t0] or [0.])))
                break
            assert abs(float(d.time)-time0-(e.t-t0)*STEP)<1e-6 and e.t-t0==receipt["steps"]
            good,stance=e.stance(origin);success=bool(receipt["success"] and len(route_stance)>=c["stable_steps"] and all(route_stance[-c["stable_steps"]:]))
            recovery_receipts.append({"attempt":attempts,"success":success,"updates":e.t-t0,"live_receipt":receipt,**stance})
            event("LIVE_RECOVERY_END",success=success,updates=e.t-t0,peak_displacement_m=receipt["max_displacement_m"],recenter_events=receipt["recenter_events"])
            if not success:status="RECOVERY_FAILED";break
            recovered+=1;event("RECOVERED",attempt=attempts,stable_steps=c["stable_steps"],**stance)
            qp=d.qpos.copy();qv=d.qvel.copy();time=d.time
            e.reference_last=np.zeros(12,np.float32);e.last=np.zeros(12);e.blend_start=d.qpos[e.qa].copy();e.nav_age=0;e.integral=0.;e.last_integral=-1
            state="NAV";fall_detect=0;nav_stall=0;max_x=float(d.qpos[0])
            assert np.array_equal(qp,d.qpos) and np.array_equal(qv,d.qvel) and d.time==time
            event("HANDOFF",qpos=qp.tolist(),qvel=qv.tolist(),continuity=True)
            e.reanchor()
            assert np.array_equal(qp,d.qpos) and np.array_equal(qv,d.qvel) and d.time==time
            event("REPLAN",anchor=e.anchor.tolist(),target=e.steer_target.tolist(),remaining_waypoint=e.wp,align_budget=e.align_left,continuity=True)
            continue  # LiveRig already recorded each native recovery update.
        load,slip,snag,_=e.probe.sample();nonfoot_updates+=snag>5.;nonfoot_peak=max(nonfoot_peak,snag);minup=min(minup,float(d.xmat[e.base,8]))
        if frame_cb is not None and e.t%2==0:frame_cb(e,state)
        if trace:rows.append({"step":e.t,"time_s":float(d.time),"state":state,"x":float(d.qpos[0]),"y":float(d.qpos[1]),"z":float(d.qpos[2]),"up":float(d.xmat[e.base,8]),"nonfoot_N":snag,"loaded_feet":int(np.sum(load>1)),"waypoint":e.wp})
        if not np.isfinite(d.qpos).all() or abs(d.qpos[1])>c["corridor_half_width_m"] or d.qpos[0]<-.5 or d.qpos[0]>=5.:
            status="OUT_OF_CORRIDOR";event(status);break
    return {"seed":seed,"terrain":mode,"recovery_enabled":recovery,"status":status,"success":status=="SUCCESS","waypoints_reached":e.wp,"total_waypoints":len(e.waypoints),"falls":falls,"recovered_falls":recovered,"attempts":attempts,"mode_switches":sum(x["event"] in ("RECOVERY_START","STUDENT_START","HANDOFF") for x in events),"push_updates":push_steps,"push_wrench":wrench.tolist(),"push_duration_s":push_steps*STEP,"elapsed_s":float(d.time),"final_xy":d.qpos[:2].tolist(),"min_upright":minup,"nonfoot_contact_updates":nonfoot_updates,"peak_nonfoot_force_N":nonfoot_peak,"events":events,"recovery_receipts":recovery_receipts,"trace":rows,"replans":sum(x["event"] in ("REPLAN","WATCHDOG_REPLAN") for x in events)}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache);actor=load(ROOT/"models/terrain_getup_student_v06.npz");gait=policy_session(cache)
    c=json.loads(BASE_CONFIG.read_text());d=json.loads(CONFIG.read_text());params=json.loads(REPLAN_CONFIG.read_text())["candidates"][1];a.output.mkdir(parents=True,exist_ok=False)
    rep={"scope":"fresh paired continuous route; live recenter+direct stand independently validated, same MjData, no reset; no route promotion","config":d,"route_config":c,"replan_params":params,"arms":{}}
    for arm in ("v06_student","live_recenter"):
        rows=[]
        for m in ("fixed","irregular"):
            for seed in d["seeds"][m]:
                r=trial_v08(cache,path,actor,c,m,seed,True,d["push"],params,True) if arm=="v06_student" else trial_live(cache,path,actor,c,m,seed,True,d["push"],params,gait,d["recenter"],True)
                rows.append(r);print(arm,m,seed,r["status"],r["recovered_falls"],flush=True)
        rep["arms"][arm]={"summary":summary(rows),"trials":rows};print(arm,summary(rows),flush=True)
    for x,y in zip(rep["arms"]["v06_student"]["trials"],rep["arms"]["live_recenter"]["trials"]):
        cutoff=next((i+1 for i,r in enumerate(x["events"]) if r["event"]=="STUDENT_START"),len(x["events"]))
        assert x["events"][:cutoff]==y["events"][:cutoff]
    with (a.output/"traces.csv").open("w") as f:
        fields=["arm","terrain","seed","step","time_s","state","x","y","z","up","nonfoot_N","loaded_feet","waypoint"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for arm,v in rep["arms"].items():
            for r in v["trials"]:w.writerows({"arm":arm,"terrain":r["terrain"],"seed":r["seed"],**x} for x in r.pop("trace"))
    (a.output/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":main()
