# SPDX-License-Identifier: Apache-2.0
"""Independent native course-to-goal test from normal reset.

Both original tall boxes, strict original body/contact constraints and
five fresh physical domains. Unlike v18's two-box stop, an actual goal
return and stable capture at [3.6,0] is required. Domain settings occur
only before native time zero; no later pose placement. Learned modules
remain separate diagnostic arms, never promoted merely by this script.
"""
import argparse,fcntl,gzip,json,math,lzma,hashlib,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch,mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_gap_probe_v12 import ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_motion_model_v11 import yaw,rot,LO,HI
from training_public.terrain_envelope_v10 import digest
from training_public.terrain_obstacle_route_v09 import BOXES
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_domain_gate_v18 as v18
DOMAINS=v18.DOMAINS
SEEDS={"validation":{d:list(range(21000+20*i,21004+20*i)) for i,d in enumerate(DOMAINS)},
       "test":{d:list(range(21200+20*i,21206+20*i)) for i,d in enumerate(DOMAINS)}}
ARMS=("baseline","v18","v19","v20","v20_distilled")
GOAL=np.array([3.6,0.]);GOAL_RADIUS=.18
class CourseProbe(v18.DomainProbe):
    def __init__(self,cache,mode,ref):
        super().__init__(cache,mode,ref);self.course_arm="baseline";self.course_phase="PREFIX";self.new_ctrl=None;self.new_stall=0;self.new_cooldown=0;self.new_events=[];self.new_controls=0;self.new_started=0;self.new_done=0;self.new_budget=0;self.new_live=False;self.new_actor=None
    def init_course_controller(self):
        if self.course_arm=="v18":
            self.arm="integrated";super().setup_controllers()
        else:self.arm="baseline"
        if self.course_arm=="v20":
            from training_public import terrain_direct_gait_v20 as v20
            self.new_actor=v20.load_actor(ROOT/"models/terrain_direct_gait_v20.npz")
            self.new_ctrl=v20.DirectGaitController(self,self.new_actor,center=v14.CENTER2)
        if self.course_arm=="v20_distilled":
            from training_public import terrain_direct_distill_v20 as dc
            self.new_actor=dc.load_actor(ROOT/"models/terrain_direct_distill_v20.npz")
            self.new_ctrl=dc.DistilledController(self,self.new_actor,center=v14.CENTER2)
        if self.course_arm=="v19":
            self.init_v19()
    def init_v19(self):
        from training_public import terrain_cartesian_step_v19 as v19
        self.new_actor=v19.load(ROOT/"models/terrain_cartesian_step_v19.npz")
        self.new_ctrl=v19.CartesianStep.from_env(self)
    def _new_start(self):
        self.new_started+=1;self.new_live=True;self.new_budget=0
        self.new_events.append({"event":"start","time":float(self.data.time),"xy":self.data.qpos[:2].tolist(),"arm":self.course_arm})
    def _new_finish(self,reason,done=False):
        self.new_done+=int(done);self.new_live=False
        self.new_events.append({"event":"finish","time":float(self.data.time),"xy":self.data.qpos[:2].tolist(),"arm":self.course_arm,"reason":reason})
    def new_prepare(self):
        if self.course_arm in ("v20","v20_distilled"):
            if not self.new_started and self.new_ctrl.start(require_support=True):self._new_start()
            if self.new_live:
                # Agent-trained direct gait follows fixed forward 0.30m/s,
                # not lateral/yaw commands. Test one bounded 120-control
                # segment from genuine stable handoff, then resume frozen gait.
                self.cmd=np.array([.30,0.,0.]);return True
            return None
        return self.prepare_v19()
    def prepare_v19(self):
        from training_public import terrain_cartesian_step_v19 as v19
        d=self.data;f,_=self.foot_info()
        slow=bool(self.cmd[0]>.18 and abs(d.qvel[0])<.08)
        self.new_stall=self.new_stall+1 if slow else 0
        i=int(self.terrain_ids[2]);R=d.geom_xmat[i].reshape(3,3);xmax=float(d.geom_xpos[i,0]+np.abs(R[0])@self.model.geom_size[i])
        lo,hi=self.envelope.bounds(d)
        near=bool(v14.TARGET1-.05<=d.qpos[0]<=xmax+.14 and max(abs(lo[1]),abs(hi[1]))<.76)
        if self.new_started==0 and self.new_stall>=15 and near and v19.support_ok(self.model,d,self.base,self.foot_ids):
            leg=int(np.argmax(np.clip(f[:,4]/.13,0.,2.)+np.clip(f[:,2]/40.,0.,2.)-.3*np.clip(f[:,0]/60.,0.,2.)))
            profile=int(self.new_actor(v19.feat(self.model,d,self.base,self.foot_ids,leg)))
            if self.new_ctrl.start(leg,profile):
                self._new_start();self.new_events[-1].update({"leg":leg,"profile":profile,"loaded_feet":int(np.sum(f[:,0]>5.))})
        if self.new_live:
            # Actual direct target controls all four feet; frozen reference
            # tracks zero during the phase only to retain its live history.
            self.cmd=np.zeros(3);return True
        return None
    def new_target(self,nominal,prepared):
        if self.new_live and prepared:return self.new_ctrl.target()
        return None
    def new_observe(self):
        if not self.new_live:return
        self.new_ctrl.observe();self.new_budget+=1
        if self.course_arm in ("v20","v20_distilled"):
            i=int(self.terrain_ids[2]);R=self.data.geom_xmat[i].reshape(3,3)
            xmax=float(self.data.geom_xpos[i,0]+np.abs(R[0])@self.model.geom_size[i])
            cleared=bool(self.data.qpos[0]>=min(2.50,xmax+.25))
            if cleared or self.new_budget>=120:self._new_finish("bounded_segment_complete" if cleared else "budget_exhausted",cleared)
        else:self.observe_v19()
    def observe_v19(self):
        c=self.new_ctrl
        if c.done or c.failed or not c.active:
            self._new_finish("stable_recontact" if c.done else "phase_failed",bool(c.done))
            self.new_events[-1].update({"max_lift_m":float(c.max_lift),"max_forward_m":float(c.max_forward),"min_other_support":int(c.min_other_after_unload),"dwell":int(c.dwell)})
    def v19_motor_gains(self):
        return self.new_ctrl.kp,self.new_ctrl.kd
    def advance(self):
        m,d=self.model,self.data;info=self.foot_info() if self.active else None
        prepared=self._prepare_candidate(info) if self.active and self.course_arm=="v18" and self.course_phase=="SECOND" else np.zeros(12)
        new_pre=self.new_prepare() if self.active and self.course_arm in ("v19","v20","v20_distilled") and self.course_phase=="SECOND" and self.k!=0 else None
        # Direct active skill operates without any teacher/reference inference.
        # On handback, frozen reference history reflects the actual target.
        direct=self.new_target(None,new_pre) if new_pre else None
        if direct is not None:
            target=np.asarray(direct,float)
            if target.shape!=(12,) or not np.isfinite(target).all():raise ValueError("bad absolute target")
            target=np.clip(target,self.lo_lim,self.hi_lim)
            self.last_delta=target-d.qpos[self.qa]
            self.new_controls+=int(np.any(np.abs(self.last_delta)>1e-8))
            effective=(target-DEFAULT)/RC["action_scale_rad"];self.last=effective.copy();self.reference_last=effective[self.perm].astype(np.float32)
        else:
            raw=self.reference_action(self.reference_observation());mapped=np.zeros(12);mapped[self.perm]=raw
            nominal=DEFAULT+RC["action_scale_rad"]*mapped
            delta=self._joint_delta(info,nominal,prepared) if self.active and self.course_arm=="v18" and self.course_phase=="SECOND" else np.zeros(12)
            if delta.shape!=(12,) or not np.isfinite(delta).all() or np.max(np.abs(delta))>.7:raise ValueError("invalid residual")
            if self.active_kind=="step":nominal=np.clip(nominal,self.lo_lim,self.hi_lim)
            target=np.clip(nominal+delta,self.lo_lim,self.hi_lim)
            self.last_delta=target-np.clip(nominal,self.lo_lim,self.hi_lim);self.reference_last=raw.astype(np.float32).copy();self.last=mapped.copy()
        audit=getattr(self,"motor_audit",None)
        if audit is not None:audit.begin(self,target)
        for _ in range(DECIMATION):
            v=d.qvel[self.va];kp,kd=((32.,.8) if direct is not None and self.course_arm=="v20" else self.v19_motor_gains() if direct is not None and self.course_arm=="v19" else (25.,.5));tau=kp*(target-d.qpos[self.qa])-kd*v
            if audit is not None:tau=audit.torque(self,target,kp,kd,tau)
            effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
            lo=np.clip(-effort*(1+v/limit),-effort,0.);hi=np.clip(effort*(1-v/limit),0.,effort)
            applied=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            if audit is not None:audit.applied(self,target,tau,applied)
            if self.active:self.saturations+=int(np.sum(np.abs(applied-tau)>1e-8));self.motor_samples+=12
            d.ctrl[self.aids]=applied
            mujoco.mj_step(m,d);self.substeps+=1;mujoco.mj_kinematics(m,d);self.sample_n+=1
            lb,ub=self.envelope.bounds(d);edge=max(abs(lb[1]),abs(ub[1]));self.max_edge=max(self.max_edge,float(edge))
            total=0.;md=0.;hit=False
            for j,c in enumerate(d.contact[:d.ncon]):
                ff=np.zeros(6);mujoco.mj_contactForce(m,d,j,ff);total+=max(0.,float(ff[0]));md=min(md,float(c.dist));a,b=int(c.geom1),int(c.geom2)
                if (a in self.obs_ids)^(b in self.obs_ids):
                    q=b if a in self.obs_ids else a
                    if m.geom_bodyid[q]!=0:self.peak_force=max(self.peak_force,float(ff[0]));hit|=ff[0]>1.
            self.sample_peak_total_force=max(self.sample_peak_total_force,total);self.sample_min_dist=min(self.sample_min_dist,md)
            if total>10000. or any(w.number for w in d.warning) or not np.isfinite(np.r_[d.qpos,d.qvel,total]).all():self.numeric_invalid=True
            if hit:raise CollisionStop
            if edge>.8:raise ClearanceStop
        self.t+=1
        if self.active and self.course_phase=="SECOND":
            if self.course_arm=="v18":self._post_control()
            elif self.course_arm in ("v19","v20","v20_distilled"):self.new_observe()

def native(e,cmd,k):
    e.cmd=np.asarray(cmd).copy();e.k=int(k);st="RUNNING"
    try:e.advance()
    except CollisionStop:st="CONTACT"
    except ClearanceStop:st="BODY_CLEARANCE_EXIT"
    d=e.data;up=float(d.xmat[e.base,8]);psi=yaw(e)
    if st=="RUNNING" and (up<.55 or d.qpos[2]<.19):st="FALL"
    if not np.isfinite(np.r_[d.qpos,d.qvel]).all():raise FloatingPointError("nonfinite native state")
    return st,[float(d.time),float(d.qpos[0]),float(d.qpos[1]),up,psi,float(np.linalg.norm(d.qvel[:2])),e.max_edge]

def goal_return_command(e,cleared):
    d=e.data;psi=yaw(e);lo,hi=e.envelope.bounds(d)
    # Never move inward before the entire rear collision envelope is clear of
    # the original second tall obstacle plus 2cm. Preserve heading and ground
    # corridor; use actual measured position/velocity feedback.
    if not cleared:
        center=v14.CENTER2
        world=np.array([.23,np.clip(2.3*(center-d.qpos[1])-.28*d.qvel[1],-.14,.14)])
    else:
        err=GOAL-d.qpos[:2]
        world=np.clip(1.8*err-.32*d.qvel[:2],[-.16,-.32],[.30,.32])
        if np.linalg.norm(err)<.07:world=np.clip(-.50*d.qvel[:2],-.12,.12)
    return np.clip(np.r_[rot(psi).T@world,np.clip(-2.4*psi-.12*d.qvel[5],-.6,.6)],LO,HI)

def worker(task):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1)
    with (cache/".v13_gap_build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=CourseProbe(cache,"fixed" if seed%2==0 else "irregular",ref);setup=e.domain_reset(seed,domain);fcntl.flock(lock,fcntl.LOCK_UN)
    origin=e.data.qpos[:2].copy();e.substeps=0;e.max_edge=0.;e.peak_force=0.
    first,ptrace,_=v14.prefix(e);handoff=v14.support(e);prefix_steps=e.substeps;e.course_arm=arm
    rows=[];goals=[];stable=0;passed=False;second_ok=False;status="FIRST_"+first;rear_clear=False;strip_clear=False;goal_stable=0
    i=int(e.terrain_ids[2]);R=e.data.geom_xmat[i].reshape(3,3);strip_xmax=float(e.data.geom_xpos[i,0]+np.abs(R[0])@e.model.geom_size[i])
    if first=="SUCCESS":
        e.active=True;e.course_phase="SECOND";status="SECOND_TIMEOUT";e.init_course_controller()
        for _ in range(480):
            if e.data.qpos[0]>=v14.TARGET2:passed=True
            cmd=v14.next_command(e,"envelope",passed);st,row=native(e,cmd,0 if passed or arm=="baseline" else 2);rows.append(row)
            lo,_=e.envelope.bounds(e.data);strip_clear|=bool(lo[0]>=strip_xmax)
            if st!="RUNNING":status="SECOND_"+st;break
            stable=stable+1 if passed and row[1]>=v14.TARGET2-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:second_ok=True;status="SECOND_SUCCESS";break
    second_steps=e.substeps-prefix_steps;second_end=e.data.qpos[:2].tolist()
    if second_ok:
        # Actual normal live continuation to the original goal. Disable all
        # candidate interventions after stable second-gap success.
        e.course_phase="GOAL";e.active_kind=None;status="GOAL_TIMEOUT"
        for _ in range(250):
            lo,_=e.envelope.bounds(e.data)
            # Must keep rear clearance on EVERY step when shifting inward.
            rear_clear=bool(lo[0]>=BOXES[1][0]+BOXES[1][2]+.02)
            cmd=goal_return_command(e,rear_clear);st,row=native(e,cmd,0);goals.append(row)
            if st!="RUNNING":status="GOAL_"+st;break
            dist=float(np.linalg.norm(e.data.qpos[:2]-GOAL))
            goal_stable=goal_stable+1 if rear_clear and dist<GOAL_RADIUS and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if goal_stable>=15:status="SUCCESS";break
    return {"seed":seed,"domain":domain,"terrain":"fixed" if seed%2==0 else "irregular","arm":arm,"setup":setup,
        "initial_xy":origin.tolist(),"first_status":first,"first_trace_sha256":digest(np.asarray(ptrace)),"first_substeps":prefix_steps,"handoff":handoff,
        "second_success":second_ok,"second_status":("SUCCESS" if second_ok else status),"second_end_xy":second_end,"second_substeps":second_steps,
        "strip_rear_clear":strip_clear,"goal_stable_controls":goal_stable,"goal_return_substeps":e.substeps-prefix_steps-second_steps,
        "status":status,"success":status=="SUCCESS","final_xy":e.data.qpos[:2].tolist(),"goal_distance":float(np.linalg.norm(e.data.qpos[:2]-GOAL)),
        "native_substeps":e.substeps,"peak_body_edge_m":e.max_edge,"peak_obstacle_force_N":e.peak_force,
        "numeric_valid":not e.numeric_invalid,"peak_total_normal_N":e.sample_peak_total_force,"min_contact_distance_m":e.sample_min_dist,"physics_force_samples":e.sample_n,
        "v18_interventions":e.intervention,"v18_events":e.events,"new_controls":e.new_controls,"new_started":e.new_started,"new_done":e.new_done,"new_events":e.new_events,
        "second_trace":rows,"goal_trace":goals,"second_trace_sha256":digest(np.asarray(rows)),"goal_trace_sha256":digest(np.asarray(goals))}
def metric(rows):
    return {"n":len(rows),"first_pass":sum(r["first_status"]=="SUCCESS" for r in rows),"second_pass":sum(r["second_success"] for r in rows),
        "raw_goal_success":sum(r["success"] for r in rows),"goal_success":sum(r["success"] and r["numeric_valid"] for r in rows),
        "contacts":sum(r["status"].endswith("_CONTACT") for r in rows),"exits":sum(r["status"].endswith("_BODY_CLEARANCE_EXIT") for r in rows),
        "falls":sum(r["status"].endswith("_FALL") for r in rows),"numeric_valid":sum(r["numeric_valid"] for r in rows),
        "mean_goal_distance":float(np.mean([r["goal_distance"] for r in rows])) if rows else None,
        "new_controls":sum(r["new_controls"] for r in rows),"new_started":sum(r["new_started"] for r in rows),"new_done":sum(r["new_done"] for r in rows),
        "statuses":{k:sum(r["status"]==k for r in rows) for k in sorted({r["status"] for r in rows})}}
def stats(rows):
    return {"all":metric(rows),**{d:metric([r for r in rows if r["domain"]==d]) for d in DOMAINS},
      **{m:metric([r for r in rows if r["terrain"]==m]) for m in ("fixed","irregular")},
      "conditional_second_pass":metric([r for r in rows if r["second_success"]])}
def matched(a,b):
    return v14.matched(a,b) and all(x["setup"]==y["setup"] for x,y in zip(a,b))
def gate(a,b):
    return a["all"]["goal_success"]>b["all"]["goal_success"] and all(a[k]["goal_success"]>=b[k]["goal_success"] and all(a[k][j]<=b[k][j] for j in ("contacts","falls","exits")) and a[k]["numeric_valid"]>=b[k]["numeric_valid"] for k in (*DOMAINS,"fixed","irregular"))
def run_arm(cache,ref,out,split,arm,workers):
    cache=ensure_assets(cache);ref=fetch_reference(ref);out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,[(cache,ref,s,domain,arm) for domain,seeds in SEEDS[split].items() for s in seeds]))
    q=stats(rows);(out/f"{split}_{arm}.json.gz").write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"))+"\n").encode(),mtime=0))
    (out/f"{split}_{arm}_summary.json").write_text(json.dumps(q,indent=2)+"\n");print(split,arm,q["all"],flush=True)
    return rows
def read_rows(out,split,arm):
    p=out/f"{split}_{arm}.json.gz"
    if p.exists():return json.loads(gzip.decompress(p.read_bytes()))
    q=json.loads((out/"index.json").read_text())[f"{split}_{arm}"]
    b=(out/q["file"]).read_bytes();assert hashlib.sha256(b).hexdigest()==q["sha256"]
    raw=lzma.decompress(b);assert hashlib.sha256(raw).hexdigest()==q["source_sha256"]
    return json.loads(raw)
def summarize(out):
    report={"scope":__doc__,"seeds":SEEDS,"arms":ARMS,"goal":GOAL.tolist(),"goal_radius":GOAL_RADIUS,"native_numeric_cap_N":10000.}
    for split in SEEDS:
        rows={a:read_rows(out,split,a) for a in ARMS};base=rows["baseline"];assert all(matched(base,rows[a]) for a in ARMS[1:])
        common=[all(rows[a][i]["numeric_valid"] for a in ARMS) for i in range(len(base))]
        q={"all_attempts":{a:stats(rr) for a,rr in rows.items()},"all_arm_common_valid":{a:stats([r for r,k in zip(rr,common) if k]) for a,rr in rows.items()},"pairwise":{}}
        for a in ARMS[1:]:
            mask=[x["numeric_valid"] and y["numeric_valid"] for x,y in zip(base,rows[a])]
            c0=stats([r for r,k in zip(base,mask) if k]);c1=stats([r for r,k in zip(rows[a],mask) if k])
            aa=q["all_attempts"];q["pairwise"][a]={"common_n":sum(mask),"baseline":c0,"candidate":c1,
                 "all_gate":gate(aa[a],aa["baseline"]),"common_gate":all(c0[d]["n"]>0 for d in DOMAINS) and gate(c1,c0)}
        report[split]=q
    report["qualified"]={a:all(report[s]["pairwise"][a][g] for s in SEEDS for g in ("all_gate","common_gate")) for a in ARMS[1:]};report["route_promotion"]=False
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");return report
def pack(source,out):
    out.mkdir(parents=True,exist_ok=False);index={}
    for split in SEEDS:
        for arm in ARMS:
            name=f"{split}_{arm}";raw=gzip.decompress((source/f"{name}.json.gz").read_bytes());b=lzma.compress(raw,preset=6);p=out/f"{name}.json.xz";p.write_bytes(b)
            index[name]={"file":p.name,"sha256":hashlib.sha256(b).hexdigest(),"source_sha256":hashlib.sha256(raw).hexdigest()}
            print(name,len(b),flush=True)
    (out/"index.json").write_text(json.dumps(index,indent=2)+"\n");shutil.copyfile(source/"summary.json",out/"summary.json")
    for split in SEEDS:
        for arm in ARMS:assert read_rows(out,split,arm)==read_rows(source,split,arm)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--split",choices=tuple(SEEDS),required=True);p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--workers",type=int,default=3);a=p.parse_args();run_arm(a.cache,a.reference_cache,a.output,a.split,a.arm,a.workers)
