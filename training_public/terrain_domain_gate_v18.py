# SPDX-License-Identifier: Apache-2.0
"""Independent native two-gap robustness protocol under explicit domain shifts.

Diagnostic frozen comparison. Preserve normal-start trajectory; matched
domain parameters are assigned only before first native step. No altered
obstacle geometry or relaxed risk stop. Controller sees measured state,
not domain name or perturbation parameters.
"""
import argparse,fcntl,gzip,json,math,lzma,hashlib,shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch,mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_foot_branch_v15 import FootProbe,step
from training_public.terrain_gap_probe_v12 import ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_motion_model_v11 import yaw
from training_public.terrain_envelope_v10 import digest
from training_public import terrain_supported_continuation_v14 as v14
DOMAINS=("nominal","low_friction","mass_high","strip_high","combined")
# Each domain has both fixed and irregular original scene families.
SEEDS={"validation":{d:list(range(18000+20*i,18004+20*i)) for i,d in enumerate(DOMAINS)},
       "test":{d:list(range(18200+20*i,18206+20*i)) for i,d in enumerate(DOMAINS)}}
def factors(seed,domain):
    r=np.random.default_rng(seed+1800003)
    f=float(r.uniform(.62,.78)) if domain in ("low_friction","combined") else 1.
    mass=float(r.uniform(1.10,1.20)) if domain in ("mass_high","combined") else 1.
    height=float(r.uniform(1.10,1.22)) if domain in ("strip_high","combined") else 1.
    return f,mass,height
class DomainProbe(FootProbe):
    def __init__(self,cache,mode,ref):
        super().__init__(cache,mode,ref);self.numeric_invalid=False;self.sample_peak_total_force=0.;self.sample_min_dist=0.;self.sample_n=0
        self.arm="baseline";self.controllers={};self.active_kind=None;self.intervention={"step":0,"snag":0,"heuristic":0};self.events=[];self.stall_controls=0;self.cooldown=0
    def domain_reset(self,seed,domain):
        self.reset(seed=seed);d,m=self.data,self.model;f,mass,height=factors(seed,domain)
        robot_bodies=np.flatnonzero(m.body_mass>0);robot_geoms=np.flatnonzero((m.geom_bodyid>0)&((m.geom_contype!=0)|(m.geom_conaffinity!=0)))
        before_mass=float(m.body_mass[robot_bodies].sum())
        ground_ids=np.asarray(self.ground_ids,dtype=int);old_friction=m.geom_friction[ground_ids,0].copy();old_foot=m.geom_friction[self.foot_ids,0].copy()
        i=int(self.terrain_ids[2]);old_h=float(m.geom_size[i,2]);old_top=self.ground(m.geom_pos[i,:2])
        if domain!="nominal":
            m.geom_friction[np.r_[ground_ids,robot_geoms],0]*=f
            m.body_mass[robot_bodies]*=mass;m.body_inertia[robot_bodies]*=mass
            m.geom_size[i,2]*=height;m.geom_pos[i,2]*=height;self.layout[2,4]*=height
            qp=d.qpos.copy();qv=d.qvel.copy();mujoco.mj_setConst(m,d);d.qpos[:]=qp;d.qvel[:]=qv;mujoco.mj_forward(m,d)
        new_top=self.ground(m.geom_pos[i,:2])
        if not np.isclose(new_top,old_top*height,rtol=1e-8,atol=1e-8):
            raise RuntimeError("terrain ray did not observe adjusted strip height")
        return {"domain":domain,"friction_scale":f,"mass_scale":mass,"strip_height_scale":height,
                "mass_kg_before":before_mass,"mass_kg_after":float(m.body_mass[robot_bodies].sum()),
                "ground_friction_before":old_friction.tolist(),"ground_friction_after":m.geom_friction[ground_ids,0].tolist(),
                "foot_friction_before":old_foot.tolist(),"foot_friction_after":m.geom_friction[self.foot_ids,0].tolist(),
                "strip_halfheight_before":old_h,"strip_halfheight_after":float(m.geom_size[i,2]),"strip_ray_before":old_top,"strip_ray_after":new_top,
                "layout":self.layout.tolist(),"geom_quat":m.geom_quat[self.terrain_ids].tolist(),
                "state_sha256":digest(np.r_[d.qpos,d.qvel,self.reference_last,self.last])}
    def setup_controllers(self):
        # Only the frozen native controller enters baseline/heuristic. The
        # candidate adapters are imported after their training is finalized.
        if self.arm in ("integrated","step_only"):
            from training_public import terrain_supported_step_v16 as v16
            self.controllers["step"]=v16.PhaseStepController(self,v16.load_actor(ROOT/"models/terrain_supported_step_v16.npz"))
        if self.arm in ("integrated","snag_only"):
            from training_public import terrain_snag_release_v17 as v17
            self.controllers["snag"]=v17.SnagSkill(v17.load(ROOT/"models/terrain_snag_release_v17.npz"))
    def _finish_event(self,kind,reason):
        self.events.append({"event":"finish","kind":kind,"time_s":float(self.data.time),"x":float(self.data.qpos[0]),"reason":reason})
        self.active_kind=None;self.cooldown=20
    def _prepare_candidate(self,info):
        if not self.active or self.arm in ("baseline","v15_heuristic"):return np.zeros(12)
        if self.k==0:
            if self.active_kind:self._finish_event(self.active_kind,"terminal")
            return np.zeros(12)
        d=self.data;f,_=info;self.cooldown=max(0,self.cooldown-1)
        slow=bool(self.cmd[0]>.18 and abs(d.qvel[0])<.08 and d.xmat[self.base,8]>.90)
        self.stall_controls=self.stall_controls+1 if slow else 0
        i=int(self.terrain_ids[2]);R=d.geom_xmat[i].reshape(3,3);xmax=float(d.geom_xpos[i,0]+np.abs(R[0])@self.model.geom_size[i])
        near=bool(d.qpos[0]>=v14.TARGET1-.05 and d.qpos[0]<=xmax+.16)
        if self.active_kind is None and self.cooldown==0 and near:
            snag=self.controllers.get("snag");stepper=self.controllers.get("step")
            if snag is not None and snag.maybe_start(self):
                self.active_kind="snag"
            elif stepper is not None and self.stall_controls>=15 and np.sum(f[:,0]>5.)>=3 and stepper.start():
                self.active_kind="step"
            if self.active_kind is not None:self.events.append({"event":"start","kind":self.active_kind,"time_s":float(d.time),"x":float(d.qpos[0])})
        if self.active_kind=="step":
            # v16 was trained with .12m/s during world-anchored single-foot
            # motion; then the outer v14 envelope guidance resumes.
            self.cmd=np.array([.12,0.,0.])
        if self.active_kind=="snag":
            c=self.controllers["snag"];self.cmd,q=c.control(self,self.cmd)
            self.intervention["snag"]+=int(np.any(q))
            if c.chosen==0:self._finish_event("snag","learned_decline")
            return q
        return np.zeros(12)
    def _joint_delta(self,info,nominal,prepared):
        if self.arm=="baseline" or self.k==0:return np.zeros(12)
        if self.arm=="v15_heuristic":
            r=super().delta(2,info);self.intervention["heuristic"]+=int(np.any(r));return r
        if self.active_kind=="step":
            q=self.controllers["step"].delta(np.clip(nominal,self.lo_lim,self.hi_lim))
            self.intervention["step"]+=int(np.any(q));return q
        return prepared
    def _post_control(self):
        if self.active_kind=="step":
            c=self.controllers["step"];c.observe()
            if not c.active or c.done or c.failed:self._finish_event("step","failed" if c.failed else "done")
        if self.active_kind=="snag":
            c=self.controllers["snag"]
            if c.tick>=30:self._finish_event("snag","phase_budget_complete")
    def advance(self):
        # Same native reference action and bounded motor envelope as v15.
        # Every arm, including prefix, samples ALL normal contacts at 2ms,
        # with explicit numerical eligibility and unchanged outer guards.
        m,d=self.model,self.data
        info=self.foot_info() if self.active else None
        prepared=self._prepare_candidate(info) if self.active else np.zeros(12)
        raw=self.reference_action(self.reference_observation());mapped=np.zeros(12);mapped[self.perm]=raw
        nominal=DEFAULT+RC["action_scale_rad"]*mapped
        delta=self._joint_delta(info,nominal,prepared) if self.active else np.zeros(12)
        if delta.shape!=(12,) or not np.isfinite(delta).all() or np.max(np.abs(delta))>.7:raise ValueError("invalid candidate residual")
        self.last_delta=delta.copy();self.reference_last=raw.astype(np.float32).copy();self.last=mapped.copy()
        if self.active_kind=="step":nominal=np.clip(nominal,self.lo_lim,self.hi_lim)
        target=np.clip(nominal+delta,self.lo_lim,self.hi_lim)
        for _ in range(DECIMATION):
            v=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*v
            effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
            lo=np.clip(-effort*(1+v/limit),-effort,0.);hi=np.clip(effort*(1-v/limit),0.,effort)
            applied=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            if self.active:self.saturations+=int(np.sum(np.abs(applied-tau)>1e-8));self.motor_samples+=12
            d.ctrl[self.aids]=applied
            mujoco.mj_step(m,d);self.substeps+=1;mujoco.mj_kinematics(m,d);self.sample_n+=1
            lb,ub=self.envelope.bounds(d);edge=max(abs(lb[1]),abs(ub[1]));self.max_edge=max(self.max_edge,float(edge))
            total=0.;md=0.;hit=False
            for j,c in enumerate(d.contact[:d.ncon]):
                ff=np.zeros(6);mujoco.mj_contactForce(m,d,j,ff);total+=max(0.,float(ff[0]));md=min(md,float(c.dist))
                a,b=int(c.geom1),int(c.geom2)
                if (a in self.obs_ids)^(b in self.obs_ids):
                    q=b if a in self.obs_ids else a
                    if m.geom_bodyid[q]!=0:
                        self.peak_force=max(self.peak_force,float(ff[0]));hit|=ff[0]>1.
            self.sample_peak_total_force=max(self.sample_peak_total_force,total);self.sample_min_dist=min(self.sample_min_dist,md)
            if total>10000. or any(w.number for w in d.warning) or not np.isfinite(np.r_[d.qpos,d.qvel,total]).all():self.numeric_invalid=True
            if hit:raise CollisionStop
            if edge>.8:raise ClearanceStop
        self.t+=1
        if self.active:self._post_control()

def worker(task):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1)
    with (cache/".v13_gap_build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=DomainProbe(cache,"fixed" if seed%2==0 else "irregular",ref);setup=e.domain_reset(seed,domain);fcntl.flock(lock,fcntl.LOCK_UN)
    origin=e.data.qpos[:2].copy();e.substeps=0;e.max_edge=0.;e.peak_force=0.
    first,ptrace,pcmd=v14.prefix(e);handoff=v14.support(e);prefix_steps=e.substeps
    e.arm=arm
    rows=[];diag=[];stable=0;passed=False;strip_clear=False;status="FIRST_"+first
    i=int(e.terrain_ids[2]);R=e.data.geom_xmat[i].reshape(3,3);strip_xmax=float(e.data.geom_xpos[i,0]+np.abs(R[0])@e.model.geom_size[i])
    if first=="SUCCESS":
        e.active=True;status="SECOND_TIMEOUT";e.setup_controllers()
        for _ in range(480):
            if e.data.qpos[0]>=v14.TARGET2:passed=True
            st,row,dg=step(e,0 if arm=="baseline" else 2,passed,True);rows.append(row);diag.append(dg)
            lo,_=e.envelope.bounds(e.data);strip_clear|=bool(lo[0]>=strip_xmax)
            if st!="RUNNING":status="SECOND_"+st;break
            stable=stable+1 if passed and row[1]>=v14.TARGET2-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:status="SUCCESS";break
    # Compact exact core position trajectory and per-control diagnostic aggregates.
    d=np.asarray(diag);near=d[(d[:,1]>=2.)&(d[:,1]<=2.22)&(d[:,7]>.15)] if len(d) else np.empty((0,51))
    diagnostic={"strip_window_controls":len(near),"strip_stalled_controls":int(np.sum(np.abs(near[:,8])<.08)) if len(near) else 0,
        "mean_per_control_nonfoot_N":float(d[:,10].mean()) if len(d) else None,
        "mean_abs_joint_residual_rad":float(d[:,18].mean()) if len(d) else None,
        "torque_saturation_fraction":float(d[:,15].sum()/max(1.,d[:,16].sum())) if len(d) else None}
    return {"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","domain":domain,"setup":setup,"arm":arm,
        "initial_xy":origin.tolist(),"first_status":first,"first_substeps":prefix_steps,"first_trace_sha256":digest(np.asarray(ptrace)),"handoff":handoff,
        "strip_rear_cleared":strip_clear,"second_passed_x":passed,"success":status=="SUCCESS","status":status,"final_xy":e.data.qpos[:2].tolist(),
        "native_substeps":e.substeps,"second_native_substeps":e.substeps-prefix_steps,"peak_body_edge_m":e.max_edge,"peak_obstacle_force_N":e.peak_force,
        "sampled_numeric_valid":not e.numeric_invalid,"sampled_peak_total_normal_N":e.sample_peak_total_force,"sampled_min_contact_dist_m":e.sample_min_dist,"sampled_physics_substeps":e.sample_n,
        "interventions":e.intervention,"events":e.events,"diagnostics":diagnostic,"second_trace":rows,"second_trace_sha256":digest(np.asarray(rows))}

def metric(rows):
    if not rows:
        return {"n":0,"first_pass":0,"second_pass":0,"second_passed_x":0,"contacts":0,"exits":0,"falls":0,"mean_final_x":None,"statuses":{},"strip_rear_clear":0,"numerically_valid":0,"strip_stalled_controls":0,"interventions":{"step":0,"snag":0,"heuristic":0}}
    a=v14.metric(rows);a["strip_rear_clear"]=sum(r["strip_rear_cleared"] for r in rows)
    a["numerically_valid"]=sum(r["sampled_numeric_valid"] for r in rows);a["strip_stalled_controls"]=sum(r["diagnostics"]["strip_stalled_controls"] for r in rows)
    a["interventions"]={k:sum(r["interventions"][k] for r in rows) for k in ("step","snag","heuristic")}
    return a
def stats(rows):
    return {"all":metric(rows),**{d:metric([r for r in rows if r["domain"]==d]) for d in DOMAINS},
      **{m:metric([r for r in rows if r["terrain"]==m]) for m in ("fixed","irregular")},
      "conditional":metric([r for r in rows if r["first_status"]=="SUCCESS"]) if any(r["first_status"]=="SUCCESS" for r in rows) else None}
def matched(a,b):
    return v14.matched(a,b) and all(x["setup"]==y["setup"] for x,y in zip(a,b))
def gate(a,b):
    return a["all"]["second_pass"]>b["all"]["second_pass"] and all(a[k]["second_pass"]>=b[k]["second_pass"] and all(a[k][j]<=b[k][j] for j in ("contacts","falls","exits")) and a[k]["numerically_valid"]>=b[k]["numerically_valid"] for k in (*DOMAINS,"fixed","irregular"))
def run_arm(cache,ref,out,split,arm,workers):
    cache=ensure_assets(cache);ref=fetch_reference(ref);out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,[(cache,ref,s,domain,arm) for domain,seeds in SEEDS[split].items() for s in seeds]))
    q=stats(rows);(out/f"{split}_{arm}.json.gz").write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"))+"\n").encode(),mtime=0))
    (out/f"{split}_{arm}_summary.json").write_text(json.dumps(q,indent=2)+"\n");print(split,arm,q["all"],flush=True)
    return rows
ARMS=("baseline","v15_heuristic","step_only","snag_only","integrated")
def read_rows(out,split,arm):
    p=out/f"{split}_{arm}.json.gz"
    if p.exists():return json.loads(gzip.decompress(p.read_bytes()))
    q=json.loads((out/"index.json").read_text())[f"{split}_{arm}"]
    b=(out/q["file"]).read_bytes();assert hashlib.sha256(b).hexdigest()==q["sha256"]
    raw=lzma.decompress(b);assert hashlib.sha256(raw).hexdigest()==q["source_sha256"]
    return json.loads(raw)
def pack(source,out):
    out.mkdir(parents=True,exist_ok=False);index={}
    for split in SEEDS:
        for arm in ARMS:
            name=f"{split}_{arm}";raw=gzip.decompress((source/f"{name}.json.gz").read_bytes())
            b=lzma.compress(raw,preset=6);p=out/f"{name}.json.xz";p.write_bytes(b)
            index[name]={"file":p.name,"sha256":hashlib.sha256(b).hexdigest(),"source_sha256":hashlib.sha256(raw).hexdigest()}
            print(name,len(b),flush=True)
    (out/"index.json").write_text(json.dumps(index,indent=2)+"\n")
    shutil.copyfile(source/"summary.json",out/"summary.json")
    for split in SEEDS:
        for arm in ARMS:assert read_rows(out,split,arm)==read_rows(source,split,arm)

def summarize(out):
    report={"scope":"five disjoint physical stress domains, 2ms numeric audit, all-attempt and common eligible native continuous two-gap comparison; diagnostic integration only, no full rescue","seeds":SEEDS,"arms":ARMS,
        "domain_factors":{"nominal":[1,1,1],"low_friction":[.62,.78],"mass_high":[1.10,1.20],"strip_high":[1.10,1.22],"combined":"all three sampled independently train-free"},
        "numeric_threshold_N":10000.,"warning_or_nonfinite_invalid":True}
    for split in SEEDS:
        rows={a:read_rows(out,split,a) for a in ARMS};base=rows["baseline"]
        assert all(matched(base,rows[a]) for a in ARMS[1:])
        common=[all(rows[a][i]["sampled_numeric_valid"] for a in ARMS) for i in range(len(base))]
        # Never remove numerically invalid attempts from unconditional
        # denominator. Keep raw geometric outcomes in a separate table.
        adjusted={a:[{**r,"success":bool(r["success"] and r["sampled_numeric_valid"])} for r in rr] for a,rr in rows.items()}
        q={"raw":{a:stats(rr) for a,rr in rows.items()},
            "all_attempts_numeric_valid_success":{a:stats(rr) for a,rr in adjusted.items()},
            "common_all_arms_eligible":{a:stats([r for r,valid in zip(rr,common) if valid]) for a,rr in rows.items()},
            "pairwise":{}}
        for a in ARMS[1:]:
            mask=[x["sampled_numeric_valid"] and y["sampled_numeric_valid"] for x,y in zip(base,rows[a])]
            c0=stats([r for r,valid in zip(base,mask) if valid]);c1=stats([r for r,valid in zip(rows[a],mask) if valid])
            aa=q["all_attempts_numeric_valid_success"]
            q["pairwise"][a]={"common_n":sum(mask),"baseline":c0,"candidate":c1,
              "all_attempt_gate":gate(aa[a],aa["baseline"]),
              "common_gate":all(c0[d]["n"]>0 for d in DOMAINS) and gate(c1,c0)}
        report[split]=q
    report["integrated_gate"]=all(report[s]["pairwise"]["integrated"][g] for s in SEEDS for g in ("all_attempt_gate","common_gate"))
    report["route_promotion"]=False
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--split",choices=tuple(SEEDS),required=True);p.add_argument("--arm",choices=("baseline","v15_heuristic","step_only","snag_only","integrated"),required=True);p.add_argument("--workers",type=int,default=2);a=p.parse_args();run_arm(a.cache,a.reference_cache,a.output,a.split,a.arm,a.workers)
