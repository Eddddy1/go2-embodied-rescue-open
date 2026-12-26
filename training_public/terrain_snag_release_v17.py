# SPDX-License-Identifier: Apache-2.0
"""Native measured third-strip snag release skill with train-only matched branches."""
import argparse,fcntl,gzip,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco,torch
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,STEP
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_foot_branch_v15 import FootProbe
from training_public.terrain_gap_probe_v12 import ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_second_gap_v13 import snapshot,restore
from training_public.terrain_envelope_v10 import digest
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public.terrain_footspace_v04 import damped_map
from training_public.terrain_contact_v04 import LEGS
from training_public import terrain_supported_continuation_v14 as v14
C={"seed":170981,"train":list(range(170700,170724)),"validation":list(range(170940,170950)),"test":list(range(170960,170974)),"force_threshold_N":5.,"velocity_threshold":.18,"confirm_controls":3,"progress_m":.12,"clear_controls":10,"branch_controls":120,"force_cap_N":10000.,"workers":3,"max_prefix_to_snag":320,"max_train_captures":3,"capture_spacing":25}
MODES=("frozen","lift_retract","deep_retract","backoff_reach","inward_reach")
DIM=45
LIMIT=np.array([.15,.32,.35]*4)
class NumericStop(Exception):pass
def strip_snag(e):
    m,d=e.model,e.data;gid=int(e.terrain_ids[2]);out=np.zeros(4)
    for i,c in enumerate(d.contact[:d.ncon]):
        a,b=int(c.geom1),int(c.geom2)
        if a==gid:robot=b
        elif b==gid:robot=a
        else:continue
        if robot in e.foot_ids or m.geom_bodyid[robot]==0:continue
        name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[robot])) or ""
        if name[:2] in LEGS:
            force=np.zeros(6);mujoco.mj_contactForce(m,d,i,force);out[LEGS.index(name[:2])]+=max(0.,float(force[0]))
    return out
def info_feature(e,leg,info=None):
    info=e.foot_info() if info is None else info;f,_=info;snag=strip_snag(e);d=e.data
    # Four legs (load, slip, non-foot load, clearance, terrain rise, foot
    # velocity and relative x), actual strip contact, body state, leg one-hot.
    x=np.r_[np.clip(f/np.array([60.,1.,50.,.13,.13,1.,1.,.35]),-4,4).ravel(),np.clip(snag/50.,0,4),d.qvel[:2],d.xmat[e.base,8],np.sin(yaw(e)),np.cos(yaw(e)),np.eye(4)[leg]]
    assert x.shape==(DIM,) and np.isfinite(x).all()
    return x.astype(np.float32)
class SnagSkill:
    """One-shot live control. maybe_start(e) then control(e,cmd) each 20ms.
    control returns (command, 12D joint residual); no physics advance/reset.
    """
    def __init__(self,actor=None,mode=None):
        self.actor=actor;self.mode=mode;self.leg=None;self.count=0;self.last_leg=None;self.started=False;self.tick=0;self.onset=None;self.chosen=None;self.nonzero=0;self.support_defers=0;self.phases=[]
    def maybe_start(self,e):
        if self.started:return False
        s=strip_snag(e);leg=int(np.argmax(s))
        active=bool(s[leg]>C["force_threshold_N"] and abs(float(e.data.qvel[0]))<C["velocity_threshold"] and e.data.xmat[e.base,8]>.75)
        self.count=self.count+1 if active and self.last_leg==leg else int(active)
        self.last_leg=leg if active else None
        if self.count>=C["confirm_controls"]:
            self.start(e,leg);return True
        return False
    def start(self,e,leg):
        self.leg=int(leg);self.started=True;self.tick=0;self.onset=float(e.data.time)
        self.chosen=int(self.mode if self.mode is not None else self.actor(info_feature(e,leg)))
    def control(self,e,cmd):
        cmd=np.asarray(cmd).copy();out=np.zeros(12)
        if not self.started or self.chosen==0 or self.tick>=30:return cmd,out
        t=self.tick;self.tick+=1;leg=self.leg;f,_=e.foot_info()
        # The other legs carry support, checked by measured normal loads.
        others=np.delete(f[:,0],leg);supported=np.count_nonzero(others>5.)>=2
        phase="retract_lift" if t<10 else "reach" if t<20 else "recontact"
        if not supported:
            self.support_defers+=1;self.phases.append("support_defer");return cmd,out
        # Frozen gait remains; only one selected leg receives bounded Cartesian
        # DLS residual. Do not force lifting a heavily loaded leg.
        weight=.30 if f[leg,0]>35. else 1.
        k=self.chosen
        if k==1:vecs=((-0.028,0,.060),(.025,0,.065),(.020,0,.015))
        elif k==2:vecs=((-0.050,0,.088),(.047,0,.085),(.030,0,.012))
        elif k==3:vecs=((-0.045,0,.070),(.045,0,.075),(.020,0,.015))
        else:
            inward=np.clip((v14.CENTER2-e.data.qpos[1])*.25,-.022,.022)
            vecs=((-0.035,inward,.075),(.040,inward,.075),(.025,0,.015))
        i=0 if t<10 else 1 if t<20 else 2
        local=np.asarray(vecs[i])*weight
        # Continuous phase taper on recontact; keep high-level lateral/yaw correction.
        if i==2:local*=max(0.,1.-(t-20)/10.)
        cmd[0]=(-.12 if k==3 else .08) if i==0 else .14 if i==1 else min(cmd[0],.24)
        gid=int(e.foot_ids[leg]);jac=np.zeros((3,e.model.nv));mujoco.mj_jacGeom(e.model,e.data,jac,None,gid);ix=slice(3*leg,3*leg+3)
        out[ix]=damped_map(jac[:,e.va[ix]],np.r_[rot(yaw(e))@local[:2],local[2]])
        out=np.clip(out,-LIMIT,LIMIT);self.nonzero+=int(np.any(abs(out)>1e-8));self.phases.append(phase)
        return cmd,out
class SnagProbe(FootProbe):
    def reset_snag(self):
        self.skill=None;self.numeric_peak=0.;self.numeric_invalid=False;self.warning_start=np.array([w.number for w in self.data.warning]);self.max_contact=None;self.active=False
    def advance(self):
        m,d=self.model,self.data
        delta=np.zeros(12)
        if self.skill is not None:
            self.skill.maybe_start(self);self.cmd,delta=self.skill.control(self,self.cmd)
        raw=self.reference_action(self.reference_observation());self.reference_last=raw.astype(np.float32).copy()
        mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped.copy();target=np.clip(DEFAULT+RC["action_scale_rad"]*mapped+delta,self.lo_lim,self.hi_lim)
        for _ in range(DECIMATION):
            v=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*v;eff=RC["actuator_effort_limit_Nm"];lim=RC["actuator_velocity_limit_rad_s"]
            lo=np.clip(-eff*(1+v/lim),-eff,0.);hi=np.clip(eff*(1-v/lim),0.,eff)
            d.ctrl[self.aids]=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d);self.substeps+=1;mujoco.mj_kinematics(m,d)
            lb,ub=self.envelope.bounds(d);edge=max(abs(lb[1]),abs(ub[1]));self.max_edge=max(self.max_edge,float(edge))
            total=0.;obstacle=False;pair=None;peak=0.
            for i,c in enumerate(d.contact[:d.ncon]):
                a,b=int(c.geom1),int(c.geom2);ff=np.zeros(6);mujoco.mj_contactForce(m,d,i,ff);f=max(0.,float(ff[0]));total+=f
                if f>peak:peak=f;pair=(a,b,float(c.dist),f)
                if (a in self.obs_ids)^(b in self.obs_ids):
                    rg=b if a in self.obs_ids else a
                    if m.geom_bodyid[rg]!=0:self.peak_force=max(self.peak_force,f);obstacle|=f>1.
            if total>self.numeric_peak:self.numeric_peak=total;self.max_contact=pair
            if total>C["force_cap_N"] or not np.isfinite(np.r_[d.qpos,d.qvel,total]).all() or np.any(np.array([w.number for w in d.warning])>self.warning_start):
                self.numeric_invalid=True;raise NumericStop
            if obstacle:raise CollisionStop
            if edge>.8:raise ClearanceStop
        self.t+=1
def step(e):
    e.cmd=v14.next_command(e,"envelope",False)
    try:e.advance();status="RUNNING"
    except CollisionStop:status="CONTACT"
    except ClearanceStop:status="BODY_CLEARANCE_EXIT"
    except NumericStop:status="NUMERIC_INVALID"
    d=e.data
    if status=="RUNNING" and (d.xmat[e.base,8]<.55 or d.qpos[2]<.19):status="FALL"
    return status
def get_snap(e):
    return (snapshot(e),e.numeric_peak,e.max_contact,e.warning_start.copy())
def restore_snap(e,s):
    restore(e,s[0]);e.reset_snag();e.numeric_peak=s[1];e.max_contact=s[2]
def rollout(e,snap,leg,action):
    restore_snap(e,snap);e.skill=SnagSkill(mode=action);e.skill.start(e,leg);begin=e.data.qpos[:2].copy();start=e.substeps
    trace=[];forces=[];stable=0;release=None;progress=None;status="TIMEOUT";strip_max=float(e.data.geom_xpos[int(e.terrain_ids[2]),0]+np.abs(e.data.geom_xmat[int(e.terrain_ids[2])].reshape(3,3)[0])@e.model.geom_size[int(e.terrain_ids[2])])
    for i in range(C["branch_controls"]):
        st=step(e);d=e.data;f=strip_snag(e);forces.append(float(f[leg]));dx=float(d.qpos[0]-begin[0]);stable=stable+1 if f[leg]<C["force_threshold_N"] else 0
        if stable>=C["clear_controls"] and release is None:release=(i+1)*STEP
        if dx>=C["progress_m"] and progress is None:progress=(i+1)*STEP
        trace.append([i+1,float(d.qpos[0]),float(d.qpos[1]),float(d.xmat[e.base,8]),float(d.qvel[0]),e.numeric_peak,*f.tolist()])
        if st!="RUNNING":status=st;break
    lo,_=e.envelope.bounds(e.data);risk=status in ("CONTACT","BODY_CLEARANCE_EXIT","FALL","NUMERIC_INVALID")
    successful=bool(not risk and stable>=C["clear_controls"] and e.data.qpos[0]-begin[0]>=C["progress_m"])
    return {"mode":MODES[action],"status":status,"risk":risk,"numerical_valid":not e.numeric_invalid,"success":successful,"snag_leg":LEGS[leg],"start_xy":begin.tolist(),"end_xy":e.data.qpos[:2].tolist(),"progress_m":float(e.data.qpos[0]-begin[0]),"released_s":release,"progress_s":progress,"terminal_clear_controls":stable,"mean_snag_N":float(np.mean(forces)),"peak_snag_N":float(max(forces)),"snag_impulse_20ms_Ns":float(np.sum(forces)*STEP),"peak_normal_substep_N":e.numeric_peak,"max_contact_pair":e.max_contact,"strip_rear_clear":bool(lo[0]>=strip_max),"native_substeps":e.substeps-start,"peak_body_edge_m":e.max_edge,"peak_obstacle_force_N":e.peak_force,"nonzero_residual_controls":e.skill.nonzero,"support_defers":e.skill.support_defers,"phase_trace":e.skill.phases,"trace_sha256":digest(np.asarray(trace)),"trace":trace}
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer("mean",torch.zeros(DIM));self.register_buffer("std",torch.ones(DIM));self.layers=nn.Sequential(nn.Linear(DIM,32),nn.Tanh(),nn.Linear(32,len(MODES)))
    def forward(self,x):return self.layers((x-self.mean)/self.std)
def load(path):
    n=Net();sd=n.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(sd):raise ValueError("schema")
        for k,v in sd.items():
            a=z[k]
            if a.dtype!=np.float32 or a.shape!=tuple(v.shape) or not np.isfinite(a).all() or (k=="std" and np.any(a<=0)):raise ValueError(k)
            sd[k]=torch.tensor(a)
    n.load_state_dict(sd);n.eval()
    def actor(x):
        with torch.no_grad():return int(n(torch.from_numpy(x)[None]).argmax())
    return actor
def save(net,path):np.savez_compressed(path,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
def build(cache,ref,seed):
    with (cache/".v13_gap_build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=SnagProbe(cache,"fixed" if seed%2==0 else "irregular",ref);e.reset(seed=seed);fcntl.flock(lock,fcntl.LOCK_UN)
    e.substeps=0;e.max_edge=0.;e.peak_force=0.;e.reset_snag()
    return e
def worker(task):
    cache,ref,seed,split,weight=task;torch.set_num_threads(1);e=build(cache,ref,seed)
    try:pstatus,ptrace,pcmd=v14.prefix(e)
    except NumericStop:pstatus="NUMERIC_INVALID";ptrace=[]
    status="FIRST_"+pstatus;captures=[];prefix=e.substeps;detector=SnagSkill(mode=0);prefhash=digest(np.asarray(ptrace));count=0
    if pstatus=="SUCCESS":
        status="NO_SNAG";last_capture=-1000
        for j in range(C["max_prefix_to_snag"]):
            if detector.maybe_start(e) and j-last_capture>=C["capture_spacing"]:
                leg=detector.leg;ss=get_snap(e);x=info_feature(e,leg)
                captures.append((leg,ss,x,strip_snag(e).tolist()));last_capture=j
                if split!="train" or len(captures)>=C["max_train_captures"]:break
                detector=SnagSkill(mode=0)
            st=step(e)
            if st!="RUNNING":status="PRE_ONSET_"+st;break
            if e.data.qpos[0]>=v14.TARGET2:status="NO_SNAG_PASSED";break
            if detector.started and j-last_capture>=C["capture_spacing"]:detector=SnagSkill(mode=0)
    result={"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","first_status":pstatus,"pre_onset_status":status,"prefix_substeps":prefix,"prefix_trace_sha256":prefhash,"capture_count":len(captures),"captures":[]}
    for i,(leg,ss,x,force) in enumerate(captures):
        if split=="train":actions=list(range(len(MODES)))
        else:actions=[0,1,load(weight)(x)]
        qs=[rollout(e,ss,leg,a) for a in actions]
        chosen=max(range(len(qs)),key=lambda k:(qs[k]["numerical_valid"],not qs[k]["risk"],qs[k]["success"],qs[k]["progress_m"],-qs[k]["mean_snag_N"]))
        # Actual native integration vector and policy buffers, retained per capture.
        a,rl,last,cmd,t,n,edge,forcepeak=ss[0]
        row={"snag_leg":int(leg),"initial_snag_N":force,"feature":x.tolist(),"state_sha256":digest(a),"state":a.tolist(),"reference_last":rl.tolist(),"last":last.tolist(),"cmd":cmd.tolist(),"t":t,"substeps":n,"edge":edge,"peak_obstacle_force_N":forcepeak,"numeric_peak":ss[1],"max_contact":ss[2],"warnings":ss[3].tolist(),"branches":qs,"actions":actions,"teacher_choice":actions[chosen],"label_eligible":all(q["numerical_valid"] for q in qs)}
        result["captures"].append(row)
    return result
def metrics(rows,arm):
    q=[r["captures"][0]["branches"][arm] for r in rows if r["captures"]]
    common=[r["captures"][0]["branches"][arm] for r in rows if r["captures"] and r["captures"][0]["label_eligible"]]
    def counts(zz):return {"n":len(zz),"successful":sum(x["success"] and x["numerical_valid"] for x in zz),"risks":sum(x["risk"] for x in zz),"release_detected":sum(x["released_s"] is not None for x in zz),"progress_threshold":sum(x["progress_s"] is not None for x in zz),"strip_rear_clear":sum(x["strip_rear_clear"] for x in zz),"numeric_valid":sum(x["numerical_valid"] for x in zz),"mean_progress_m":float(np.mean([x["progress_m"] for x in zz])) if zz else None,"mean_snag_N":float(np.mean([x["mean_snag_N"] for x in zz])) if zz else None}
    return {"attempted":len(rows),"prefix_success":sum(r["first_status"]=="SUCCESS" for r in rows),"onset":len(q),"all_attempt_success":sum(x["success"] and x["numerical_valid"] for x in q),"conditional":counts(q),"common":counts(common)}
def report_gate(rows):
    base=[metrics(rows,i) for i in (0,1)];c=metrics(rows,2)
    return all(c["common"]["successful"]>b["common"]["successful"] and c["common"]["risks"]<=b["common"]["risks"] and c["all_attempt_success"]>=b["all_attempt_success"] for b in base) and all(metrics([r for r in rows if r["terrain"]==terrain],2)["common"]["successful"]>=metrics([r for r in rows if r["terrain"]==terrain],a)["common"]["successful"] and metrics([r for r in rows if r["terrain"]==terrain],2)["common"]["risks"]<=metrics([r for r in rows if r["terrain"]==terrain],a)["common"]["risks"] for a in (0,1) for terrain in ("fixed","irregular"))
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache/rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--mode",choices=("train","test"),default="train");a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache);ref=fetch_reference(a.reference_cache)
    if a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=False)
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            tr=[]
            for r in pool.map(worker,[(cache,ref,s,"train",None) for s in C["train"]]):
                tr.append(r);print("train",r["seed"],r["first_status"],r["capture_count"],flush=True)
        cap=[c for r in tr for c in r["captures"]];valid=[c for c in cap if c["label_eligible"]];x=np.asarray([c["feature"] for c in valid],np.float32);y=np.asarray([c["teacher_choice"] for c in valid],np.int64)
        report={"config":C,"modes":MODES,"train":tr,"labels":len(y),"class_counts":np.bincount(y,minlength=len(MODES)).tolist(),"branch_native_substeps":sum(q["native_substeps"] for c in cap for q in c["branches"]),"train_capture_count":len(cap)}
        # Preserve negative result without pretending model exists if no valid samples.
        if len(y)<4:
            (a.output/"training.json.gz").write_bytes(gzip.compress(json.dumps(report).encode(),mtime=0));raise RuntimeError("insufficient genuine snag states")
        torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"]);net=Net();net.mean.copy_(torch.tensor(x).mean(0));net.std.copy_(torch.tensor(x).std(0).clamp_min(.05));opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005);curve=[]
        for i in range(450):
            ix=rng.integers(len(y),size=16);loss=nn.functional.cross_entropy(net(torch.tensor(x[ix])),torch.tensor(y[ix]));opt.zero_grad();loss.backward();opt.step()
            if i%25==0 or i==449:curve.append([i+1,float(loss)])
        save(net,a.output/"model.npz");np.savez_compressed(a.output/"labels.npz",observations=x,actions=y)
        report.update({"updates":450,"curve":curve,"obs_sha256":digest(x),"actions_sha256":digest(y)})
        (a.output/"training.json.gz").write_bytes(gzip.compress(json.dumps(report).encode(),mtime=0))
    for split in (("validation",) if a.mode=="train" else ("test",)):
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            rows=[]
            for r in pool.map(worker,[(cache,ref,s,split,a.output/"model.npz") for s in C[split]]):
                rows.append(r);print(split,r["seed"],r["first_status"],r["capture_count"],flush=True)
        rep={"config":C,"modes":MODES,"trials":rows,"arms":{k:metrics(rows,i) for i,k in enumerate(("frozen","heuristic","learned"))},"gate":report_gate(rows)}
        (a.output/(split+".json.gz")).write_bytes(gzip.compress(json.dumps(rep).encode(),mtime=0));print(split,rep["arms"],rep["gate"],flush=True)
if __name__=="__main__":main()
