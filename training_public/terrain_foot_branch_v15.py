# SPDX-License-Identifier: Apache-2.0
"""Train low-level Cartesian foot residual selection on true supported handoffs.

Frozen v14 normal-start prefix and envelope feedback. A train-only native
branch teacher enumerates bounded foot-target residual modes from the exact
integration state, scores 200ms actual rollouts, and supplies labels to a
small proprioceptive/terrain classifier. On heldout live trials no branching,
pose resets or injected forces. Same original collision geometry and 2ms stops.
"""
import argparse,fcntl,gzip,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_gap_probe_v12 import GapProbe,ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_motion_model_v11 import get_x,yaw,rot
from training_public.terrain_second_gap_v13 import snapshot,restore
from training_public.terrain_envelope_v10 import digest
from training_public.terrain_contact_v04 import ContactProbe,LEGS
from training_public.terrain_footspace_v04 import damped_map
from training_public.terrain_v02 import RAY_GROUP,RAY_DOWN
from training_public import terrain_supported_continuation_v14 as v14
SEEDS={"train":list(range(15500,15516)),"validation":list(range(15540,15548)),"test":list(range(15560,15572))}
MODES=("zero","small_lift","lift_forward","single_foot","snag_retract")
H=10;MAX=48
# all dimensions are physical units; per-leg DLS has bounded joint residual.
MAX_CART=np.array([.045,.015,.075])
MAX_JOINT=np.array([.10,.22,.25]*4)
class FootProbe(GapProbe):
    def __init__(self,cache,mode,ref):
        super().__init__(cache,mode,ref)
        self.contact_probe=ContactProbe(self);self.foot_ids=np.array([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,x) for x in LEGS])
        self.jac=np.zeros((3,self.model.nv));self.hit=np.array([-1],np.int32)
        self.active=False;self.k=0;self.last_delta=np.zeros(12);self.saturations=0;self.motor_samples=0
    def ground(self,xy):
        d=self.data;origin=np.r_[xy,d.qpos[2]+1.];dist=mujoco.mj_ray(self.model,d,origin,RAY_DOWN,RAY_GROUP,True,-1,self.hit)
        if dist<0:raise ValueError("missing terrain ray")
        return float(origin[2]-dist)
    def foot_info(self):
        d,m=self.data,self.model;R=rot(yaw(self));forward=R[:,0]
        load,slip,nonfoot,_=self.contact_probe.sample()
        f=[]
        for i,gid in enumerate(self.foot_ids):
            pos=d.geom_xpos[gid].copy();g=self.ground(pos[:2])
            ahead=max(self.ground(pos[:2]+a*forward) for a in (.06,.12,.18))
            mujoco.mj_jacGeom(m,d,self.jac,None,int(gid));vel=self.jac@d.qvel
            f.append([load[i],slip[i],self.contact_probe.leg_nonfoot[i],pos[2]-m.geom_size[gid,0]-g,ahead-g,float(vel[:2]@forward),float(vel[2]),float(pos[0]-d.qpos[0])])
        return np.asarray(f),nonfoot
    def feature(self,info):
        f,_=info;cmd=v14.next_command(self,"envelope",False);lo,hi=self.envelope.bounds(self.data)
        return np.r_[get_x(self,cmd),np.clip(f/np.array([60.,1.,50.,.13,.13,1.,1.,.35]),-4.,4.).ravel(),.8+lo[1],.8-hi[1],v14.TARGET2-self.data.qpos[0]].astype(np.float32)
    def delta(self,k,info):
        if k==0:return np.zeros(12)
        f,_=info;load=f[:,0];snag=f[:,2];clear=f[:,3];rise=f[:,4];forward=f[:,5];vz=f[:,6]
        # Gate by swing/loaded state and only apply near a measured rise or snag.
        threat=np.clip((rise+.025-clear)/.075,0.,1.)
        threat=np.maximum(threat,np.clip(snag/40.,0.,1.))
        swing=np.where(load<=5.,1.,np.clip((25.-load)/25.,0.,.22))
        # No simultaneous forced lift of multiple loaded support feet.
        weights=swing*threat
        weights=np.where((rise>.012)|(snag>5.),weights,0.)
        if k==3:
            # One lowest-load threatened foot; if loaded, retain most stance.
            score=threat-.20*np.clip(load/40.,0.,2.)+.05*np.maximum(forward,0.)
            score=np.where((rise>.012)|(snag>5.),score,-100.)
            i=int(np.argmax(score));keep=np.zeros(4)
            if score[i]>-90:keep[i]=max(weights[i],.23 if np.sum(load>5.)>=3 else 0.)
            weights=keep
        # No residual when command is the terminal zero-gait stop.
        if self.cmd[0]<.05:return np.zeros(12)
        R=rot(yaw(self));out=np.zeros(12);m,d=self.model,self.data
        for i,gid in enumerate(self.foot_ids):
            if k==1:local=np.array([.008,0.,.038])*weights[i]
            elif k==2:local=np.array([.035,0.,.067])*weights[i]
            elif k==3:local=np.array([.028,0.,.072])*weights[i]
            else:local=np.array([-.025 if snag[i]>5. else .019,0.,.065])*weights[i]
            local=np.clip(local,-MAX_CART,MAX_CART)
            if not np.any(local):continue
            target=np.r_[R@local[:2],local[2]]
            mujoco.mj_jacGeom(m,d,self.jac,None,int(gid));ix=slice(3*i,3*i+3)
            out[ix]=damped_map(self.jac[:,self.va[ix]],target)
        return np.clip(out,-MAX_JOINT,MAX_JOINT)
    def advance(self):
        if not self.active:return super().advance()
        m,d=self.model,self.data
        info=self.foot_info();delta=self.delta(self.k,info);self.last_delta=delta.copy()
        ob=self.reference_observation();raw=self.reference_action(ob)
        self.reference_last=raw.astype(np.float32).copy();mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped.copy()
        target=np.clip(DEFAULT+RC["action_scale_rad"]*mapped+delta,self.lo_lim,self.hi_lim)
        for _ in range(DECIMATION):
            v=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*v
            effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
            lo=np.clip(-effort*(1+v/limit),-effort,0.);hi=np.clip(effort*(1-v/limit),0.,effort)
            applied=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            self.saturations+=int(np.sum(np.abs(applied-tau)>1e-8));self.motor_samples+=12
            d.ctrl[self.aids]=applied
            mujoco.mj_step(m,d);self.substeps+=1;mujoco.mj_kinematics(m,d)
            lb,ub=self.envelope.bounds(d);edge=max(abs(lb[1]),abs(ub[1]));self.max_edge=max(self.max_edge,float(edge))
            for j,c in enumerate(d.contact[:d.ncon]):
                a,b=int(c.geom1),int(c.geom2)
                if (a in self.obs_ids)^(b in self.obs_ids):
                    q=b if a in self.obs_ids else a
                    if m.geom_bodyid[q]!=0:
                        ff=np.zeros(6);mujoco.mj_contactForce(m,d,j,ff);self.peak_force=max(self.peak_force,float(ff[0]))
                        if ff[0]>1.:raise CollisionStop
            if edge>.8:raise ClearanceStop
        self.t+=1

def step(e,k,passed=False,record=True):
    e.k=int(0 if passed else k);e.cmd=v14.next_command(e,"envelope",passed)
    before=e.foot_info() if record else None
    sat0=e.saturations;n0=e.motor_samples
    try:e.advance();st="RUNNING"
    except CollisionStop:st="CONTACT"
    except ClearanceStop:st="BODY_CLEARANCE_EXIT"
    d=e.data;up=float(d.xmat[e.base,8]);psi=yaw(e)
    if st=="RUNNING" and (up<.55 or d.qpos[2]<.19):st="FALL"
    if not np.isfinite(np.r_[d.qpos,d.qvel]).all():raise FloatingPointError("native state nonfinite")
    row=[float(d.time),float(d.qpos[0]),float(d.qpos[1]),up,psi,float(np.linalg.norm(d.qvel[:2])),e.max_edge]
    if not record:return st,row,None
    f,nonfoot=before;lo,hi=e.envelope.bounds(d)
    # Actual leg load, slip, snag, clearance, preview, velocity and position.
    rec=[*row,float(e.cmd[0]),float(d.qvel[0]),float(d.qpos[2]),float(nonfoot),float(lo[0]),float(hi[0]),float(lo[1]),float(hi[1]),
         e.saturations-sat0,e.motor_samples-n0,int(e.k),float(np.max(np.abs(e.last_delta))),*f.ravel().tolist()]
    return st,row,rec

def branch_teacher(e):
    s=snapshot(e);original=(e.k,e.last_delta.copy(),e.saturations,e.motor_samples)
    begin=e.data.qpos[:2].copy();scores=[];counts=[];qualities=[]
    for k in range(len(MODES)):
        restore(e,s);e.k,e.last_delta,e.saturations,e.motor_samples=original[0],original[1].copy(),original[2],original[3]
        start=e.substeps;st="RUNNING";minup=1.
        for _ in range(H):
            st,row,_=step(e,k,False,False);minup=min(minup,row[3])
            if st!="RUNNING":break
        d=e.data;lo,hi=e.envelope.bounds(d);mid=.5*(lo[1]+hi[1])
        # Risk-first. Measured future progress after actual low-level actuation;
        # never use test evidence or a kinematic rollout for labels.
        progress=float(d.qpos[0]-begin[0])
        score=10.*(st=="RUNNING")+7.*progress-1.3*abs(mid-v14.CENTER2)-.4*abs(yaw(e))-2.*max(0.,e.max_edge-.75)-.8*max(0.,.92-minup)-.012*k
        scores.append(score);counts.append(e.substeps-start);qualities.append([progress,float(minup)])
    restore(e,s);e.k,e.last_delta,e.saturations,e.motor_samples=original[0],original[1].copy(),original[2],original[3]
    return int(np.argmax(scores)),np.asarray(scores,np.float32),sum(counts),np.asarray(qualities,np.float32)

class Net(torch.nn.Module):
    def __init__(self,n):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(n,64),torch.nn.Tanh(),torch.nn.Linear(64,32),torch.nn.Tanh(),torch.nn.Linear(32,len(MODES)))
    def forward(self,x):return self.net(x)
def fit(a):
    torch.set_num_threads(1);torch.manual_seed(1515);rng=np.random.default_rng(1515)
    mu=a["x"].mean(0);sd=np.maximum(a["x"].std(0),.025);x=torch.from_numpy(((a["x"]-mu)/sd).astype(np.float32));y=torch.from_numpy(a["action"].astype(np.int64))
    n=Net(x.shape[1]);op=torch.optim.AdamW(n.parameters(),lr=.0015,weight_decay=.0001);curve=[]
    for i in range(1200):
        ix=rng.integers(len(x),size=64);loss=torch.nn.functional.cross_entropy(n(x[ix]),y[ix]);op.zero_grad();loss.backward();op.step()
        if i%100==0 or i==1199:curve.append([i+1,float(loss.detach())])
    return {"mu":mu,"sd":sd,**{k:v.detach().numpy().copy() for k,v in n.state_dict().items()}},curve
def predictor(w):
    n=Net(len(w["mu"]));n.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in n.state_dict()});n.eval()
    def fn(x):
        with torch.no_grad():return int(n(torch.from_numpy(((x-w["mu"])/w["sd"]).astype(np.float32))[None]).argmax())
    return fn

def worker(task):
    cache,ref,seed,arm,w=task;torch.set_num_threads(1)
    with (cache/".v13_gap_build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=FootProbe(cache,"fixed" if seed%2==0 else "irregular",ref);e.reset(seed=seed);fcntl.flock(lock,fcntl.LOCK_UN)
    e.substeps=0;e.max_edge=0.;e.peak_force=0.;origin=e.data.qpos[:2].copy();pstatus,ptrace,pcmd=v14.prefix(e)
    handoff=v14.support(e);prefix_steps=e.substeps;prefix_edge=e.max_edge;prefix_force=e.peak_force
    labels=[];rows=[];diags=[];choices=[];branch=0;passed=False;stable=0;status="FIRST_"+pstatus;strip_cleared=False
    # actual transverse third strip xmax including terrain rotation.
    i=int(e.terrain_ids[2]);R=e.data.geom_xmat[i].reshape(3,3);strip_xmax=float(e.data.geom_xpos[i,0]+np.abs(R[0])@e.model.geom_size[i])
    pred=predictor(w) if arm=="student" else None
    if pstatus=="SUCCESS":
        e.active=True;status="SECOND_TIMEOUT"
        for window in range(MAX):
            if e.data.qpos[0]>=v14.TARGET2:passed=True
            if passed:k=0
            elif arm=="teacher":
                x=e.feature(e.foot_info());k,s,c,q=branch_teacher(e);branch+=c;labels.append((x,k,s,q))
            elif arm=="student":k=pred(e.feature(e.foot_info()))
            elif arm=="heuristic":k=2
            else:k=0
            choices.append(int(k))
            for _ in range(H):
                if e.data.qpos[0]>=v14.TARGET2:passed=True
                st,row,dg=step(e,k,passed);rows.append(row);diags.append(dg)
                lo,_=e.envelope.bounds(e.data);strip_cleared|=bool(lo[0]>=strip_xmax)
                if st!="RUNNING":status="SECOND_"+st;break
                stable=stable+1 if passed and row[1]>=v14.TARGET2-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
                if stable>=15:status="SUCCESS";break
            if status!="SECOND_TIMEOUT":break
    # Diagnostically measure loaded feet, toe clearance, contact/saturation for
    # actual state in raised strip stall region only, not synthetic observations.
    dd=np.asarray(diags);near=dd[(dd[:,1]>=2.00)&(dd[:,1]<=2.22)&(dd[:,7]>.15)] if len(dd) else np.empty((0,51))
    diag={"samples":len(diags),"strip_window_controls":len(near),"strip_stalled_controls":int(np.sum(np.abs(near[:,8])<.08)) if len(near) else 0,
          "strip_mean_vx":float(np.mean(near[:,8])) if len(near) else None,
          "strip_mean_nonfoot_N":float(np.mean(near[:,10])) if len(near) else None,
          "strip_mean_loaded_feet":float(np.mean(np.sum(near[:,19::8]>5.,axis=1))) if len(near) else None,
          "strip_mean_torque_saturation":float(np.sum(near[:,15])/max(1.,np.sum(near[:,16]))) if len(near) else None,
          "nonzero_residual_controls":int(np.sum(dd[:,18]>1e-8)) if len(dd) else 0}
    r={"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","arm":arm,"initial_xy":origin.tolist(),
       "first_status":pstatus,"first_trace_sha256":digest(np.asarray(ptrace)),"first_substeps":prefix_steps,
       "first_peak_body_edge_m":prefix_edge,"first_peak_force_N":prefix_force,"handoff":handoff,
       "strip_xmax_m":strip_xmax,"strip_rear_cleared":strip_cleared,"second_passed_x":passed,
       "status":status,"success":status=="SUCCESS","final_xy":e.data.qpos[:2].tolist(),"max_x":float(max([r[1] for r in ptrace+rows] or [origin[0]])),
       "native_substeps":e.substeps,"second_native_substeps":e.substeps-prefix_steps,"branch_substeps":branch,
       "peak_body_edge_m":e.max_edge,"peak_obstacle_force_N":e.peak_force,
       "second_trace_sha256":digest(np.asarray(rows)),"diagnostic_sha256":digest(dd),"diagnostics":diag,
       "choices":choices,"second_trace":rows,"foot_samples":diags}
    return r,labels

def metrics(rows):
    q=v14.stats(rows)
    for part,r in (("all",rows),("fixed",[x for x in rows if x["terrain"]=="fixed"]),("irregular",[x for x in rows if x["terrain"]=="irregular"]),("conditional",[x for x in rows if x["first_status"]=="SUCCESS"])):
        if q[part] is None:continue
        q[part]["strip_rear_clear"]=sum(x["strip_rear_cleared"] for x in r)
        q[part]["strip_window_controls"]=sum(x["diagnostics"]["strip_window_controls"] for x in r)
        q[part]["strip_stalled_controls"]=sum(x["diagnostics"]["strip_stalled_controls"] for x in r)
        q[part]["nonzero_residual_controls"]=sum(x["diagnostics"]["nonzero_residual_controls"] for x in r)
    return q
def run(cache,ref,out,workers):
    cache=ensure_assets(cache);ref=fetch_reference(ref);out.mkdir(parents=True,exist_ok=False)
    report={"scope":"native original first-gap and supported second-strip continuation, fixed v14 higher-level command, actual 4-leg bounded DLS residual, native branch teacher train only; ideal map/pose, no full rescue claim","seeds":SEEDS,"modes":MODES,"window_controls":H}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def evaluate(split,arm,w=None):
            results=list(pool.map(worker,[(cache,ref,s,arm,w) for s in SEEDS[split]]))
            rows=[r for r,l in results];q=metrics(rows);print(split,arm,q["all"],q["conditional"],flush=True)
            # compact JSON and independent gzip receipts per arm; main numeric
            # metrics remain exact. No external raw policy weights are included.
            (out/f"{split}_{arm}.json.gz").write_bytes(gzip.compress((json.dumps(rows,separators=(",",":"))+"\n").encode(),mtime=0))
            return q,results
        q,rs=evaluate("train","teacher")
        records=[(r["seed"],i,x,k,s,h) for r,ll in rs for i,(x,k,s,h) in enumerate(ll)]
        a={k:np.asarray([r[j] for r in records]) for j,k in enumerate(("seed","window","x","action","scores","qualities"))}
        if len(records)<24:raise RuntimeError("insufficient actual native labels")
        np.savez_compressed(out/"train.npz",**a);w,curve=fit(a);np.savez_compressed(out/"student.npz",**w)
        report["train"]={"summary":q,"labels":len(records),"class_counts":np.bincount(a["action"],minlength=len(MODES)).tolist(),
           "updates":1200,"loss_curve":curve,"branch_substeps":sum(r["branch_substeps"] for r,l in rs),
           "live_substeps":sum(r["native_substeps"] for r,l in rs),"array_hashes":{k:digest(v) for k,v in a.items()}}
        (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        for split in ("validation","test"):
            entries={};base=None
            for arm in ("baseline","heuristic","student"):
                q,res=evaluate(split,arm,w);rows=[r for r,l in res]
                if base is None:base=rows
                else:assert v14.matched(base,rows)
                entries[arm]=q
            report[split]=entries;report[split+"_gate"]=v14.gate(entries["student"],entries["baseline"])
            (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    report["student_gate"]=bool(report["validation_gate"] and report["test_gate"]);report["route_promotion"]=False
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=3);a=p.parse_args();run(a.cache,a.reference_cache,a.output,a.workers)
