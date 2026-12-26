# SPDX-License-Identifier: Apache-2.0
"""MimicNow-inspired native reference sequence with geometric reliable-region projection.
Self-generated Go2 data only; not the paper's reproduced learned method.
"""
import argparse,json,lzma,os,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,LEGS,DECIMATION,STEP,scene_xml,make_model
from training_public import terrain_cartesian_step_v19 as v19
from training_public.terrain_dynamic_fall_v07 import Rig,digest
from training_public.terrain_envelope_v10 import Envelope
from training_public.terrain_obstacle_route_v09 import BOXES
from training_public.terrain_second_gap_v13 import min_ground_dist
C={"seed":220981,"steps":6,"order":[0,3,1,2],"profile":1,"guard_m":.015,"triangle_bary_min":.08,"terrain_spread_m":.045,"terrain_rise_m":.11,"max_shift_m":.105,"force_cap_N":10000.,"workers":3,"settle_between":12,
"train":{"flat":list(range(220700,220704)),"pad":list(range(220710,220714)),"wide":list(range(220720,220724)),"narrow":list(range(220730,220734))},
"test":{"flat":list(range(220940,220944)),"pad":list(range(220950,220954)),"wide":list(range(220960,220964)),"narrow":list(range(220970,220974))}}
PHASES=("SHIFT","LIFT","REACH","LOWER","RECONTACT","HOLD")
def interval(m,d,bounds,guard=C["guard_m"]):
    lo,hi=Envelope(m).bounds(d)
    return np.array([bounds[0]+guard-lo[1],bounds[1]-guard-hi[1]]),lo,hi
def project_com(triangle,desired,current,shift_interval,limit):
    # Deterministic finite-grid inner triangle (all barycentric >= .08).
    w=[]
    for a in np.linspace(.08,.84,39):
        for b in np.linspace(.08,.84,39):
            c=1-a-b
            if c>=.08-1e-12:w.append((a,b,c))
    pts=np.asarray(w)@np.asarray(triangle);delta=pts-np.asarray(current)
    valid=(delta[:,1]>=shift_interval[0])&(delta[:,1]<=shift_interval[1])&(np.linalg.norm(delta,axis=1)<=limit)
    if not np.any(valid):return None
    p=pts[valid];return p[np.argmin(np.sum((p-desired)**2,axis=1))]
def terrain_margin(ground,xy,r=.020):
    heights=[ground(np.asarray(xy)+u) for u in ([0.,0.],[r,0.],[-r,0.],[0.,r],[0.,-r])]
    return float(max(heights)-min(heights))
class ProjectedStep(v19.CartesianStep):
    """Live compatible v19 absolute target API, geometric admission and projection."""
    def __init__(self,m,d,qa,va,foot_ids,ground=None,bounds=(-2.5,2.5)):
        super().__init__(m,d,qa,va,foot_ids,ground);self.bounds=tuple(bounds);self.envelope=Envelope(m);self.reject_reason=None;self.projection=None
    @classmethod
    def from_env(cls,e,bounds=(-.8,-.22)):
        return cls(e.model,e.data,e.qa,e.va,e.foot_ids,e.ground,bounds)
    def start(self,leg,profile=1):
        self.reject_reason=None
        if not super().start(leg,profile):self.reject_reason="NO_MEASURED_SUPPORT";return False
        if self.m is None:return False
        p=self.p;lo,hi=self.envelope.bounds(self.d);inter=np.array([self.bounds[0]+C["guard_m"]-lo[1],self.bounds[1]-C["guard_m"]-hi[1]])
        if inter[0]>0 or inter[1]<0:
            self.reject_reason="START_OUTSIDE_RELIABLE_MARGIN";self.active=False;return False
        target_com=self.com+self.shift;triangle=np.delete(self.anchors[:,:2],self.leg,axis=0)
        projected=project_com(triangle,target_com,self.com,inter,C["max_shift_m"])
        if projected is None:
            self.reject_reason="EMPTY_SUPPORT_REGION";self.active=False;return False
        shift=projected-self.com;self.shift=shift;self.root_goal[:2]=self.root[:2]+shift
        self.return_goal[1]=self.root[1]+np.clip(self.return_goal[1]-self.root[1],*inter)
        # Landing footprint and local terrain spread, known native ground ray.
        radius=float(self.m.geom_size[self.foot_ids[self.leg],0])
        if not self.bounds[0]+radius+C["guard_m"]<=self.destination[1]<=self.bounds[1]-radius-C["guard_m"]:
            self.reject_reason="LANDING_OUTSIDE_RELIABLE_MARGIN";self.active=False;return False
        spread=terrain_margin(self.ground,self.destination[:2]);rise=abs(self.ground(self.destination[:2])-self.ground(self.initial[:2]))
        if spread>C["terrain_spread_m"] or rise>C["terrain_rise_m"]:
            self.reject_reason="LANDING_TERRAIN_UNRELIABLE";self.active=False;return False
        self.projection={"shift_interval_m":inter.tolist(),"unprojected_com":target_com.tolist(),"projected_com":projected.tolist(),"landing_spread_m":spread,"landing_rise_m":rise,"shift_change_m":float(np.linalg.norm(shift-(target_com-self.com)))}
        return True
    def targets(self):
        feet,body=super().targets();lo,hi=self.envelope.bounds(self.d)
        inter=np.array([self.bounds[0]+C["guard_m"]-lo[1],self.bounds[1]-C["guard_m"]-hi[1]])
        if inter[0]>inter[1]:self.reject_reason="EMPTY_LIVE_MARGIN";self.failed=True;self.active=False;return feet,body
        body[1]=self.d.qpos[1]+np.clip(body[1]-self.d.qpos[1],*inter)
        return feet,body
    def target(self):
        q=super().target()
        return q if self.active else self.d.qpos[self.qa].copy()
class SequenceTeacher:
    """No state resets; start_next returns a live controller or abstains."""
    def __init__(self,m,d,qa,va,feet,bounds=(-2.5,2.5),ground=None,projected=True):
        self.m,self.d,self.qa,self.va,self.feet=m,d,qa,va,feet;self.bounds=bounds;self.ground=ground;self.projected=projected;self.used=[];self.rejections=[]
    @classmethod
    def from_env(cls,e,bounds=(-.8,-.22),projected=True):return cls(e.model,e.data,e.qa,e.va,e.foot_ids,bounds,e.ground,projected)
    def start_next(self):
        if len(self.used)==4:self.used=[]
        order=[i for i in C["order"] if i not in self.used]
        for leg in (order if self.projected else order[:1]):
            ctrl=ProjectedStep(self.m,self.d,self.qa,self.va,self.feet,self.ground,self.bounds) if self.projected else v19.CartesianStep(self.m,self.d,self.qa,self.va,self.feet,self.ground)
            if ctrl.start(leg,C["profile"]):
                self.used.append(leg);return ctrl
            self.rejections.append({"leg":leg,"reason":getattr(ctrl,"reject_reason","NO_MEASURED_SUPPORT")})
        return None
def make_scene(cache,seed,scene):
    rng=np.random.default_rng(seed);bounds=(-2.5,2.5);layout={};xml=scene_xml("open");extra=""
    if scene=="pad":
        h=.026 if seed%2==0 else .040;extra=f'<geom name="v22_pad" type="box" pos=".53 0 {h/2}" size=".25 .50 {h/2}" rgba=".6 .3 .15 1" friction=".9 .01 .001"/>';layout={"height_m":h,"x_bounds":[.28,.78]}
    elif scene=="wide":
        bounds=(-.48,.48)
        extra=''.join(f'<geom name="v22_wall_{i}" type="box" pos="1 {y} .23" size="2 .05 .23" rgba=".5 .4 .3 1" friction=".9 .01 .001"/>' for i,y in enumerate((-.53,.53)));layout={"bounds":bounds}
    elif scene=="narrow":
        xml=scene_xml("rubble");extra=''.join(f'<geom name="route_tall_{i}" type="box" pos="{x} {y} {hz}" size="{hx} {hy} {hz}" rgba=".72 .32 .20 1" friction=".9 .01 .001"/>' for i,(x,y,hx,hy,hz) in enumerate(BOXES));bounds=(-.8,BOXES[1][1]-BOXES[1][3]);layout={"bounds":bounds,"actual_original_boxes":BOXES,"third_strip":True}
    path=cache/"go2"/f"v22_{scene}_{seed}_{os.getpid()}.xml";path.write_text(xml.replace("</worldbody>",extra+"</worldbody>"));m=mujoco.MjModel.from_xml_path(str(path));path.unlink()
    r=v19.init(m,seed);d=r.d
    if scene=="narrow":
        d.qpos[:3]=[1.99+rng.uniform(-.025,.025),np.mean(bounds)+rng.uniform(-.015,.015),.40];mujoco.mj_forward(m,d)
    elif scene=="wide":d.qpos[1]+=rng.choice([-1.,1.])*.15;mujoco.mj_forward(m,d)
    raised=0.
    # Initial penetration correction only before time zero.
    for _ in range(30):
        pen=min([float(c.dist) for c in d.contact[:d.ncon] if (m.geom_bodyid[c.geom1]==0)!=(m.geom_bodyid[c.geom2]==0)] or [0.])
        if pen>=-.001:break
        dz=max(.002,min(.025,-pen+.002));d.qpos[2]+=dz;raised+=dz;mujoco.mj_forward(m,d)
    layout["time_zero_xyz"]=d.qpos[:3].tolist();layout["initial_raise_m"]=raised
    return r,bounds,layout
def physical(r,target,kp,kd,bounds):
    d,m=r.d,r.m;peak=0.;nf=0.;edge=0.;margin=99.;risk="NONE";envelope=Envelope(m)
    obs={i for i in range(m.ngeom) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or "").startswith(("route_tall_","v22_wall_"))}
    n=0
    for _ in range(DECIMATION):
        tau=kp*(target-d.qpos[r.qa])-kd*d.qvel[r.va];v=d.qvel[r.va];eff=23.7;lim=30.
        tau=np.clip(tau,np.clip(-eff*(1+v/lim),-eff,0.),np.clip(eff*(1-v/lim),0.,eff))
        d.ctrl[r.ai]=np.clip(tau,m.actuator_ctrlrange[r.ai,0],m.actuator_ctrlrange[r.ai,1]);mujoco.mj_step(m,d);mujoco.mj_kinematics(m,d);n+=1
        load,normal,nonfoot,p=v19.contacts(m,d,r.feet_order);peak=max(peak,normal);nf=max(nf,nonfoot);lo,hi=envelope.bounds(d);margin=min(margin,float(min(lo[1]-bounds[0],bounds[1]-hi[1])))
        hit=False
        for i,c in enumerate(d.contact[:d.ncon]):
            if int(c.geom1) in obs or int(c.geom2) in obs:
                f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);hit|=f[0]>1.
        if normal>C["force_cap_N"] or any(w.number for w in d.warning) or not np.isfinite(np.r_[d.qpos,d.qvel,normal]).all():risk="NUMERIC_INVALID"
        elif hit:risk="OBSTACLE_CONTACT"
        elif margin<0:risk="ENVELOPE_EXIT"
        elif d.xmat[r.base,8]<.55 or d.qpos[2]<.19:risk="FALL"
        elif nonfoot>5.:risk="NONFOOT_CONTACT"
        if risk!="NONE":break
    return peak,nf,margin,risk,n
def ready(r,bounds):
    stable=0;sub=0
    for t in range(120):
        _,_,_,risk,n=physical(r,DEFAULT,45.,1.2,bounds);sub+=n
        if risk!="NONE":return risk,t+1,sub
        stable=stable+1 if v19.support_ok(r.m,r.d,r.base,r.feet_order) else 0
        if stable>=10:return "READY",t+1,sub
    return "NO_READY",120,sub
def sequence(cache,seed,scene,arm,collect=False,callback=None):
    r,bounds,layout=make_scene(cache,seed,scene);status,rt,rs=ready(r,bounds);m,d=r.m,r.d
    row={"seed":seed,"scene":scene,"arm":arm,"layout":layout,"bounds":bounds,"readiness":status,"ready_controls":rt,"ready_substeps":rs,"steps":[],"complete_steps":0,"risk":"NONE","progress_m":0.,"native_substeps":0}
    if status!="READY":row["risk"]=status if status!="NO_READY" else "NONE";return row,None
    initial=r.capture();row["onset_sha256"]=digest(initial);row["onset_state"]=initial.tolist();origin=d.qpos[:3].copy()
    teacher=SequenceTeacher(m,d,r.qa,r.va,r.feet_order,bounds,projected=arm=="projected");allstate=[];alltargets=[];allcontact=[];allphase=[];allmargin=[];allobs=[];allstep=[];allnext=[];allgains=[];rows=[];peak=0.;nonfoot=0.;margin=99.;sub=0;stop="BUDGET"
    def act(target,kp,kd,ctrl,step_id,phase):
        nonlocal peak,nonfoot,margin,sub
        pre=r.capture();load,_,_,_=v19.contacts(m,d,r.feet_order);lo,hi=Envelope(m).bounds(d)
        if collect:
            allstate.append(pre);alltargets.append(np.asarray(target,np.float32));allcontact.append(load.astype(np.float32));allphase.append(PHASES.index(phase));allmargin.append([lo[1]-bounds[0],bounds[1]-hi[1]]);allobs.append(v19.feat(m,d,r.base,r.feet_order,ctrl.leg if ctrl else 0));allstep.append(step_id);allgains.append([kp,kd])
        f,nf,mm,risk,n=physical(r,target,kp,kd,bounds);sub+=n;peak=max(peak,f);nonfoot=max(nonfoot,nf);margin=min(margin,mm)
        if collect:allnext.append(r.capture())
        if callback:callback(r,ctrl,step_id,phase)
        rows.append([float(d.time),*d.qpos[:3].tolist(),phase,step_id,mm,*v19.contacts(m,d,r.feet_order)[0].tolist()])
        return risk
    for k in range(C["steps"]):
        ctrl=teacher.start_next()
        if ctrl is None:stop="ADMISSION_REJECT";break
        step_start=d.qpos[:3].copy();ss=sub;step_risk="NONE"
        while ctrl.active:
            target=ctrl.target()
            if not ctrl.active:break
            step_risk=act(target,ctrl.kp,ctrl.kd,ctrl,k,ctrl.phase)
            ctrl.observe()
            if step_risk!="NONE":break
        ok=bool(ctrl.done and ctrl.min_other_after_unload>=2 and step_risk=="NONE")
        row["steps"].append({"leg":LEGS[ctrl.leg],"profile":C["profile"],"success":ok,"unloaded":ctrl.unloaded,"reached":ctrl.reached,"dwell":ctrl.dwell,"min_other_after_unload":ctrl.min_other_after_unload,"max_forward_m":ctrl.max_forward,"max_lift_m":ctrl.max_lift,"body_progress_m":float(d.qpos[0]-step_start[0]),"risk":step_risk,"projection":getattr(ctrl,"projection",None),"reject_reason":getattr(ctrl,"reject_reason",None),"substeps":sub-ss})
        if not ok:stop=step_risk if step_risk!="NONE" else "STEP_FAILED";row["risk"]=step_risk;break
        row["complete_steps"]+=1
        # Native hold on last physical joint target; no pose reset/reinitialization.
        hold=target.copy()
        for _ in range(C["settle_between"]):
            step_risk=act(hold,ctrl.kp,ctrl.kd,ctrl,k,"HOLD")
            if step_risk!="NONE":break
        if step_risk!="NONE":row["risk"]=step_risk;stop=step_risk;break
    row.update({"stop":stop,"progress_m":float(d.qpos[0]-origin[0]),"end_xyz":d.qpos[:3].tolist(),"peak_normal_N":peak,"peak_nonfoot_N":nonfoot,"min_corridor_margin_m":margin,"native_substeps":sub,"rejections":teacher.rejections,"success_4":row["complete_steps"]>=4 and row["risk"]=="NONE","success_6":row["complete_steps"]==C["steps"] and row["risk"]=="NONE","trace_sha256":digest(np.asarray(rows,dtype=str)),"trace":rows})
    data=None
    if collect and allstate:
        data={"state":np.asarray(allstate,np.float64),"next_state":np.asarray(allnext,np.float64),"target":np.asarray(alltargets,np.float32),"contact_load":np.asarray(allcontact,np.float32),"phase":np.asarray(allphase,np.int8),"margin":np.asarray(allmargin,np.float32),"feature":np.asarray(allobs,np.float32),"step":np.asarray(allstep,np.int16),"gains":np.asarray(allgains,np.float32)}
    return row,data
def worker(t):
    cache,seed,scene,arm,split,out=t
    row,data=sequence(cache,seed,scene,arm,split=="train" and arm=="projected")
    # Cap every shard below 900KiB by per-episode time slices.
    if data is not None:
        data_dir=out/"reference";data_dir.mkdir(exist_ok=True);files=[]
        assert np.array_equal(data["state"][1:],data["next_state"][:-1]),"noncontinuous native data"
        for start in range(0,len(data["state"]),300):
            p=data_dir/f"{scene}_{seed}_{arm}_{start:04}.npz";end=min(start+300,len(data["state"]));np.savez_compressed(p,state_chain=np.concatenate([data["state"][start:end],data["next_state"][end-1:end]]),**{k:v[start:end] for k,v in data.items() if k not in ("state","next_state")});files.append({"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"count":end-start,"bytes":p.stat().st_size})
        row["dataset"]=files
    return row
def metrics(rows):
    return {"attempted":len(rows),"ready":sum(r["readiness"]=="READY" for r in rows),"success_4":sum(r.get("success_4",False) for r in rows),"success_6":sum(r.get("success_6",False) for r in rows),"completed_steps":sum(r["complete_steps"] for r in rows),"risk":sum(r["risk"]!="NONE" for r in rows),"mean_progress_m":float(np.mean([r["progress_m"] for r in rows])),"status":{k:sum(r.get("stop",r["readiness"])==k for r in rows) for k in sorted({r.get("stop",r["readiness"]) for r in rows})}}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,default=ROOT/".asset_cache");ap.add_argument("--output",type=Path,required=True);ap.add_argument("--mode",choices=("probe","train","test"),default="train");a=ap.parse_args();cache=ensure_assets(a.cache)
    if a.mode=="probe":
        for arm in ("v19","projected"):
            row,_=sequence(cache,C["train"]["flat"][0],"flat",arm);print({k:v for k,v in row.items() if k not in ("trace","onset_state")},flush=True)
        return
    split=a.mode;a.output.mkdir(parents=True,exist_ok=True)
    for scene,seeds in C[split].items():
        tasks=[(cache,s,scene,arm,split,a.output) for s in seeds for arm in ("v19","projected")]
        rows=[]
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for r in pool.map(worker,tasks):
                rows.append(r);print(split,scene,r["seed"],r["arm"],r["readiness"],r["complete_steps"],r.get("stop"),flush=True)
        report={"config":C,"scene":scene,"split":split,"phases":PHASES,"trials":rows,"arms":{k:metrics([r for r in rows if r["arm"]==k]) for k in ("v19","projected")}}
        (a.output/f"{split}_{scene}.json.xz").write_bytes(lzma.compress(json.dumps(report).encode()));print(report["arms"],flush=True)
if __name__=="__main__":main()
