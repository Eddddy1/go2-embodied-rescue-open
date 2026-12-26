# SPDX-License-Identifier: Apache-2.0
"""Direct native stance-space single-leg step; no root assignment during actuation."""
import argparse,gzip,json,os,lzma,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco,torch
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,LEGS,DECIMATION,STEP,scene_xml,make_model
from training_public.terrain_dynamic_fall_v07 import Rig,digest
C={"seed":190981,"train":list(range(190700,190716)),"validation":list(range(190940,190948)),"test_flat":list(range(190960,190972)),"test_pad":list(range(191060,191072)),"workers":3,"contact_force_cap_N":10000.,"ready_controls":120,"ready_dwell":10}
P=[dict(shift=.85,max_shift=.085,stride=.10,lift=.07,shift_n=40,lift_n=25,reach_n=30,lower_n=30,dwell_n=45,kp=45.,kd=1.2),dict(shift=1.,max_shift=.095,stride=.12,lift=.09,shift_n=50,lift_n=30,reach_n=35,lower_n=35,dwell_n=50,kp=50.,kd=1.4),dict(shift=.65,max_shift=.070,stride=.09,lift=.065,shift_n=40,lift_n=25,reach_n=25,lower_n=30,dwell_n=50,kp=55.,kd=1.5),dict(shift=1.,max_shift=.095,stride=.10,lift=.085,shift_n=55,lift_n=30,reach_n=30,lower_n=40,dwell_n=55,kp=60.,kd=1.8)]
DIM=23
def contacts(m,d,foot_ids):
    loads=np.zeros(4);normal=nonfoot=0.;pair=None;peak=0.;index={int(g):i for i,g in enumerate(foot_ids)}
    for j,c in enumerate(d.contact[:d.ncon]):
        a,b=int(c.geom1),int(c.geom2)
        if (m.geom_bodyid[a]==0)==(m.geom_bodyid[b]==0):continue
        robot=b if m.geom_bodyid[a]==0 else a
        f=np.zeros(6);mujoco.mj_contactForce(m,d,j,f);z=max(0.,float(f[0]));normal+=z
        if robot in index:loads[index[robot]]+=z
        else:nonfoot+=z
        if z>peak:peak=z;pair=(a,b,float(c.dist),z)
    return loads,normal,nonfoot,pair
def heading(d,base):
    R=d.xmat[base].reshape(3,3);psi=np.arctan2(R[1,0],R[0,0]);co,si=np.cos(psi),np.sin(psi)
    return np.array([[co,-si,0],[si,co,0],[0,0,1.]])
def geom_ground(m,d,xy):
    p=np.r_[xy,2.];hit=np.array([-1],np.int32);groups=np.array([1,0,0,0,0,1],np.uint8)
    dist=mujoco.mj_ray(m,d,p,np.array([0.,0.,-1.]),groups,True,-1,hit)
    return 2.-dist if dist>=0 else 0.
def feat(m,d,base,foot_ids,leg):
    load,_,_,_=contacts(m,d,foot_ids);R=heading(d,base);feet=(d.geom_xpos[foot_ids]-d.qpos[:3])@R
    return np.r_[feet.ravel()/.3,load/60.,d.qpos[2]/.35,d.xmat[base,2],d.xmat[base,5],np.eye(4)[leg]].astype(np.float32)
def support_ok(m,d,base,foot_ids):
    loads,*_=contacts(m,d,foot_ids)
    return bool(np.all(loads>5.) and np.linalg.norm(d.qvel[:3])<.12 and np.linalg.norm(d.qvel[3:6])<.35 and d.xmat[base,8]>.94)
def smooth(x):x=np.clip(x,0.,1.);return x*x*(3.-2.*x)
class CartesianStep:
    """Absolute joint targets, caller owns physics. target then actuate then observe once/20ms."""
    def __init__(self,m,d,qa,va,foot_ids,ground=None):
        self.m,self.d=m,d;self.qa=np.asarray(qa);self.va=np.asarray(va);self.foot_ids=np.asarray(foot_ids);self.base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base");self.ground=ground or (lambda xy:geom_ground(m,d,xy))
        js=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,f"{leg}_{part}_joint") for leg in LEGS for part in ("hip","thigh","calf")]);self.lo,self.hi=m.jnt_range[js].T
        self.active=False;self.done=False;self.failed=False;self.phase="IDLE"
    @classmethod
    def from_env(cls,e):return cls(e.model,e.data,e.qa,e.va,e.foot_ids,e.ground)
    def start(self,leg,profile):
        if not support_ok(self.m,self.d,self.base,self.foot_ids):return False
        self.leg=int(leg);self.p=P[int(profile)] if isinstance(profile,(int,np.integer)) else dict(profile);p=self.p;self.kp=p["kp"];self.kd=p["kd"]
        self.R=heading(self.d,self.base);self.anchors=self.d.geom_xpos[self.foot_ids].copy();self.initial=self.anchors[self.leg].copy();self.root=self.d.qpos[:3].copy();self.com=self.d.subtree_com[self.base,:2].copy()
        centroid=np.delete(self.anchors[:,:2],self.leg,axis=0).mean(0);shift=(centroid-self.com)*p["shift"];norm=np.linalg.norm(shift)
        if norm>p["max_shift"]:shift*=p["max_shift"]/norm
        self.shift=shift;self.root_goal=self.root.copy();self.root_goal[:2]+=shift;self.root_goal[2]+=.012
        self.destination=self.initial.copy();self.destination[:2]+=self.R[:2,0]*p["stride"]
        radius=self.m.geom_size[self.foot_ids[self.leg],0];self.destination[2]=self.ground(self.destination[:2])+(self.initial[2]-self.ground(self.initial[:2]))
        highest=max(self.ground(self.initial[:2]+u*(self.destination[:2]-self.initial[:2])) for u in np.linspace(0,1,7))
        self.peak=min(self.initial[2]+.14,max(self.initial[2]+p["lift"],highest+radius+.035));self.return_goal=self.root.copy();self.return_goal[:2]+=.025*self.R[:2,0];self.return_goal[2]+=.012
        self.frames=sum(p[k] for k in ("shift_n","lift_n","reach_n","lower_n","dwell_n"));self.tick=0;self.active=True;self.done=False;self.failed=False;self.unload_streak=0;self.unloaded=False;self.reached=False;self.dwell=0;self.max_lift=0.;self.max_forward=0.;self.min_other_after_unload=3;self.three_support=0;self.support_samples=0;self.min_other_all=3;self.com_shift_max=0.;self.trace=[];self.phase="SHIFT"
        return True
    def targets(self):
        p=self.p;t=self.tick+1;a=self.initial.copy();body=self.root_goal.copy();feet=self.anchors.copy()
        if t<=p["shift_n"]:
            self.phase="SHIFT";body=self.root+(self.root_goal-self.root)*smooth(t/p["shift_n"])
        else:
            t-=p["shift_n"]
            if t<=p["lift_n"]:self.phase="LIFT";a[2]+=(self.peak-a[2])*smooth(t/p["lift_n"])
            else:
                t-=p["lift_n"]
                if t<=p["reach_n"]:self.phase="REACH";a[:2]+=(self.destination[:2]-a[:2])*smooth(t/p["reach_n"]);a[2]=self.peak
                else:
                    t-=p["reach_n"]
                    if t<=p["lower_n"]:
                        self.phase="LOWER";a=self.destination.copy();a[2]+=(self.peak-a[2])*(1-smooth(t/p["lower_n"]));body=self.root_goal+(self.return_goal-self.root_goal)*smooth(max(0.,(t/p["lower_n"]-.70)/.30))*.35
                    else:
                        self.phase="RECONTACT";a=self.destination.copy();frac=.35+.65*smooth((t-p["lower_n"])/max(1,p["dwell_n"]*.6));body=self.root_goal+(self.return_goal-self.root_goal)*frac
        feet[self.leg]=a;return feet,body
    def target(self):
        if not self.active:return self.d.qpos[self.qa].copy()
        d,m=self.d,self.m;feet,body=self.targets();Ractual=d.xmat[self.base].reshape(3,3);out=d.qpos[self.qa].copy()
        for i,gid in enumerate(self.foot_ids):
            ix=slice(3*i,3*i+3);goal=(Ractual.T@(feet[i]-d.qpos[:3]) if i==self.leg and self.phase in ("LIFT","REACH","LOWER") else self.R.T@(feet[i]-body));current=Ractual.T@(d.geom_xpos[gid]-d.qpos[:3]);err=np.clip(goal-current,-.15,.15)
            J=np.zeros((3,m.nv));mujoco.mj_jacGeom(m,d,J,None,int(gid));J=Ractual.T@J[:,self.va[ix]]
            dq=J.T@np.linalg.solve(J@J.T+.018**2*np.eye(3),err);out[ix]+=np.clip(dq,-.30,.30)
            # Actuator-only stance preload via Jacobian transpose; encode
            # as bounded PD target offset, so caller still applies absolute q.
            if i!=self.leg or self.phase in ("SHIFT","RECONTACT"):
                force=38. if self.phase in ("SHIFT","RECONTACT") else 48.
                out[ix]+=np.clip((J.T@(Ractual.T@np.array([0.,0.,-force])))/self.kp,-.18,.18)
        return np.clip(out,self.lo,self.hi)
    def observe(self):
        if not self.active:return
        d=self.d;loads,_,_,_=contacts(self.m,d,self.foot_ids);pos=d.geom_xpos[self.foot_ids[self.leg]];forward=float((pos[:2]-self.initial[:2])@self.R[:2,0]);lift=float(pos[2]-self.initial[2]);other=int(np.sum(np.delete(loads,self.leg)>5.))
        self.max_lift=max(self.max_lift,lift);self.max_forward=max(self.max_forward,forward);self.min_other_all=min(self.min_other_all,other);self.com_shift_max=max(self.com_shift_max,float(np.linalg.norm(d.subtree_com[self.base,:2]-self.com)))
        self.unload_streak=self.unload_streak+1 if loads[self.leg]<3. and lift>=.025 else 0
        if self.unload_streak>=5:self.unloaded=True
        if self.unloaded:
            self.min_other_after_unload=min(self.min_other_after_unload,other);self.three_support+=other==3;self.support_samples+=1
            if forward>=.055:self.reached=True
        good=bool(self.reached and forward>=.055 and loads[self.leg]>5. and other==3 and d.xmat[self.base,8]>.92 and np.linalg.norm(d.qvel[:3])<.12)
        self.dwell=self.dwell+1 if good else 0
        self.trace.append([self.tick+1,self.phase,*d.qpos[:3].tolist(),*pos.tolist(),*loads.tolist(),forward,lift,other,self.dwell,float(d.xmat[self.base,8])]);self.tick+=1
        if self.dwell>=10 and self.phase=="RECONTACT":self.done=True;self.active=False
        elif self.tick>=self.frames:self.failed=True;self.active=False
def pad_model(cache,seed,leg,m0,s0):
    r=Rig(m0);r.restore(s0);R=heading(r.d,r.base);g=mujoco.mj_name2id(m0,mujoco.mjtObj.mjOBJ_GEOM,LEGS[leg]);p=r.d.geom_xpos[g].copy();p[:2]+=R[:2,0]*.105;h=.026 if seed%2==0 else .040;psi=np.arctan2(R[1,0],R[0,0])
    xml=scene_xml("open").replace("</worldbody>",f'<geom name="v19_pad" type="box" pos="{p[0]} {p[1]} {h/2}" size=".045 .060 {h/2}" euler="0 0 {psi*180/np.pi}" rgba=".6 .3 .15 1" friction=".9 .01 .001"/></worldbody>')
    path=cache/"go2"/f"v19_pad_{seed}_{os.getpid()}.xml";path.write_text(xml);m=mujoco.MjModel.from_xml_path(str(path));path.unlink();return m,{"height_m":h,"xy":p[:2].tolist(),"halfsize_xy":[.045,.060]}
def physical(r,target,kp,kd):
    d,m=r.d,r.m;peak=0.;nonfoot=0.;pair=None;invalid=False
    for _ in range(DECIMATION):
        tau=kp*(target-d.qpos[r.qa])-kd*d.qvel[r.va];v=d.qvel[r.va];eff=23.7;lim=30.
        tau=np.clip(tau,np.clip(-eff*(1+v/lim),-eff,0.),np.clip(eff*(1-v/lim),0.,eff))
        d.ctrl[r.ai]=np.clip(tau,m.actuator_ctrlrange[r.ai,0],m.actuator_ctrlrange[r.ai,1]);mujoco.mj_step(m,d);mujoco.mj_kinematics(m,d)
        _,normal,nf,p=contacts(m,d,r.feet_order);nonfoot=max(nonfoot,nf)
        if normal>peak:peak=normal;pair=p
        if normal>C["contact_force_cap_N"] or not np.isfinite(np.r_[d.qpos,d.qvel,normal]).all() or any(w.number for w in d.warning):invalid=True
    return peak,nonfoot,pair,invalid
def init(m,seed):
    r=Rig(m);r.feet_order=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n) for n in LEGS]);d=r.d;rng=np.random.default_rng(seed)
    d.qpos[:3]=[rng.uniform(-.025,.025),rng.uniform(-.025,.025),.34];psi=rng.uniform(-.05,.05);d.qpos[3:7]=[np.cos(psi/2),0,0,np.sin(psi/2)];d.qpos[r.qa]=DEFAULT+rng.uniform(-.015,.015,12);mujoco.mj_forward(m,d);return r
def ready(r):
    n=0;peak=0.;status="NO_READY"
    for t in range(C["ready_controls"]):
        f,nf,p,invalid=physical(r,DEFAULT,45.,1.2);peak=max(peak,f)
        if invalid:status="NUMERIC_INVALID";break
        if r.d.xmat[r.base,8]<.55 or r.d.qpos[2]<.19:status="FALL";break
        n=n+1 if support_ok(r.m,r.d,r.base,r.feet_order) else 0
        if n>=C["ready_dwell"]:status="READY";break
    return status,t+1,peak
def rollout(m,state,leg,profile,arm="candidate",callback=None):
    r=Rig(m);r.feet_order=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n) for n in LEGS]);r.restore(state);ctrl=CartesianStep(m,r.d,r.qa,r.va,r.feet_order);assert ctrl.start(leg,profile)
    peak=nf=0.;risk="NONE";pair=None;initial_q=r.d.qpos[r.qa].copy();origin=r.d.qpos[:3].copy()
    for tick in range(ctrl.frames):
        target=ctrl.target() if arm!="frozen" else initial_q
        if arm=="frozen":ctrl.targets()
        f,n,p,invalid=physical(r,target,ctrl.kp,ctrl.kd);nf=max(nf,n)
        if f>peak:peak=f;pair=p
        ctrl.observe()
        if callback:callback(r,ctrl)
        if invalid:risk="NUMERIC_INVALID";break
        if r.d.xmat[r.base,8]<.55 or r.d.qpos[2]<.19:risk="FALL";break
        if np.linalg.norm(r.d.qpos[:2]-origin[:2])>.40:risk="BODY_EXCURSION";break
        if ctrl.done or ctrl.failed:break
    loads,*_=contacts(m,r.d,r.feet_order);foot=r.d.geom_xpos[r.feet_order[leg]];pad=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,"v19_pad");on_pad=False
    if pad>=0:
        for i,c in enumerate(r.d.contact[:r.d.ncon]):
            if set([int(c.geom1),int(c.geom2)])=={int(r.feet_order[leg]),pad}:
                ff=np.zeros(6);mujoco.mj_contactForce(m,r.d,i,ff);on_pad|=ff[0]>5
    success=bool(ctrl.done and ctrl.min_other_after_unload>=2 and risk=="NONE" and nf<5.)
    return {"success":success,"risk":risk,"profile":profile,"mode":arm,"controls":tick+1,"native_substeps":(tick+1)*DECIMATION,"unloaded":ctrl.unloaded,"reached":ctrl.reached,"dwell":ctrl.dwell,"max_lift_m":ctrl.max_lift,"max_forward_m":ctrl.max_forward,"final_forward_m":float((foot[:2]-ctrl.initial[:2])@ctrl.R[:2,0]),"min_other_all":ctrl.min_other_all,"min_other_after_unload":ctrl.min_other_after_unload,"three_support_fraction":ctrl.three_support/max(1,ctrl.support_samples),"max_com_shift_m":ctrl.com_shift_max,"peak_normal_N":peak,"nonfoot_peak_N":nf,"peak_contact":pair,"final_loads_N":loads.tolist(),"final_foot_xyz":foot.tolist(),"desired_destination_xyz":ctrl.destination.tolist(),"on_pad":bool(on_pad),"final_body_xyz":r.d.qpos[:3].tolist(),"trace_sha256":digest(np.asarray(ctrl.trace,dtype=str)),"trace":ctrl.trace}
def make_case(cache,seed,pad):
    leg=seed%4;m=make_model("open",cache);r=init(m,seed);initial=r.capture();layout=None
    if pad:m,layout=pad_model(cache,seed,leg,m,initial);r=init(m,seed)
    status,n,peak=ready(r);return m,r,leg,status,n,peak,layout
def worker(task):
    cache,seed,split,weight=task;torch.set_num_threads(1);m,r,leg,status,n,peak,layout=make_case(cache,seed,split=="test_pad")
    row={"seed":seed,"leg":LEGS[leg],"leg_index":leg,"scene":"pad" if layout else "flat","layout":layout,"readiness":status,"ready_steps":n,"ready_peak_normal_N":peak,"branches":[]}
    if status!="READY":return row
    s=r.capture();x=feat(m,r.d,r.base,r.feet_order,leg);row.update({"state":s.tolist(),"state_sha256":digest(s),"feature":x.tolist()})
    if split=="train":profiles=list(range(len(P)));arms=["candidate"]*len(P)
    else:profiles=[0,0,load(weight)(x)];arms=["frozen","heuristic","learned"]
    qs=[rollout(m,s,leg,i,a) for i,a in zip(profiles,arms)];row["branches"]=qs
    if split=="train":row["label"]=max(range(len(P)),key=lambda i:(qs[i]["risk"]=="NONE",qs[i]["success"],qs[i]["unloaded"],qs[i]["reached"],qs[i]["dwell"],qs[i]["final_forward_m"],-qs[i]["nonfoot_peak_N"]))
    return row
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer("mean",torch.zeros(DIM));self.register_buffer("std",torch.ones(DIM));self.net=nn.Sequential(nn.Linear(DIM,32),nn.Tanh(),nn.Linear(32,len(P)))
    def forward(self,x):return self.net((x-self.mean)/self.std)
def load(path):
    net=Net();sd=net.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(sd):raise ValueError("schema")
        for k,v in sd.items():
            a=z[k]
            if a.shape!=tuple(v.shape) or a.dtype!=np.float32 or not np.isfinite(a).all() or (k=="std" and np.any(a<=0)):raise ValueError(k)
            sd[k]=torch.tensor(a)
    net.load_state_dict(sd);net.eval()
    def f(x):
        with torch.no_grad():return int(net(torch.from_numpy(x)[None]).argmax())
    return f
def summary(rows,arm):
    qs=[r["branches"][arm] for r in rows if r["branches"]];return {"attempted":len(rows),"ready":len(qs),"success":sum(q["success"] for q in qs),"pad_success":sum(q["success"] and q["on_pad"] for q in qs),"unloaded":sum(q["unloaded"] for q in qs),"reached":sum(q["reached"] for q in qs),"dwell":sum(q["dwell"]>=10 for q in qs),"risk":sum(q["risk"]!="NONE" for q in qs),"mean_forward_m":float(np.mean([q["final_forward_m"] for q in qs])) if qs else None,"mean_lift_m":float(np.mean([q["max_lift_m"] for q in qs])) if qs else None}
def read_training(index_path):
    """Losslessly reconstruct full original training JSON from verified shards."""
    index=json.loads(index_path.read_text());rows=[]
    for item in index["shards"]:
        raw=(index_path.parent/item["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=item["sha256"]:raise ValueError("shard checksum")
        chunk=json.loads(lzma.decompress(raw))
        if len(chunk)!=item["n"]:raise ValueError("shard count")
        rows+=chunk
    result={k:rows if k=="trials" else index["metadata"][k] for k in index["key_order"]}
    raw=json.dumps(result).encode()
    if len(raw)!=index["source_bytes"] or hashlib.sha256(raw).hexdigest()!=index["source_json_sha256"]:raise ValueError("source checksum")
    return result
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,default=ROOT/".asset_cache");ap.add_argument("--output",type=Path,required=True);ap.add_argument("--mode",choices=("probe","train","test"),default="train");a=ap.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache)
    if a.mode=="probe":
        row=worker((cache,C["train"][0],"train",None));print(json.dumps({**row,"branches":[{k:v for k,v in q.items() if k!="trace"} for q in row["branches"]]}));return
    if a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=False);tr=[]
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for r in pool.map(worker,[(cache,s,"train",None) for s in C["train"]]):
                tr.append(r);print("train",r["seed"],r["readiness"],[q["success"] for q in r["branches"]],flush=True)
        rows=[r for r in tr if r["branches"] and all(q["risk"]!="NUMERIC_INVALID" for q in r["branches"])];x=np.asarray([r["feature"] for r in rows],np.float32);y=np.asarray([r["label"] for r in rows],np.int64);assert len(y)>=4
        torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"]);net=Net();net.mean.copy_(torch.tensor(x).mean(0));net.std.copy_(torch.tensor(x).std(0).clamp_min(.025));opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005);curve=[]
        for i in range(450):
            ix=rng.integers(len(y),size=16);loss=nn.functional.cross_entropy(net(torch.tensor(x[ix])),torch.tensor(y[ix]));opt.zero_grad();loss.backward();opt.step()
            if i%25==0 or i==449:curve.append([i+1,float(loss)])
        np.savez_compressed(a.output/"model.npz",**{k:v.detach().numpy() for k,v in net.state_dict().items()});np.savez_compressed(a.output/"labels.npz",observations=x,actions=y)
        report={"config":C,"profiles":P,"trials":tr,"labels":len(y),"label_counts":np.bincount(y,minlength=len(P)).tolist(),"branch_substeps":sum(q["native_substeps"] for r in tr for q in r["branches"]),"updates":450,"curve":curve,"obs_sha256":digest(x),"actions_sha256":digest(y)}
        (a.output/"training.json.gz").write_bytes(gzip.compress(json.dumps(report).encode(),mtime=0))
    for split in (("validation",) if a.mode=="train" else ("test_flat","test_pad")):
        rows=[]
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for r in pool.map(worker,[(cache,s,split,a.output/"model.npz") for s in C[split]]):
                rows.append(r);print(split,r["seed"],r["readiness"],[q["success"] for q in r["branches"]],flush=True)
        arms={k:summary(rows,i) for i,k in enumerate(("frozen","heuristic","learned"))}
        gate=all(arms["learned"]["success"]>arms[k]["success"] and arms["learned"]["risk"]<=arms[k]["risk"] for k in ("frozen","heuristic"))
        if split=="test_pad":gate=gate and arms["learned"]["pad_success"]>0
        rep={"config":C,"profiles":P,"split":split,"trials":rows,"arms":arms,"gate":gate}
        (a.output/(split+".json.gz")).write_bytes(gzip.compress(json.dumps(rep).encode(),mtime=0));print(split,arms,gate,flush=True)
if __name__=="__main__":main()
