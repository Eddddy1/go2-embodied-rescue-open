# SPDX-License-Identifier: Apache-2.0
"""Actual dynamic walking-fall states, matched native recovery and teacher-supervised continuation."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,policy_session,NAMES,DEFAULT,DECIMATION,STEP
from training_public.terrain_getup_frnet_transfer_v06 import CURLED,extract,load as load_teacher,SHA
from training_public.terrain_getup_student_v06 import load as load_student,save as save_student
C=json.loads((ROOT/"configs/terrain_dynamic_fall_v07.json").read_text())
STATE=mujoco.mjtState.mjSTATE_INTEGRATION

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def receipt(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Rig:
    def __init__(self,m):
        self.m=m;self.d=mujoco.MjData(m)
        self.base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base")
        js=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES]);self.qa=m.jnt_qposadr[js];self.va=m.jnt_dofadr[js]
        self.ai=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in NAMES])
        self.lo,self.hi=m.jnt_range[js].T
        self.feet={i for i in range(m.ngeom) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or "") in ("FL","FR","RL","RR")}
        self.groups=np.array([1,0,0,0,0,0],np.uint8)
    def capture(self):
        a=np.zeros(mujoco.mj_stateSize(self.m,STATE));mujoco.mj_getState(self.m,self.d,a,STATE);return a
    def restore(self,state):
        mujoco.mj_setState(self.m,self.d,state,STATE);mujoco.mj_forward(self.m,self.d)
        assert np.array_equal(self.capture(),state),"integration state restore mismatch"
    def floor_height(self):
        d=self.d;gid=np.array([-1],np.int32)
        # Ground reference used only for evaluation, not recovery observation.
        p=d.qpos[:3].copy();p[2]=2.
        dist=mujoco.mj_ray(self.m,d,p,np.array([0.,0.,-1.]),self.groups,True,self.base,gid)
        return 2.-dist if dist>=0 else 0.
    def observe(self,prev,walk=False,cmd=None):
        d=self.d;R=d.xmat[self.base].reshape(3,3);vel=np.zeros(6)
        mujoco.mj_objectVelocity(self.m,d,mujoco.mjtObj.mjOBJ_BODY,self.base,vel,1)
        return np.clip(np.r_[vel[:3]*(.2 if walk else .25),R.T@np.array([0.,0.,-1.]),cmd if walk else np.zeros(3),d.qpos[self.qa]-(DEFAULT if walk else CURLED),d.qvel[self.va]*.05,prev],-100,100).astype(np.float32)
    def advance(self,target,kp=25.,kd=.5,wrench=None):
        if wrench is None:self.d.xfrc_applied[:]=0.
        else:self.d.xfrc_applied[self.base]=wrench
        for _ in range(DECIMATION):
            tau=kp*(target-self.d.qpos[self.qa])-kd*self.d.qvel[self.va]
            self.d.ctrl[self.ai]=np.clip(tau,self.m.actuator_ctrlrange[self.ai,0],self.m.actuator_ctrlrange[self.ai,1]);mujoco.mj_step(self.m,self.d)
    def passive(self):
        self.d.xfrc_applied[:]=0;self.d.ctrl[:]=0
        for _ in range(DECIMATION):mujoco.mj_step(self.m,self.d)
    def stance(self,origin):
        d=self.d;m=self.m;up=float(d.xmat[self.base,8]);z=float(d.qpos[2]-self.floor_height())
        speed=float(np.linalg.norm(d.qvel[:3]));omega=float(np.linalg.norm(d.qvel[3:6]));shift=float(np.linalg.norm(d.qpos[:2]-origin))
        feet=set()
        for i,c in enumerate(d.contact[:d.ncon]):
            a,b=int(c.geom1),int(c.geom2)
            if a in self.feet and int(m.geom_bodyid[b])==0:foot=a
            elif b in self.feet and int(m.geom_bodyid[a])==0:foot=b
            else:continue
            f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
            if f[0]>1:feet.add(foot)
        pose=up>.94 and .24<z<.43 and speed<.18 and omega<.4 and len(feet)>=3 and shift<.65
        return dict(upright=up,height_m=z,speed_mps=speed,angular_rad_s=omega,feet=len(feet),displacement_m=shift,stable=bool(pose))

def collect_case(m,policy,seed,direction,terrain):
    s=Rig(m);d=s.d;rng=np.random.default_rng(seed+100000*(direction+1));origin=np.array([0.,0.])
    d.qpos[:3]=[rng.uniform(-.03,.03),rng.uniform(-.04,.04),.34];yaw=rng.uniform(-.08,.08)
    d.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)];d.qpos[s.qa]=DEFAULT+rng.uniform(-.02,.02,12);mujoco.mj_forward(m,d)
    last=np.zeros(12,np.float32);push=int(rng.integers(*C["walk_steps"]));length=int(rng.integers(*C["pulse_steps"]));force=float(rng.uniform(*C["force_N"]));torque=float(rng.uniform(*C["roll_torque_Nm"]));speed=float(rng.uniform(.45,.7))
    history=[];history_action=[];history_wrench=[];hit=None;prewalk=None;force_steps=0;input_name=policy.get_inputs()[0].name
    for t in range(push+length+70):
        if t==push:prewalk=float(np.linalg.norm(d.qpos[:2]-origin))
        cmd=np.array([speed,0.,0.])*min(1.,t/20.)
        ob=s.observe(last,True,cmd);last=policy.run(None,{input_name:ob[None]})[0].reshape(-1).astype(np.float32)
        wrench=np.zeros(6)
        if push<=t<push+length:
            wrench[1]=direction*force;wrench[3]=-direction*torque;force_steps+=1
        s.advance(np.clip(DEFAULT+.25*np.clip(last,-100,100),s.lo,s.hi),wrench=wrench)
        history.append(s.capture());history_action.append(last.copy());history_wrench.append(wrench.copy())
        up=float(d.xmat[s.base,8]);z=float(d.qpos[2]-s.floor_height())
        moved=float(np.linalg.norm(d.qpos[:2]-origin))
        if up<C["fall_upright"] or z<C["fall_height"]:
            hit=t+1;break
    state_hit=s.capture();xfrc_at_fall=d.xfrc_applied.copy()
    # Continue physically, with applied force and actuator torque removed.
    # No qpos/qvel assignment, reset, teleport or joint posture injection.
    settle=[]
    if hit is not None:
        for _ in range(C["settle_steps"]):s.passive();settle.append(s.capture())
    state=s.capture();status="NO_FALL"
    if hit is not None:
        status="DYNAMIC_FALL" if moved>=.15 and (float(d.xmat[s.base,8])<.75 or d.qpos[2]-s.floor_height()<.20) else "FALL_NOT_ELIGIBLE"
    row={"seed":seed,"direction":direction,"terrain":terrain,"status":status,"prewalk_steps":push,"prewalk_displacement_m":prewalk,"displacement_before_settle_m":moved,
         "force_N":force,"roll_torque_Nm":torque,"planned_pulse_steps":length,"applied_force_steps":force_steps,"force_impulse_Ns":force*force_steps*STEP,
         "roll_angular_impulse_Nms":torque*force_steps*STEP,"fall_step":hit,"settle_steps":len(settle),
         "initial_recovery_upright":float(d.xmat[s.base,8]),"initial_recovery_height_m":float(d.qpos[2]-s.floor_height()),"initial_recovery_xyz":d.qpos[:3].tolist(),
         "state_sha256":digest(state),"history_sha256":digest(np.stack(history)),"settle_sha256":digest(np.asarray(settle)),"state_at_trigger_sha256":digest(state_hit)}
    return row,state,state_hit,np.stack(history),np.stack(history_action),np.stack(history_wrench),np.asarray(settle).reshape(-1,len(state))

def generate(cache,out,groups):
    out.mkdir(parents=True,exist_ok=True);policy=policy_session(cache);models={t:make_model(t,cache) for t in ("open","rubble")}
    for group in groups:
        path=out/group;path.mkdir(exist_ok=False);rows=[];arrays={}
        for seed in C[group]:
            terrain="open" if seed%2==0 else "rubble";m=models[terrain]
            for di in C["directions"]:
                row,state,hit,hist,act,wrench,settle=collect_case(m,policy,seed,di,terrain);i=len(rows);rows.append(row)
                for k,val in (("state",state),("trigger",hit),("history",hist),("gait_action",act),("wrench",wrench),("settle",settle)):arrays[f"{k}_{i}"]=val
                print(group,i,row["status"],"up",round(row["initial_recovery_upright"],2),"walking displacement",round(row["displacement_before_settle_m"],2),flush=True)
        file=path/"states.npz";np.savez_compressed(file,**arrays)
        (path/"manifest.json").write_text(json.dumps({"split":group,"config":C,"state_spec":"mjSTATE_INTEGRATION","state_file_sha256":receipt(file),"mujoco_version":mujoco.__version__,"rows":rows},indent=2)+"\n")

def recover(m,state,actor,teacher=None):
    s=Rig(m);s.restore(state);d=s.d;origin=d.qpos[:2].copy();prev=np.zeros(12,np.float32);stable=best=0;xx=[];yy=[];trace=[]
    for t in range(C["recovery_steps"]):
        o=s.observe(prev);ti=torch.from_numpy(o)[None]
        with torch.no_grad():
            if teacher is not None:xx.append(o.copy());yy.append(np.clip(teacher(ti)[0].numpy(),-10,10))
            action=(DEFAULT-CURLED)/.25 if actor is None else actor(ti)[0].numpy()
        prev=np.clip(action,-10,10).astype(np.float32)
        s.advance(np.clip(CURLED+.25*prev,s.lo,s.hi),30.,.8)
        q=s.stance(origin);stable=stable+1 if q["stable"] else 0;best=max(best,stable)
        trace.append([q["upright"],q["height_m"],q["displacement_m"],q["feet"],q["stable"]])
        if q["displacement_m"]>1.5 or not np.isfinite(d.qpos).all():break
    result={**q,"steps":t+1,"final_stable_s":stable*STEP,"max_stable_s":best*STEP,
        "success":bool(t+1==C["recovery_steps"] and stable*STEP>=1. and q["displacement_m"]<.65),"trace_sha256":digest(np.asarray(trace))}
    return result,xx,yy

def eval_group(cache,data,group,actor,teacher=None):
    path=data/group;manifest=json.loads((path/"manifest.json").read_text());models={t:make_model(t,cache) for t in ("open","rubble")}
    rows=[];xx=[];yy=[]
    with np.load(path/"states.npz",allow_pickle=False) as z:
        for i,row in enumerate(manifest["rows"]):
            if row["status"]!="DYNAMIC_FALL":
                rows.append({**row,"eligible":False,"success":False});continue
            state=z[f"state_{i}"];assert digest(state)==row["state_sha256"]
            r,x,y=recover(models[row["terrain"]],state,actor,teacher);rows.append({**row,"eligible":True,**r});xx+=x;yy+=y
    filters={"all":lambda r:True,"left":lambda r:r["direction"]==-1,"right":lambda r:r["direction"]==1,"flat":lambda r:r["terrain"]=="open","strip":lambda r:r["terrain"]=="rubble"}
    summary={k:{"attempted":sum(f(r) for r in rows),"eligible":sum(f(r) and r["eligible"] for r in rows),"success":sum(f(r) and r["success"] for r in rows)} for k,f in filters.items()}
    return {"summary":summary,"trials":rows},np.asarray(xx,np.float32),np.asarray(yy,np.float32)

def fit(cache,data,out,teacher):
    torch.set_num_threads(1);torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"])
    old=load_student(ROOT/"models/terrain_getup_student_v06.npz");student=load_student(ROOT/"models/terrain_getup_student_v06.npz")
    tr,x,y=eval_group(cache,data,"train",teacher,teacher)
    if not len(y):raise RuntimeError("no eligible dynamic fall labels")
    opt=torch.optim.AdamW(student.parameters(),lr=C["lr"],weight_decay=.0001);curve=[]
    def phase(a,b,epochs,name):
        xx,yy=torch.from_numpy(a),torch.from_numpy(b)
        for ep in range(epochs):
            student.train();loss=[]
            for idx in np.array_split(rng.permutation(len(b)),max(1,len(b)//C["batch"])):
                q=torch.nn.functional.mse_loss(student(xx[idx]),yy[idx]);opt.zero_grad();q.backward();opt.step();loss.append(float(q))
            curve.append({"phase":name,"epoch":ep+1,"loss":float(np.mean(loss)),"updates":len(loss)})
        student.eval()
    phase(x,y,C["bc_epochs"],"BC");save_student(student,out/"bc_dynamic.npz")
    valold=eval_group(cache,data,"validation",old)[0];valbc=eval_group(cache,data,"validation",student)[0]
    dg,dx,dy=eval_group(cache,data,"dagger",student,teacher)
    if len(dy):phase(np.concatenate([x,dx]),np.concatenate([y,dy]),C["dagger_epochs"],"DAgger")
    save_student(student,out/"dagger_dynamic.npz");valdg=eval_group(cache,data,"validation",student)[0]
    vals={"v06_original":valold,"bc_dynamic":valbc,"dagger_dynamic":valdg}
    selected=max(vals,key=lambda k:vals[k]["summary"]["all"]["success"])
    model=old if selected=="v06_original" else load_student(out/(selected+".npz"))
    save_student(model,out/"terrain_dynamic_recovery_v07.npz")
    report={"scope":"v06 student continuation imitation on actual physical fall states; not independent RL","teacher_sha256":SHA,"config":C,
        "label_receipts":{"BC":{"count":len(y),"obs_sha256":digest(x),"actions_sha256":digest(y)},"DAgger":{"count":len(dy),"obs_sha256":digest(dx),"actions_sha256":digest(dy)}},
        "train":tr,"dagger_collection":dg,"validation":vals,"curve":curve,"selected":selected,"weights_sha256":receipt(out/"terrain_dynamic_recovery_v07.npz")}
    (out/"training.json").write_text(json.dumps(report,indent=2)+"\n");print("validation",selected,{k:v["summary"] for k,v in vals.items()},flush=True)

def evaluate(cache,data,out,teacher):
    actors={"direct":None,"teacher":teacher,"v06_BC":load_student(ROOT/"models/terrain_getup_student_v06.npz"),"v07_selected":load_student(out/"terrain_dynamic_recovery_v07.npz"),"v07_BC_cont":load_student(out/"bc_dynamic.npz"),"v07_DAgger_cont":load_student(out/"dagger_dynamic.npz")}
    report={"scope":"matched actual dynamic fall states; native physics continued without reinitializing pose; no hardware or resumed-walk claim","config":C,"teacher_sha256":SHA}
    for group in ("validation","test"):
        report[group]={}
        for name,actor in actors.items():
            r,_,_=eval_group(cache,data,group,actor);report[group][name]=r;print(group,name,r["summary"],flush=True)
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate_fit","train","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--checkpoint",type=Path);p.add_argument("--temporary-npz",type=Path);a=p.parse_args();cache=ensure_assets(a.cache)
    allseeds=[n for k in ("train","dagger","validation","test") for n in C[k]]
    assert len(set(allseeds))==len(allseeds)
    if a.mode=="generate_fit":generate(cache,a.data,("train","dagger","validation"))
    elif a.mode=="generate_test":generate(cache,a.data,("test",))
    else:
        torch.set_num_threads(1);extract(a.checkpoint,a.temporary_npz);teacher=load_teacher(a.temporary_npz)
        if a.mode=="train":a.output.mkdir(parents=True,exist_ok=False);fit(cache,a.data,a.output,teacher)
        else:evaluate(cache,a.data,a.output,teacher)
if __name__=="__main__":main()
