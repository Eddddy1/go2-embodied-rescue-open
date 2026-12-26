# SPDX-License-Identifier: Apache-2.0
"""Native fixed-duration push; measured early disturbance detector and learned support response."""
import argparse,json,gzip,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch,mujoco
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,STEP,DECIMATION,policy_session
from training_public import terrain_dynamic_fall_v07 as d7
from training_public import terrain_contact_brake_v11 as b
from training_public import terrain_trigger_support_v13 as v13
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_peak_recovery_v09 import summary,gate
C={"seed":140981,"train":list(range(140710,140722)),"validation":list(range(140940,140948)),"test":list(range(140960,140972)),"horizon":240,"fall_delay":7,"response_controls":18,"detector_lateral_mps":.45,"detector_roll_rad_s":1.8,"contact_force_cap_N":10000.,"epochs":150,"workers":3}
A=["delayed","immediate","early_prior","early_stand","early_prepare_brake","early_gait_comp"]
DIM=56
def vel(r):
    v=np.zeros(6);mujoco.mj_objectVelocity(r.m,r.d,mujoco.mjtObj.mjOBJ_BODY,r.base,v,1);return v
def gait(r,prev,cmd):
    ob=r.observe(prev,True,np.asarray(cmd));raw=b.G.run(None,{b.G.get_inputs()[0].name:ob[None]})[0].reshape(-1).astype(np.float32)
    return np.clip(DEFAULT+.25*np.clip(raw,-100,100),r.lo,r.hi),raw
def feature(r,prev):
    x=v13.feature(r);x[33:45]=prev;return x
def capture(cache,out,group):
    out.mkdir(parents=True,exist_ok=False);b.init(cache,[]);arr={};rows=[]
    for seed in C[group]:
        terrain="open" if seed%2==0 else "rubble";m=b.MODELS[terrain]
        for direction in (-1,1):
            r=d7.Rig(m);d=r.d;rng=np.random.default_rng(seed+100000*(direction+1))
            d.qpos[:3]=[rng.uniform(-.03,.03),rng.uniform(-.04,.04),.34];yaw=rng.uniform(-.08,.08)
            d.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)];d.qpos[r.qa]=DEFAULT+rng.uniform(-.02,.02,12);mujoco.mj_forward(m,d)
            prev=np.zeros(12,np.float32);push=int(rng.integers(*d7.C["walk_steps"]));length=int(rng.integers(*d7.C["pulse_steps"]));force=float(rng.uniform(*d7.C["force_N"]));torque=float(rng.uniform(*d7.C["roll_torque_Nm"]));speed=float(rng.uniform(.45,.7))
            hist=[]
            for tick in range(push):
                target,prev=gait(r,prev,[speed*min(1.,tick/20.),0,0]);r.advance(target,wrench=np.zeros(6));hist.append(r.capture())
            s=r.capture();i=len(rows);arr[f"state_{i}"]=s;arr[f"prev_{i}"]=prev
            row={"seed":seed,"direction":direction,"terrain":terrain,"walk_controls":push,"planned_force_controls":length,"force_N":force,"roll_Nm":torque,"command_speed":speed,"state_sha256":d7.digest(s),"prev_sha256":d7.digest(prev),"history_sha256":d7.digest(np.asarray(hist)),"prepush_distance_m":float(np.linalg.norm(d.qpos[:2])),"prepush_upright":float(d.xmat[r.base,8]),"prepush_height_m":float(d.qpos[2]-r.floor_height())}
            rows.append(row);print("capture",group,seed,direction,flush=True)
    np.savez_compressed(out/"states.npz",**arr)
    (out/"manifest.json").write_text(json.dumps({"group":group,"config":C,"state_spec":"mjSTATE_INTEGRATION","rows":rows,"state_file_sha256":d7.receipt(out/"states.npz")},indent=2)+"\n")
def read(path):
    man=json.loads((path/"manifest.json").read_text());assert d7.receipt(path/"states.npz")==man["state_file_sha256"];out=[]
    with np.load(path/"states.npz",allow_pickle=False) as z:
        for i,r in enumerate(man["rows"]):
            s=z[f"state_{i}"];p=z[f"prev_{i}"];assert d7.digest(s)==r["state_sha256"] and d7.digest(p)==r["prev_sha256"];out.append((r,s,p))
    return out,man
class Rig(v13.Rig):
    def start_peak(self):
        super().start_peak();self.all_force_peak=0.;self.foot_force_peak=0.;self.foot_impulse=0.;self.force_at_peak=None;self.warning_start=np.array([w.number for w in self.d.warning]);self.force_impulse=0.;self.roll_impulse=0.;self.force_steps=0;self.invalid=False
    def measure(self):
        total=feet=0.;pair=None;max_single=0.
        for i,c in enumerate(self.d.contact[:self.d.ncon]):
            ff=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,i,ff);f=max(0.,float(ff[0]));total+=f
            if f>max_single:max_single=f;pair=(int(c.geom1),int(c.geom2),float(c.dist),f)
            if (int(c.geom1) in self.feet and int(self.m.geom_bodyid[int(c.geom2)])==0) or (int(c.geom2) in self.feet and int(self.m.geom_bodyid[int(c.geom1)])==0):feet+=f
        return total,feet,pair
    def step_fixed(self,target,wrench,mode):
        self.d.xfrc_applied[:]=0.;self.d.xfrc_applied[self.base]=wrench
        for _ in range(DECIMATION):
            if mode=="passive":self.d.ctrl[:]=0.
            else:
                extra=self.force_tau(dict(kv=170.,kp=16.,cap_N=150.,cap_tau=10.,preload=60.,min_contacts=1)) if mode=="brake" else np.zeros(12)
                kp,kd=(25.,.5) if mode=="gait" else (30.,.8)
                self.d.ctrl[self.ai]=np.clip(kp*(target-self.d.qpos[self.qa])-kd*self.d.qvel[self.va]+extra,self.m.actuator_ctrlrange[self.ai,0],self.m.actuator_ctrlrange[self.ai,1])
            mujoco.mj_step(self.m,self.d);self.physics_steps+=1
            dt=self.m.opt.timestep;self.force_impulse+=wrench[1]*dt;self.roll_impulse+=wrench[3]*dt;self.force_steps+=int(np.any(wrench))
            shift=float(np.linalg.norm(self.d.qpos[:2]-self.origin));self.peak=max(self.peak,shift)
            total,feet,pair=self.measure();self.foot_impulse+=feet*dt;self.foot_force_peak=max(self.foot_force_peak,feet)
            if total>self.all_force_peak:
                self.all_force_peak=total;self.force_at_peak={"time_s":self.physics_steps*dt,"largest_contact":pair}
            if not np.isfinite(np.r_[self.d.qpos,self.d.qvel,total,feet]).all():self.invalid=True
        self.d.xfrc_applied[:]=0.
def run(item,action,model=None,trace_feature=False):
    row,s,p=item;m=b.MODELS[row["terrain"]];r=Rig(m);r.restore(s);r.start_peak();d=r.d
    gprev=p.copy();prev=np.zeros(12,np.float32);fall=None;detect=None;active=None;selected=action;f=None;stable=0;trace=[];first_up=None
    for t in range(C["horizon"]):
        up=float(d.xmat[r.base,8]);height=float(d.qpos[2]-r.floor_height());vv=vel(r)
        if fall is None and (up<d7.C["fall_upright"] or height<d7.C["fall_height"]):fall=t
        if detect is None and (abs(vv[4])>C["detector_lateral_mps"] or abs(vv[0])>C["detector_roll_rad_s"]):
            detect=t;f=feature(r,gprev)
            if model is not None:
                with torch.no_grad():selected=int(model(torch.from_numpy(f)[None]).argmax())
            if selected>=2:active=t
        wrench=np.zeros(6)
        if t<row["planned_force_controls"]:wrench[1]=row["direction"]*row["force_N"];wrench[3]=-row["direction"]*row["roll_Nm"]
        response=active is not None and t-active<C["response_controls"]
        mode="pd"
        if response:
            if selected==5:
                cmd=np.array([0.,np.clip(-1.5*vv[4],-.8,.8),0.]);target,gprev=gait(r,gprev,cmd);mode="gait"
            else:
                raw=b.prior_action(r.observe(prev));target=np.clip(CURLED+.25*raw,r.lo,r.hi)
                if selected==3:target=DEFAULT.copy()
                if selected==4:target=r.prepare(target);mode="brake"
                prev=np.clip((target-CURLED)/.25,-10,10).astype(np.float32)
        elif fall is not None:
            if selected==0 and t-fall<C["fall_delay"]:
                target=DEFAULT;mode="passive";prev[:]=0
            else:
                raw=b.prior_action(r.observe(prev));target=np.clip(CURLED+.25*raw,r.lo,r.hi);prev=raw
        elif t<20 and active is None:
            target,gprev=gait(r,gprev,[row["command_speed"],0,0]);mode="gait"
        else:target=DEFAULT.copy()
        r.step_fixed(target,wrench,mode)
        q=r.stance(r.origin);stable=stable+1 if q["stable"] else 0
        if fall is not None and first_up is None and q["upright"]>.94:first_up=(t+1)*STEP
        trace.append([q["upright"],q["height_m"],q["displacement_m"],r.peak,q["feet"],r.all_force_peak,mode=="passive"])
        if r.invalid:break
    warnings=(np.array([w.number for w in d.warning])-r.warning_start).tolist()
    numerical=not r.invalid and not any(warnings) and r.all_force_peak<=C["contact_force_cap_N"]
    full_impulse=bool(r.force_steps==row["planned_force_controls"]*DECIMATION and np.isclose(r.force_impulse,row["direction"]*row["force_N"]*row["planned_force_controls"]*STEP))
    term=bool(t+1==C["horizon"] and stable*STEP>=1. and q["displacement_m"]<.65 and full_impulse)
    return {**q,"steps":t+1,"physics_steps":r.physics_steps,"max_displacement_m":r.peak,"terminal_success":term,"peak_success":bool(term and r.peak<=.65),"final_stable_s":stable*STEP,"numerical_valid":bool(numerical),"warnings":warnings,"force_peak_N":r.all_force_peak,"foot_force_peak_N":r.foot_force_peak,"foot_normal_impulse_Ns":r.foot_impulse,"peak_contact":r.force_at_peak,"applied_impulse_Ns":r.force_impulse,"applied_roll_impulse_Nms":r.roll_impulse,"push_physics_steps":r.force_steps,"full_impulse":full_impulse,"detected_s":None if detect is None else detect*STEP,"fall_s":None if fall is None else fall*STEP,"active_s":None if active is None else active*STEP,"response_before_fall":bool(active is not None and (fall is None or active<fall)),"first_upright_after_fall_s":first_up,"action":A[selected],"trace_sha256":d7.digest(np.asarray(trace))},f
def branch(item):
    qs=[];feature0=None
    for i in range(len(A)):
        q,x=run(item,i);qs.append(q)
        if feature0 is None and x is not None:feature0=x
    # Prefer numerical validity and completed fixed impulse before any reward.
    y=max(range(len(A)),key=lambda i:(qs[i]["numerical_valid"] and qs[i]["full_impulse"],qs[i]["peak_success"],qs[i]["terminal_success"],-qs[i]["max_displacement_m"],qs[i]["upright"]))
    return {"row":item[0],"branches":qs,"x":None if feature0 is None else feature0.tolist(),"y":y,"label_eligible":bool(feature0 is not None and all(q["numerical_valid"] and q["full_impulse"] for q in qs))}
def save(net,path):np.savez_compressed(path,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
def load(path):return v13.load(path)
def evaluate(items,net):
    arms={}
    for name,action in (("delayed",0),("immediate",1),("learned",0)):
        trials=[]
        for item in items:
            q,_=run(item,action,net if name=="learned" else None);trials.append({**item[0],**q})
        arms[name]=trials
    eligible=[all(arms[a][i]["numerical_valid"] and arms[a][i]["full_impulse"] for a in arms) for i in range(len(items))]
    res={}
    for a,trs in arms.items():
        all_rows=[{**q,"eligible":True,"peak_success":bool(q["peak_success"] and q["numerical_valid"] and q["full_impulse"]),"terminal_success":bool(q["terminal_success"] and q["numerical_valid"] and q["full_impulse"])} for q in trs]
        clean=[{**q,"eligible":e} for q,e in zip(trs,eligible)]
        res[a]={"summary":summary(clean),"all_attempts_summary":summary(all_rows),"trials":clean}
    passed=all(gate(res["learned"],res[a]) for a in ("delayed","immediate"))
    return res,passed
def audit(cache):
    b.init(cache,[]);rows,_=v13.rows(ROOT/"evidence/dynamic_fall_v13_support_data/v13_test")
    row,t,s=next(z for z in rows if z[0]["seed"]==130971 and z[0]["direction"]==1)
    r=Rig(b.MODELS[row["terrain"]]);r.restore(t);r.start_peak();d=r.d;rec=[]
    for i in range(7*DECIMATION):
        d.xfrc_applied[:]=0;d.ctrl[:]=0;mujoco.mj_step(r.m,d);total,feet,pair=r.measure()
        rec.append({"step":i+1,"total_normal_N":total,"foot_normal_N":feet,"maximum_contact":pair,"warning_counts":[w.number for w in d.warning]})
    assert np.array_equal(r.capture(),s)
    hi=max(rec,key=lambda q:q["foot_normal_N"]);pair=hi["maximum_contact"];names=[mujoco.mj_id2name(r.m,mujoco.mjtObj.mjOBJ_GEOM,k) for k in pair[:2]]
    return {"row":row,"passive_exact_settled_replay":True,"peak":hi,"peak_geom_names":names,"model_timestep":r.m.opt.timestep,"all_substeps":rec}
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate","train","test","audit"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args();torch.set_num_threads(1);cache=ensure_assets(a.cache)
    if a.mode=="generate":
        for g in ("train","validation","test"):capture(cache,a.data/g,g)
        return
    if a.mode=="audit":
        a.output.write_text(json.dumps(audit(cache),indent=2)+"\n");return
    if a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=False);torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"]);items,man=read(a.data/"train")
        with ProcessPoolExecutor(max_workers=C["workers"],mp_context=multiprocessing.get_context("spawn"),initializer=b.init,initargs=(cache,[])) as pool:
            trials=[]
            for q in pool.map(branch,items):
                trials.append(q);print("train",q["row"]["seed"],q["y"],q["label_eligible"],flush=True)
        valid=[q for q in trials if q["label_eligible"]];x=np.array([q["x"] for q in valid],np.float32);y=np.array([q["y"] for q in valid],np.int64)
        assert len(y)>=4
        model=v13.Net();model.mean.copy_(torch.tensor(x).mean(0));model.std.copy_(torch.tensor(x).std(0).clamp_min(.05));opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005);curve=[]
        for e in range(C["epochs"]):
            losses=[]
            for ix in np.array_split(rng.permutation(len(y)),3):
                loss=nn.functional.cross_entropy(model(torch.tensor(x[ix])),torch.tensor(y[ix]));opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
            curve.append(float(np.mean(losses)))
        save(model,a.output/"model.npz");np.savez_compressed(a.output/"labels.npz",observations=x,actions=y)
        record={"config":C,"actions":A,"manifest":man,"branches":trials,"labels":len(y),"classes":np.bincount(y,minlength=len(A)).tolist(),"branch_controls":sum(q["steps"] for r in trials for q in r["branches"]),"branch_substeps":sum(q["physics_steps"] for r in trials for q in r["branches"]),"updates":450,"loss":curve,"label_obs_hash":d7.digest(x),"label_action_hash":d7.digest(y)}
        (a.output/"training.json").write_text(json.dumps(record,indent=2)+"\n")
    b.init(cache,[]);split="validation" if a.mode=="train" else "test";items,man=read(a.data/split);arms,passed=evaluate(items,load(a.output/"model.npz"))
    report={"scope":"fixed complete lateral push after actual walking; pre-push origin 4.8s; common numerical eligibility, all attempts invalid counted failed; not prior trigger or post-settle gate","config":C,"actions":A,"manifest":man,"arms":arms,"gate":passed}
    (a.output/(split+".json")).write_text(json.dumps(report,indent=2)+"\n");print(split,passed,{k:v["summary"] for k,v in arms.items()},flush=True)
if __name__=="__main__":main()
