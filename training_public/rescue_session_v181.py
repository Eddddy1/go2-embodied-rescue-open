# SPDX-License-Identifier: Apache-2.0
"""One persistent native MuJoCo episode for compositional rescue skills.

Uses the frozen v01 PPO observation, joint targets, PD and odometry equations.
No reset at skill boundaries. True pose is retained only in evaluator receipts.
"""
import math
import hashlib
import numpy as np
import mujoco as mj
from training_public import nav_v01 as old
from training_public.rescue_marker_motion_v166 import Trace

class NativeSession:
    def __init__(self,model,policy,seed,noise=.025,dropout=.025):
        self.m=model;self.ppo=policy;self.rng=np.random.default_rng(seed)
        self.d=mj.MjData(model);self.reset_count=1
        self.p0=self.rng.uniform(-.10,.10,2);self.yaw0=float(self.rng.uniform(-.25,.25))
        d=self.d;d.qpos[:3]=[*self.p0,.34];d.qpos[3:7]=[math.cos(self.yaw0/2),0,0,math.sin(self.yaw0/2)]
        ids=[mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,n) for n in old.NAMES]
        self.qa=model.jnt_qposadr[ids];self.va=model.jnt_dofadr[ids]
        self.aids=np.array([mj.mj_name2id(model,mj.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in old.NAMES])
        d.qpos[self.qa]=old.DEFAULT;mj.mj_forward(model,d)
        self.base=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,"base")
        self.obs_ids={i for i in range(model.ngeom) if (mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,i) or "").startswith("obstacle_")}
        self.xy=self.p0.copy();self.yaw=self.yaw0;self.last=np.zeros(12);self.cmd=np.zeros(3)
        self.noise=noise;self.dropout=dropout;self.t=0;self.native_steps=0
        self.contact=False;self.numeric_valid=True;self.status="RUNNING"
        self.trace=Trace();self.roots=[];self.controls=[];self.transitions=[];self.travel=0.
    def physical_stop(self):
        d=self.d;R=d.xmat[self.base].reshape(3,3);p=d.qpos[:2]
        if self.t>15 and (d.qpos[2]<.19 or R[2,2]<.55):return "FALL"
        if self.contact:return "OBSTACLE_CONTACT"
        if not(old.BOUNDS[0]<p[0]<old.BOUNDS[1] and old.BOUNDS[2]<p[1]<old.BOUNDS[3]):return "OUT_OF_BOUNDS"
        if not self.numeric_valid:return "NUMERIC_INVALID"
        return None
    def log_transition(self,event,tick):
        # The mission never sees the evaluator's true pose or state receipt.
        self.transitions.append(dict(event=event,tick=tick,sim_time_s=float(self.d.time),
            actual_xy=self.d.qpos[:2].tolist(),actual_yaw=float(math.atan2(self.d.xmat[self.base,3],self.d.xmat[self.base,0])),
            actual_speed=float(np.linalg.norm(self.d.qvel[:2])),integration_sha=self.integration_sha()))
    def integration_sha(self):
        spec=mj.mjtState.mjSTATE_INTEGRATION;v=np.empty(mj.mj_stateSize(self.m,spec));mj.mj_getState(self.m,self.d,v,spec)
        return hashlib.sha256(v.tobytes()).hexdigest()
    def advance(self,controller,goal_check=None,timeout_s=60.,capture=None):
        m,d=self.m,self.d;t=self.t;R=d.xmat[self.base].reshape(3,3)
        if t>=round(timeout_s/.02):self.status="TIMEOUT";return False
        self.trace.dynamics(t,d.qpos,d.qvel,d.ctrl)
        self.roots.append([t,*d.qpos[:7].tolist(),*d.qvel[:6].tolist()])
        if len(self.roots)>1:self.travel+=float(np.linalg.norm(np.asarray(self.roots[-1][1:3])-self.roots[-2][1:3]))
        stop=self.physical_stop()
        if stop:self.status=stop;return False
        if goal_check is not None and t>25 and np.linalg.norm(np.asarray(goal_check)-d.qpos[:2])<old.CFG["goal_tolerance_m"]:
            self.status="REACHED";return False
        vel=np.r_[d.qvel[3:6],R.T@d.qvel[:3]]
        if t%5==0:
            tick=t//5;scan=old.raycast(m,d,self.base);clean=scan.copy();drop=np.zeros(72,dtype=bool)
            if self.noise or self.dropout:
                scan=np.clip(scan+self.rng.normal(0,self.noise,72),.01,4.);drop=self.rng.random(72)<self.dropout;scan[drop]=4.
            self.trace.pose(tick,d.qpos[:2],float(math.atan2(R[1,0],R[0,0])))
            self.trace.ranges(clean,scan,drop,self.xy,self.yaw)
            # Callback sees only measured range, integrated odometry and measured velocity.
            # The capture closure returns RGB-based detector evidence only, never true pose.
            def observe(view):
                if capture is None or t%25!=0:raise ValueError("capture outside frozen 2 Hz cadence")
                return capture(tick,d,self.xy.copy(),float(self.yaw),view)
            cmd=controller(tick,scan.copy(),self.xy.copy(),float(self.yaw),vel.copy(),observe if t%25==0 and capture is not None else None)
            if cmd is None:self.status="MISSION_DONE";return False
            self.cmd=np.asarray(cmd,dtype=float)
            if self.cmd.shape!=(3,) or not np.isfinite(self.cmd).all():raise ValueError("invalid command")
            self.trace.put("command",self.cmd)
            self.controls.append(dict(tick=tick,estimated_xy=self.xy.tolist(),estimated_yaw=self.yaw,command=self.cmd.tolist()))
        applied=self.cmd*min(1.,t/25)
        obs=np.r_[vel[:3]*.2,R.T@np.array([0.,0.,-1.]),applied,d.qpos[self.qa]-old.DEFAULT,d.qvel[self.va]*.05,self.last].astype(np.float32)
        self.last=self.ppo.run(None,{self.ppo.get_inputs()[0].name:obs[None]})[0].reshape(-1).astype(float)
        target=old.DEFAULT+.25*np.clip(self.last,-100,100)
        for _ in range(old.DECIMATION):
            v=d.qvel[self.va];u=25*(target-d.qpos[self.qa])-.5*v
            d.ctrl[self.aids]=np.clip(u,m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1]);mj.mj_step(m,d);self.native_steps+=1
            self.numeric_valid&=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
            if any(c.geom1 in self.obs_ids or c.geom2 in self.obs_ids for c in d.contact[:d.ncon]):self.contact=True
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        self.xy+=.02*np.array([c*vel[3]-s*vel[4],s*vel[3]+c*vel[4]])
        self.yaw=old.wrap(self.yaw+.02*float(vel[:3]@R.T@np.array([0.,0.,1.])))
        self.t+=1
        return True
    def receipt(self):
        return dict(status=self.status,duration_s=round(float(self.d.time),3),native_steps=self.native_steps,
                    controls_20ms=self.t,reset_count=self.reset_count,numeric_valid=self.numeric_valid,
                    warnings=[int(w.number) for w in self.d.warning],obstacle_contact=self.contact,dt_s=float(self.m.opt.timestep),travel_m=self.travel,
                    actual_final_xy=self.d.qpos[:2].tolist(),estimated_final_xy=self.xy.tolist(),
                    final_speed_m_s=float(np.linalg.norm(self.d.qvel[:2])),trace=self.trace.result(),transitions=self.transitions)
