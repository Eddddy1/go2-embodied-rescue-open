# SPDX-License-Identifier: Apache-2.0
"""Closed-loop MuJoCo research baseline: known-layout A* + waypoint tracking + public PPO.
No DDS output, no real hardware, no claim of sensor-only perception.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import mujoco
import onnxruntime as ort
from sim.v12.astar_dwa_navigation import ObservedGrid, Cell, astar
from benchmark.fetch_assets import ensure_assets,ROOT

DEFAULT=np.array([.1,.8,-1.5,-.1,.8,-1.5,.1,1.,-1.5,-.1,1.,-1.5])
LEGS=("FL","FR","RL","RR")
NAMES=[f"{leg}_{part}_joint" for leg in LEGS for part in ("hip","thigh","calf")]
SPEC=json.loads((ROOT/"scenes/scenarios.json").read_text())
DT=.002
DECIMATION=10
STEP=DT*DECIMATION
DEADLINE=20.
GOAL_TOL=.35

def scene_xml(scene):
    s=SPEC["scenes"][scene]
    geoms=[]
    for idx,(x,y,hx,hy,hz) in enumerate(s["obstacles"]):
        geoms.append(f'<geom name="obstacle_{idx}" type="box" pos="{x} {y} {hz}" size="{hx} {hy} {hz}" rgba=".42 .48 .55 1" friction="0.9 .01 .001"/>')
    for idx,(x,y,hx,hy,hz) in enumerate(s["terrain"]):
        geoms.append(f'<geom name="terrain_{idx}" type="box" pos="{x} {y} {hz}" size="{hx} {hy} {hz}" rgba=".57 .41 .27 1" friction="0.9 .01 .001"/>')
    return f"""<mujoco model="rescue_{scene}">
  <include file="go2.xml"/>
  <option timestep="{DT}" integrator="implicitfast"/>
  <visual><global offwidth="960" offheight="540"/><headlight diffuse=".7 .7 .7" ambient=".4 .4 .4"/></visual>
  <asset><texture type="2d" name="ground" builtin="checker" rgb1=".28 .30 .32" rgb2=".22 .24 .26" width="256" height="256"/><material name="ground" texture="ground" texrepeat="10 10" texuniform="true"/></asset>
  <worldbody><light pos="1 0 5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="10 10 .1" material="ground" friction=".9 .01 .001"/>
    <site name="goal" type="cylinder" pos="3.6 0 .008" size=".35 .008" rgba=".05 .8 .3 .7"/>
    {''.join(geoms)}
  </worldbody>
</mujoco>"""

def make_model(scene,cache):
    p=cache/"go2"/f"rescue_{scene}.xml"
    # Several parallel environment workers can generate the same scene.
    # Publish a complete file atomically so another worker never parses a
    # partially-written XML while keeping includes relative to cache/go2.
    temp=p.with_name(f"{p.name}.{os.getpid()}.tmp")
    temp.write_text(scene_xml(scene))
    os.replace(temp,p)
    m=mujoco.MjModel.from_xml_path(str(p))
    assert m.nq==19 and m.nv==18 and m.nu==12
    return m

def grid_for(scene):
    xmin,xmax,ymin,ymax=SPEC["bounds"]
    g=ObservedGrid(int(round((xmax-xmin)*10)),int(round((ymax-ymin)*10)),.1,(xmin,ymin))
    g.fill(Cell.FREE)
    for x,y,hx,hy,_ in SPEC["scenes"][scene]["obstacles"]:
        for iy in range(g.data.shape[0]):
            for ix in range(g.data.shape[1]):
                # conservatively include cells touching an obstacle
                cx=xmin+(.5+ix)*.1;cy=ymin+(.5+iy)*.1
                if abs(cx-x)<=hx+.05 and abs(cy-y)<=hy+.05:g.set_cell((ix,iy),Cell.OCCUPIED)
    return g

def route_for(scene,start,method):
    goal=np.array(SPEC["goal"])
    if method=="direct":return np.array([start,goal])
    result=astar(grid_for(scene),start,goal,clearance_m=.43)
    return result.path if result.status=="FOUND" else np.empty((0,2))

def route_command(p,yaw,path,idx):
    while idx<len(path)-1 and np.linalg.norm(path[idx]-p)<.24: idx+=1
    # Short lookahead avoids unstable tracking of dense grid centers.
    j=idx
    while j<len(path)-1 and np.linalg.norm(path[j]-p)<.40:j+=1
    target=path[j];delta=target-p
    desired=math.atan2(delta[1],delta[0]);err=math.atan2(math.sin(desired-yaw),math.cos(desired-yaw))
    # conservative speed in turns; small lateral command for path correction.
    c,s=math.cos(yaw),math.sin(yaw)
    bx,by=c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1]
    cmd=np.array([np.clip(1.1*bx,0,.55)*max(.15,math.cos(err)),np.clip(.65*by,-.22,.22),np.clip(1.5*err,-.8,.8)])
    return cmd,idx

def policy_session(cache):
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(cache/"policy/exported/policy.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape[-1]==45
    return session

def rollout(m,policy,scene,method,seed,cache,video=None,observer=None,terminal_hold_steps=0):
    d=mujoco.MjData(m)
    rng=np.random.default_rng(seed)
    p0=np.array(SPEC["start"])+rng.uniform(-.07,.07,2);yaw0=float(rng.uniform(-.10,.10))
    d.qpos[:3]=[p0[0],p0[1],.34];d.qpos[3:7]=[math.cos(yaw0/2),0,0,math.sin(yaw0/2)]
    qadr=np.array([m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in NAMES])
    vadr=np.array([m.jnt_dofadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in NAMES])
    aids=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in NAMES])
    assert len(set(aids))==12 and np.min(aids)>=0
    d.qpos[qadr]=DEFAULT
    mujoco.mj_forward(m,d)
    path=route_for(scene,p0,method);goal=np.array(SPEC["goal"])
    if not len(path):
        return dict(scene=scene,method=method,seed=seed,status="NO_PATH",success=False,time_s=0.,distance_to_goal_m=float(np.linalg.norm(goal-p0)),path_length_m=0.,obstacle_contact=False,fall=False)
    session_input=policy.get_inputs()[0].name;last=np.zeros(12);idx=0;status="TIMEOUT";total=0.;previous=d.qpos[:2].copy();min_z=1.;contacts=False
    base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base")
    obs_ids={i for i in range(m.ngeom) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or "").startswith("obstacle_")}
    terminal_count=0
    renderer=None; writer=None
    if video:
        import subprocess
        renderer=mujoco.Renderer(m,height=540,width=960)
        writer=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","960x540","-framerate","25","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(video)],stdin=subprocess.PIPE)
    try:
        for t in range(int(DEADLINE/STEP)):
            p=d.qpos[:2].copy();R=d.xmat[base].reshape(3,3);yaw=math.atan2(R[1,0],R[0,0]);dist=float(np.linalg.norm(goal-p))
            total+=float(np.linalg.norm(p-previous));previous=p
            min_z=min(min_z,float(d.qpos[2]))
            if t>15 and (d.qpos[2]<.19 or R[2,2]<.55):status="FALL";break
            if contacts: status="OBSTACLE_CONTACT";break
            at_goal = dist<GOAL_TOL and t>25
            if at_goal:
                if terminal_count>=terminal_hold_steps:status="REACHED";break
                terminal_count+=1
            else:
                terminal_count=0
            if not (SPEC["bounds"][0]<p[0]<SPEC["bounds"][1] and SPEC["bounds"][2]<p[1]<SPEC["bounds"][3]):status="OUT_OF_BOUNDS";break
            cmd,idx=route_command(p,yaw,path,idx)
            if at_goal:cmd[:]=0.
            if t<25:cmd*=t/25
            vel=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,base,vel,1)
            obs=np.r_[vel[:3]*.2,R.T@np.array([0.,0.,-1.]),cmd,d.qpos[qadr]-DEFAULT,d.qvel[vadr]*.05,last].astype(np.float32)
            if observer is not None: observer(t,d,obs.copy(),cmd.copy(),idx,len(path),bool(at_goal))
            last=policy.run(None,{session_input:obs[None]})[0].reshape(-1).astype(float)
            target=DEFAULT+.25*np.clip(last,-100,100)
            for _ in range(DECIMATION):
                torque=25*(target-d.qpos[qadr])-.5*d.qvel[vadr]
                d.ctrl[aids]=np.clip(torque,m.actuator_ctrlrange[aids,0],m.actuator_ctrlrange[aids,1])
                mujoco.mj_step(m,d)
                if any((c.geom1 in obs_ids or c.geom2 in obs_ids) for c in d.contact[:d.ncon]):
                    contacts=True
            if renderer is not None and t%2==0:
                camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE;camera.lookat[:]=[1.8,0.,.1];camera.distance=5.7;camera.azimuth=135;camera.elevation=-27
                renderer.update_scene(d,camera=camera)
                writer.stdin.write(renderer.render().tobytes())
    finally:
        if renderer is not None:renderer.close()
        if writer is not None:writer.stdin.close();assert writer.wait()==0
    return dict(scene=scene,method=method,seed=seed,status=status,success=status=="REACHED",time_s=round(float(d.time),3),distance_to_goal_m=round(float(np.linalg.norm(goal-d.qpos[:2])),3),path_length_m=round(total,3),obstacle_contact=bool(contacts),fall=status=="FALL",min_base_height_m=round(min_z,3))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes",nargs="+",default=list(SPEC["scenes"]),choices=list(SPEC["scenes"]))
    p.add_argument("--methods",nargs="+",default=["direct","astar"],choices=["direct","astar"])
    p.add_argument("--seeds",nargs="+",type=int,default=[11,22,33])
    p.add_argument("--output",type=Path,default=ROOT/"benchmark_runs/results.json")
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--video",type=Path,help="Record one rollout; requires exactly one scenario/method/seed and FFmpeg.")
    a=p.parse_args()
    if a.video and len(a.scenes)*len(a.methods)*len(a.seeds)!=1:p.error("--video requires one rollout")
    cache=ensure_assets(a.cache);policy=policy_session(cache);out=[]
    for scene in a.scenes:
        m=make_model(scene,cache)
        for method in a.methods:
            for seed in a.seeds:
                r=rollout(m,policy,scene,method,seed,cache,a.video);out.append(r);print(json.dumps(r),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({"protocol":{"mujoco":mujoco.__version__,"onnxruntime":ort.__version__,"numpy":np.__version__,"deadline_s":DEADLINE,"goal_tolerance_m":GOAL_TOL,"physics_dt_s":DT,"policy_dt_s":STEP,"seeds":a.seeds,"methods":a.methods,"scenes":a.scenes,"scope":"known-layout oracle map, simulator pose and velocity, third-party proprioceptive PPO; no sensor-only or real-robot claim"},"trials":out},indent=2)+"\n")
    print("saved",a.output)
if __name__=="__main__":main()
