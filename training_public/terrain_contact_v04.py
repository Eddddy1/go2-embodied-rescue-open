# SPDX-License-Identifier: Apache-2.0
"""Contact-point diagnostic measurements and baseline event traces, MuJoCo only."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import STEP
from training_public.terrain_v03 import MultiTerrainEnv,MODES

LEGS=("FL","FR","RL","RR")
class ContactProbe:
    def __init__(self,env):
        self.env=env
        m=env.model
        self.foot_ids={mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,leg):i for i,leg in enumerate(LEGS)}
        if len(self.foot_ids)!=4 or -1 in self.foot_ids:raise ValueError("foot geometry contract mismatch")
        self.ground_ids=set(int(x) for x in env.ground_ids)
        self.jac=np.zeros((3,m.nv))
        self.force=np.zeros(6)
    def sample(self):
        e=self.env;m,d=e.model,e.data
        load=np.zeros(4);slip=np.zeros(4);nonfoot=0.;max_slip=0.
        self.terrain_nonfoot=0.;self.terrain_foot_load=np.zeros(4);self.leg_nonfoot=np.zeros(4)
        for i in range(d.ncon):
            c=d.contact[i];g1,g2=int(c.geom1),int(c.geom2)
            if g1 in self.ground_ids and g2 not in self.ground_ids:rg=g2;ground=g1
            elif g2 in self.ground_ids and g1 not in self.ground_ids:rg=g1;ground=g2
            else:continue
            body=int(m.geom_bodyid[rg])
            if body==0:continue
            mujoco.mj_contactForce(m,d,i,self.force)
            f=max(0.,float(self.force[0]))
            if rg in self.foot_ids:
                index=self.foot_ids[rg];load[index]+=f
                if ground!=e.floor_id:self.terrain_foot_load[index]+=f
                if f>5.:
                    # Linear velocity at actual robot-side world contact point,
                    # projected into the tangent plane of the static terrain contact.
                    mujoco.mj_jac(m,d,self.jac,None,c.pos,body)
                    v=self.jac@d.qvel;n=np.asarray(c.frame[:3]);t=v-n*float(v@n)
                    s=float(np.linalg.norm(t));slip[index]=max(slip[index],s);max_slip=max(max_slip,s)
            else:
                nonfoot+=f
                body_name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,body) or ""
                if body_name[:2] in LEGS:self.leg_nonfoot[LEGS.index(body_name[:2])]+=f
                if ground!=e.floor_id:self.terrain_nonfoot+=f
        return load,slip,float(nonfoot),float(max_slip)

def row_sample(env,probe,command):
    load,slip,nonfoot,max_slip=probe.sample()
    d=env.data;R=d.xmat[env.base].reshape(3,3)
    v=R.T@d.qvel[:3];pitch=math.asin(np.clip(-R[2,0],-1.,1.))
    roll=math.atan2(R[2,1],R[2,2])
    result={"step":env.t,"time_s":env.t*STEP,"x_m":float(d.qpos[0]),"y_m":float(d.qpos[1]),"z_m":float(d.qpos[2]),
            "roll_rad":roll,"pitch_rad":pitch,"upright":float(R[2,2]),"command_vx_m_s":float(command),"body_vx_m_s":float(v[0]),
            "vx_deficit_m_s":float(command-v[0]),"max_slip_m_s":max_slip,"nonfoot_normal_force_n":nonfoot,
            "loaded_feet":int(np.sum(load>5.)),"terrain_nonfoot_force_n":probe.terrain_nonfoot,"terrain_foot_load_n":float(np.sum(probe.terrain_foot_load))}
    for i,leg in enumerate(LEGS):
        result[leg+"_load_n"]=float(load[i]);result[leg+"_slip_m_s"]=float(slip[i])
    return result

def diagnose(cache,out):
    c=json.loads((ROOT/"training_public/terrain_v03.json").read_text())
    out.mkdir(parents=True,exist_ok=False)
    summaries=[];trace_rows=[]
    thresholds={"slip":(.25,3),"tilt":(.85,3),"nonfoot":(5.,1),"tracking":(.25,10)}
    for mode in MODES:
        env=MultiTerrainEnv(cache,mode);probe=ContactProbe(env)
        for seed in c["test"][mode]:
            env.reset(seed=seed);events={};duration={key:0 for key in thresholds};rows=[];approach_events={};approach_duration={key:0 for key in thresholds};first_terrain_contact=None;first_terrain_nonfoot=None
            while True:
                cmd=env.proprio()[0][6];_,_,term,trunc,info=env.step(np.zeros(15,np.float32))
                row=row_sample(env,probe,cmd);rows.append(row)
                conditions={"slip":row["max_slip_m_s"]>.25,"tilt":row["upright"]<.85,"nonfoot":row["nonfoot_normal_force_n"]>5.,
                            "tracking":row["vx_deficit_m_s"]>.25}
                for k,active in conditions.items():
                    duration[k]=duration[k]+1 if active and env.t>25 else 0
                    if duration[k]>=thresholds[k][1] and k not in events:
                        # Onset of first sustained episode, not the confirmation frame.
                        r=rows[-thresholds[k][1]];events[k]={"step":r["step"],"time_s":r["time_s"],"x_m":r["x_m"],
                            "max_slip_m_s":r["max_slip_m_s"],"upright":r["upright"],"nonfoot_normal_force_n":r["nonfoot_normal_force_n"],"vx_deficit_m_s":r["vx_deficit_m_s"]}
                # Additional predeclared approach window excludes the launch acceleration.
                if row["terrain_foot_load_n"]>5. and first_terrain_contact is None:first_terrain_contact=row.copy()
                if row["terrain_nonfoot_force_n"]>5. and first_terrain_nonfoot is None:first_terrain_nonfoot=row.copy()
                for k,active in conditions.items():
                    approach_duration[k]=approach_duration[k]+1 if active and row["x_m"]>=.55 else 0
                    if approach_duration[k]>=thresholds[k][1] and k not in approach_events:
                        approach_events[k]=rows[-thresholds[k][1]].copy()
                if term or trunc:break
            order=sorted(events,key=lambda k:(events[k]["step"],k))
            tail=rows[max(25,len(rows)-60):max(26,len(rows)-10)]
            summaries.append({"mode":mode,"seed":seed,**info,"events":events,"first_event":order[0] if order else None,
                              "approach_events":approach_events,"first_terrain_foot_contact":first_terrain_contact,
                              "first_terrain_nonfoot_contact":first_terrain_nonfoot,
                              "preterminal_1s":{"mean_slip_m_s":float(np.mean([r["max_slip_m_s"] for r in tail])),
                               "mean_nonfoot_force_n":float(np.mean([r["nonfoot_normal_force_n"] for r in tail])),
                               "mean_terrain_nonfoot_force_n":float(np.mean([r["terrain_nonfoot_force_n"] for r in tail])),
                               "mean_vx_deficit_m_s":float(np.mean([r["vx_deficit_m_s"] for r in tail])),
                               "min_upright":float(min(r["upright"] for r in tail))},
                              "max_slip_m_s":max(r["max_slip_m_s"] for r in rows),"max_nonfoot_force_n":max(r["nonfoot_normal_force_n"] for r in rows),
                              "min_upright":min(r["upright"] for r in rows),"mean_vx_deficit_m_s":float(np.mean([r["vx_deficit_m_s"] for r in rows if r["step"]>25]))})
            trace_rows.extend({"mode":mode,"seed":seed,**r} for r in rows)
            print(mode,seed,info["status"],order,flush=True)
    (out/"diagnostics.json").write_text(json.dumps({"scope":"observational sample at 50 Hz; contact-point Jacobian velocity tangent to static ground; descriptive, not causal",
        "seeds":c["test"],"thresholds":thresholds,"ignore_startup_updates":25,"trials":summaries},indent=2)+"\n")
    with (out/"contact_traces.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(trace_rows[0]));w.writeheader();w.writerows(trace_rows)
    return summaries

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();diagnose(ensure_assets(a.cache),a.output)
