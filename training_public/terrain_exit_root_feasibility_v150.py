# SPDX-License-Identifier: Apache-2.0
"""Static four-leg inverse-kinematic feasibility under hypothetical root shift.
All other observed foot centers stay fixed in world coordinates. No dynamics,
force balance, contact/load guarantee, or physical success is implied.
"""
import argparse,json,lzma
from pathlib import Path
import numpy as np
import mujoco as mj
from training_public.terrain_higher_fixture_v147 import fixture,NINE
from training_public.terrain_ssqp_common_v118 import plant,packhash
from training_public.terrain_leg_clearance_v130 import limb_ids,ik
import training_public.terrain_ssqp_strip_v127 as strip

LEGS=("FL","FR","RL","RR")
def audit(p,cache):
    sel=json.loads((p/"exit_target_static.json").read_text())
    source=json.loads((p/"exit_static_summary.json").read_text())
    checks=[]
    for r in source:
        f=p/f'{r["split"]}_{r["seed"]}_{r["pose"]}_region.json.xz';rr=json.loads(lzma.decompress(f.read_bytes()))
        s=next(x for x in rr["end_state_history"] if x["step"]==r["step"])
        with fixture(NINE):m,d,*_=plant(cache,r["domain"],r["seed"],r["pose"],scene_xml=strip.STRIP_SCENE)
        actual=np.asarray(s["integration"]);mj.mj_setState(m,d,actual,mj.mjtState.mjSTATE_INTEGRATION)
        z=np.zeros_like(actual);mj.mj_getState(m,d,z,mj.mjtState.mjSTATE_INTEGRATION);assert packhash(z)==s["sha"]
        mj.mj_forward(m,d);foot=[limb_ids(m,n)[0] for n in LEGS];targets=d.geom_xpos[foot].copy()
        # Hypothetical root shifts selected around measured 25.4mm lag,
        # not simulated body actions. Other foot world centers fixed.
        for dx in (0.,.02,.04):
            for tx in (sel["common"],1.372,sel["derived"]):
                dc=mj.MjData(m);dc.qpos[:]=np.asarray(s["qpos"]);dc.qpos[0]+=dx;dc.qvel[:]=0.
                rows={}
                for j,n in enumerate(LEGS):
                    target=targets[j].copy()
                    if j==0:target[0]=tx;target[2]=.022
                    rows[n]=ik(m,dc,n,target)
                mins=[x["min_nonfoot_strip_clearance_m"] for x in rows.values()]
                err=[x["error_m"] for x in rows.values()]
                ground=[x["min_nonfoot_ground_clearance_m"] for x in rows.values()]
                checks.append(dict(split=r["split"],seed=r["seed"],pose=r["pose"],step=r["step"],state_sha=s["sha"],
                    root_shift_x=dx,exit_target_x=tx,all_ik_qualified=bool(max(err)<=.003 and min(mins)>=.005 and min(ground)>=0. and rows["FL"]["min_strip_clearance_m"]>=.005),
                    max_ik_error=max(err),min_nonfoot_strip=min(mins),min_nonfoot_ground=min(ground),legs=rows))
    return checks

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);ap.add_argument("--cache",type=Path,required=True);a=ap.parse_args()
    q=audit(a.evidence,a.cache.resolve());(a.evidence/"exit_root_static.json.xz").write_bytes(lzma.compress((json.dumps(q,indent=2)+"\n").encode(),preset=3))
    print("checks",len(q),"leg IK",4*len(q),"forward_calls",sum(v["forward_calls"] for r in q for v in r["legs"].values()),"queries",sum(v["distance_queries"] for r in q for v in r["legs"].values()))
    for dx in (0.,.02,.04):
        for x in sorted({r["exit_target_x"] for r in q}):
            a=[r for r in q if r["root_shift_x"]==dx and r["exit_target_x"]==x]
            print(dx,x,sum(r["all_ik_qualified"] for r in a),len(a),min(r["min_nonfoot_strip"] for r in a),max(r["max_ik_error"] for r in a))
if __name__=="__main__":main()
