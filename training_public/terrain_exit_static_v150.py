# SPDX-License-Identifier: Apache-2.0
"""Static FL exit endpoint feasibility from actual 9cm rejection snapshots."""
import argparse,json,lzma
from pathlib import Path
import numpy as np
import mujoco as mj
from training_public.terrain_higher_fixture_v147 import fixture,NINE
from training_public.terrain_ssqp_common_v118 import plant,packhash
from training_public.terrain_leg_clearance_v130 import limb_ids,ik
import training_public.terrain_ssqp_strip_v127 as strip

def audit(p,cache):
    out=[]
    for f in sorted(p.glob("*.json.xz")):
        r=json.loads(lzma.decompress(f.read_bytes()))
        if r["variant"]!="region" or r["status"]!="SUPPORT_TRANSFER_REJECT" or r["steps"]!=2100:continue
        a=np.load(p/r["all_leg_trace_file"]);raw=a["raw_aabb"][...,0];b=a["raw_aabb"][...,1];dist=np.where(b>0,b,raw)
        st=(a["steps"]-1)//12;ix=np.where((st>=166)&(st<=179))[0];j=ix[np.argmin(dist[ix,0,0])]
        step=int(a["steps"][j]);s=next((x for x in r["end_state_history"] if x["step"]==step),None)
        if s is None:continue
        with fixture(NINE):
            m,d,*_=plant(cache,r["domain"],r["seed"],r["pose"],scene_xml=strip.STRIP_SCENE)
        actual=np.asarray(s["integration"]);mj.mj_setState(m,d,actual,mj.mjtState.mjSTATE_INTEGRATION)
        check=np.zeros_like(actual);mj.mj_getState(m,d,check,mj.mjtState.mjSTATE_INTEGRATION)
        assert packhash(check)==s["sha"]
        mj.mj_forward(m,d);foot,*_=limb_ids(m,"FL");center=d.geom_xpos[foot].copy()
        assert np.max(abs(center-a["feet"][j,0]))<1e-9
        rows=[]
        # Same actual root (not a hypothetical moved root). Evaluate
        # existing desired target and nearby actual endpoint hypotheses,
        # no dynamic success assertion.
        for x in (1.312,1.322,1.332,1.352,1.372):
            for mode,z in (("nominal_sphere_floor",.022),("observed_height",float(center[2]))):
                dc=mj.MjData(m);dc.qpos[:]=np.asarray(s["qpos"]);dc.qvel[:]=0.
                q=ik(m,dc,"FL",[x,center[1],z])
                rows.append(dict(x=x,mode=mode,qualified=bool(q["error_m"]<=.003 and q["min_nonfoot_strip_clearance_m"]>=.005 and q["min_nonfoot_ground_clearance_m"]>=0. and q["min_strip_clearance_m"]>=.005),result=q))
        out.append(dict(split=r["split"],domain=r["domain"],seed=r["seed"],pose=r["pose"],step=step,state_sha=s["sha"],actual_foot_center=center.tolist(),
                        actual_nonfoot_min_m=float(dist[j,0,0]),root=s["qpos"][:3],samples=rows))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);ap.add_argument("--cache",type=Path,required=True);a=ap.parse_args()
    q=audit(a.evidence,a.cache.resolve());(a.evidence/"exit_static_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    print("static",len(q),sum(len(x["samples"]) for x in q),sum(s["result"]["forward_calls"] for x in q for s in x["samples"]),sum(s["result"]["distance_queries"] for x in q for s in x["samples"]))
    for mode in ("nominal_sphere_floor","observed_height"):
        for x in (1.312,1.322,1.332,1.352,1.372):
            z=[s for r in q for s in r["samples"] if s["mode"]==mode and s["x"]==x]
            print(mode,x,sum(s["qualified"] for s in z),len(z),min((s["result"]["min_nonfoot_strip_clearance_m"] for s in z),default=None),max((s["result"]["error_m"] for s in z),default=None))
if __name__=="__main__":main()
