# SPDX-License-Identifier: Apache-2.0
"""Separate static target-envelope audit, no native integration."""
import argparse,json,lzma,math
from pathlib import Path
import numpy as np
import mujoco as mj
from training_public.terrain_higher_fixture_v147 import fixture,NINE
from training_public.terrain_ssqp_common_v118 import plant,packhash
from training_public.terrain_leg_clearance_v130 import limb_ids,ik
import training_public.terrain_ssqp_strip_v127 as strip

def audit(p,cache):
    ss=json.loads((p/"exit_static_summary.json").read_text())
    common=[x for x in (1.312,1.322,1.332,1.352,1.372) if all(all(y["qualified"] for y in r["samples"] if y["x"]==x) for r in ss)]
    if not common:return dict(common=None,derived=None,checks=[])
    actual=min(common);lag=max(1.332-r["actual_foot_center"][0] for r in ss)
    # Tested 2cm endpoint grid, use smallest point above common actual
    # clearance target plus the observed desired-versus-real center lag.
    desired=round(1.332+math.ceil((actual+lag-1.332)/.02)*.02,6)
    checks=[]
    for r in ss:
        f=p/f'{r["split"]}_{r["seed"]}_{r["pose"]}_region.json.xz'
        rr=json.loads(lzma.decompress(f.read_bytes()));hist=rr["end_state_history"]
        with fixture(NINE):m,d,*_=plant(cache,r["domain"],r["seed"],r["pose"],scene_xml=strip.STRIP_SCENE)
        foot,*_=limb_ids(m,"FL")
        for label,s in (("earliest_ring",hist[0]),("actual_min",next(x for x in hist if x["step"]==r["step"]))):
            z=np.asarray(s["integration"]);mj.mj_setState(m,d,z,mj.mjtState.mjSTATE_INTEGRATION);v=np.zeros_like(z);mj.mj_getState(m,d,v,mj.mjtState.mjSTATE_INTEGRATION)
            assert packhash(v)==s["sha"];mj.mj_forward(m,d);center=d.geom_xpos[foot].copy()
            for x in (actual,desired):
                for mode,h in (("nominal",.022),("observed",float(center[2]))):
                    dc=mj.MjData(m);dc.qpos[:]=np.asarray(s["qpos"]);dc.qvel[:]=0.
                    q=ik(m,dc,"FL",[x,center[1],h])
                    checks.append(dict(seed=r["seed"],pose=r["pose"],split=r["split"],step=s["step"],state_sha=s["sha"],root_label=label,
                                x=x,mode=mode,qualified=bool(q["error_m"]<=.003 and q["min_nonfoot_strip_clearance_m"]>=.005 and q["min_nonfoot_ground_clearance_m"]>=0. and q["min_strip_clearance_m"]>=.005),result=q))
    return dict(common=actual,observed_lag_m=lag,derived=desired,checks=checks)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);ap.add_argument("--cache",type=Path,required=True);a=ap.parse_args()
    q=audit(a.evidence,a.cache.resolve());(a.evidence/"exit_target_static.json").write_text(json.dumps(q,indent=2)+"\n")
    print("derived",q["common"],q["observed_lag_m"],q["derived"],"checks",len(q["checks"]),"forwards",sum(s["result"]["forward_calls"] for s in q["checks"]),"queries",sum(s["result"]["distance_queries"] for s in q["checks"]))
    for label in ("earliest_ring","actual_min"):
        for x in (q["common"],q["derived"]):
            z=[s for s in q["checks"] if s["root_label"]==label and s["x"]==x]
            print(label,x,sum(s["qualified"] for s in z),len(z),min(s["result"]["min_nonfoot_strip_clearance_m"] for s in z),max(s["result"]["error_m"] for s in z))
if __name__=="__main__":main()
