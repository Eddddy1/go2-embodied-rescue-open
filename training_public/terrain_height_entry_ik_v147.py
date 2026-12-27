# SPDX-License-Identifier: Apache-2.0
"""Static entry-stance geometry from actual 9cm native failure states."""
import argparse,json,lzma
from pathlib import Path
import numpy as np
import mujoco as mj
from training_public.terrain_higher_fixture_v147 import fixture,NINE
from training_public.terrain_ssqp_common_v118 import plant,packhash
from training_public.terrain_leg_clearance_v130 import limb_ids,ik
import training_public.terrain_ssqp_strip_v127 as strip

def audit(p,cache):
    rr=[]
    for f in sorted(p.glob("height*.json.xz")):
        r=json.loads(lzma.decompress(f.read_bytes()));assert r["status"]=="NONFOOT_CONTACT"
        with fixture(NINE):
            m,d,*_=plant(cache,r["domain"],r["seed"],r["pose"],scene_xml=strip.STRIP_SCENE)
        foot,_,_,_,_,_=limb_ids(m,"RL");hist=r["end_state_history"];assert len(hist)==24
        expected_x=float(r["stop_receipt"]["plan"]["RL_foot"]["target"][0])
        assert expected_x==.748
        rec=[]
        for s in (hist[0],hist[-1]):
            ar=np.asarray(s["integration"]);mj.mj_setState(m,d,ar,mj.mjtState.mjSTATE_INTEGRATION)
            check=np.zeros_like(ar);mj.mj_getState(m,d,check,mj.mjtState.mjSTATE_INTEGRATION)
            assert packhash(check)==s["sha"]
            mj.mj_forward(m,d)
            observed=d.geom_xpos[foot].copy();target_y=observed[1]
            for x in (expected_x,expected_x-.02,expected_x-.04,expected_x-.06):
                # Two interpretations of floor contact: ideal sphere tangent
                # to plane, and actual observed compliant compressed height.
                for mode,z in (("nominal_sphere_floor",.022),("observed_height",float(observed[2]))):
                    dc=mj.MjData(m);dc.qpos[:]=np.asarray(s["qpos"]);dc.qvel[:]=0.
                    q=ik(m,dc,"RL",[x,target_y,z])
                    rec.append(dict(step=s["step"],state_sha=s["sha"],root=s["qpos"][:3],observed=observed.tolist(),x=x,mode=mode,
                        qualified=bool(q["error_m"]<=.003 and q["min_nonfoot_strip_clearance_m"]>=.005 and q["min_nonfoot_ground_clearance_m"]>=0.),
                        result=q))
        rr.append(dict(domain=r["domain"],pose=r["pose"],variant=r["variant"],seed=r["seed"],stop_step=r["steps"],
                       actual_at_stop=r["stop_receipt"]["feet"][2],expected_stance_x=expected_x,samples=rec))
    return rr

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);ap.add_argument("--cache",type=Path,required=True);a=ap.parse_args()
    q=audit(a.evidence,a.cache.resolve());(a.evidence/"height_entry_ik.json").write_text(json.dumps(q,indent=2)+"\n")
    print("static",len(q),sum(len(r["samples"]) for r in q),"forwards",sum(x["result"]["forward_calls"] for r in q for x in r["samples"]),"queries",sum(x["result"]["distance_queries"] for r in q for x in r["samples"]))
    for mode in ("nominal_sphere_floor","observed_height"):
        for off in (0,.02,.04,.06):
            a=[x for r in q for x in r["samples"] if x["mode"]==mode and abs(x["x"]-(.748-off))<1e-8]
            print(mode,off,"qualified",sum(x["qualified"] for x in a),len(a),"minimum_nonfoot",min(x["result"]["min_nonfoot_strip_clearance_m"] for x in a),"maxerr",max(x["result"]["error_m"] for x in a))
if __name__=="__main__":main()
