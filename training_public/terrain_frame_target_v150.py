# SPDX-License-Identifier: Apache-2.0
"""Actual SSQP foot-frame coordinates at static sphere-centre IK endpoints."""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from training_public.terrain_ssqp_flat_v115 import load_example

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);ap.add_argument("--upstream",type=Path,required=True);a=ap.parse_args()
    g=load_example(a.upstream.resolve())
    q=json.loads((a.evidence/"exit_static_summary.json").read_text());out=[]
    for r in q:
        f=a.evidence/f'{r["split"]}_{r["seed"]}_{r["pose"]}_region.json.xz';rr=json.loads(lzma.decompress(f.read_bytes()))
        s=next(x for x in rr["end_state_history"] if x["step"]==r["step"])
        for x in r["samples"]:
            if x["x"] not in (1.352,1.372):continue
            pos=np.asarray(s["qpos"]).copy()
            # FL is first three physical joint coordinates (verified by
            # plant contract in common_v118).
            pos[7:10]=x["result"]["leg_qpos"]
            st=g["mujoco_to_ssqp_state"](np.r_[pos,np.zeros(18)])
            frame=np.asarray(g["model"].forwardKinematics(st[:19],"FL_foot")[0])
            actual=np.asarray(x["result"]["actual"])
            out.append(dict(seed=r["seed"],pose=r["pose"],split=r["split"],step=r["step"],mode=x["mode"],target_center_x=x["x"],
                            sphere_center=actual.tolist(),ssqp_frame=frame.tolist(),frame_minus_sphere=(frame-actual).tolist()))
    (a.evidence/"frame_target_static.json").write_text(json.dumps(out,indent=2)+"\n")
    print("static SSQP FK",len(out))
    for mode in ("nominal_sphere_floor","observed_height"):
        for tx in (1.352,1.372):
            z=[s for s in out if s["mode"]==mode and s["target_center_x"]==tx]
            for k in ("ssqp_frame","frame_minus_sphere"):
                p=np.asarray([r[k] for r in z]);print(mode,tx,k,"min",p.min(0),"max",p.max(0))
if __name__=="__main__":main()
