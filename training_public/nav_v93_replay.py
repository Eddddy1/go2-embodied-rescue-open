# SPDX-License-Identifier: Apache-2.0
"""Re-render previously measured v87 pair; not a fresh evaluation seed."""
import argparse,json
from pathlib import Path
import numpy as np
from training_public import nav_drift_v85 as r
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=r.ensure_assets(a.cache);rows=[]
    ls=85001;rs=ls+1200;boxes,goal,kind=r.family(ls)
    for mode in r.MODES:
        model=r.v3.model_scene(cache,f'replay_{mode}',np.c_[boxes,np.zeros(len(boxes))],goal)
        tracker=r.v82.CensorTracker(mode);wrapper=r.Drift(tracker,False,r.drift_sign(ls));receipt={}
        row=r.old.rollout(model,r.policy_session(cache),None,f'replay_{mode}',rs,'heuristic',video=a.out/f'{mode}.mp4',goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,timeout_s=38.,range_noise_m=.08,range_dropout=.20,navigation_override=wrapper,physics_receipt=receipt)
        row.update(mode=mode,layout_seed=ls,domain='extreme',**receipt);rows.append(row);print(row,flush=True)
    (a.out/'replay_receipt.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
