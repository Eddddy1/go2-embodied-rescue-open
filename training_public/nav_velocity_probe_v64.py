# SPDX-License-Identifier: Apache-2.0
"""Isolate frozen PPO low-speed tracking on fresh flat unobstructed native trials."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_v01 as old
from training_public import nav_v03 as v3
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
SPEEDS=(.18,.22,.30,.40,.48)
SEEDS=(64101,64102,64103)
def native(task):
    cache,seed,speed=task;torch.set_num_threads(1);cache=Path(cache);name=f'v64_probe_{seed}_{int(speed*100)}';goal=np.array([3.8,0.])
    m=v3.model_scene(cache,name,np.zeros((0,6)),goal);receipt={};trace=[]
    def policy(scan,pos,yaw,goal,cmd):
        trace.append(pos.tolist());return np.array([speed,0.,0.])
    r=old.rollout(m,policy_session(cache),None,name,seed,'heuristic',goal_override=goal,start_offset_m=.1,initial_yaw_range=.1,timeout_s=5.,navigation_override=policy,physics_receipt=receipt)
    xy=np.array(trace);n=len(xy);r.update(speed=speed,**receipt,measured_xy_after_1s_m=float(np.linalg.norm(xy[-1]-xy[10])) if n>10 else None,mean_measured_speed_after_1s_m_s=float(np.linalg.norm(xy[-1]-xy[10])/((n-11)*.1)) if n>11 else None,odom_trace=trace)
    return r
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    c=ensure_assets(a.cache)
    with ProcessPoolExecutor(max_workers=2) as pool:r=list(pool.map(native,[(str(c),s,v) for s in SEEDS for v in SPEEDS]))
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    for speed in SPEEDS:print(speed,[x['mean_measured_speed_after_1s_m_s'] for x in r if x['speed']==speed],flush=True)
if __name__=='__main__':main()
