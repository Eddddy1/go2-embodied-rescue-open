# SPDX-License-Identifier: Apache-2.0
"""Matched flat command probes; estimated odometry and native terminal receipt."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from training_public import nav_v01 as old,nav_v03 as v3
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets
SEEDS=(67101,67102,67103)
COMMANDS=((0.,0.,.4),(0.,0.,.6),(0.,0.,.8),(.4,0.,0.),(.48,0.,0.),(.55,0.,0.),(.48,0.,.2),(.48,0.,.4),(.48,0.,.6))
def native(job):
    cache,seed,command=job;torch.set_num_threads(1);cache=Path(cache)
    name='v67_probe_'+str(seed)+'_'+('_'.join(str(int(x*100)) for x in command))
    goal=np.array([3.8,0.]);m=v3.model_scene(cache,name,np.zeros((0,6)),goal);trace=[];receipt={}
    def policy(scan,pos,yaw,goal,cmd):
        trace.append([*pos,yaw]);return np.asarray(command)
    row=old.rollout(m,policy_session(cache),None,name,seed,'heuristic',goal_override=goal,start_offset_m=.1,initial_yaw_range=.1,timeout_s=5.,navigation_override=policy,physics_receipt=receipt)
    a=np.asarray(trace);d=a[11:,:2]-a[10:-1,:2];dyaw=np.diff(np.unwrap(a[10:,2]))
    row.update(command=command,**receipt,mean_speed_m_s=float(np.linalg.norm(d,axis=1).mean()*10),mean_yaw_rate_rad_s=float(dyaw.mean()*10),odom_trace=trace)
    return row
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();c=ensure_assets(a.cache)
    with ProcessPoolExecutor(max_workers=4) as pool:r=list(pool.map(native,[(str(c),s,v) for s in SEEDS for v in COMMANDS]))
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    for cmd in COMMANDS:
        rows=[x for x in r if tuple(x['command'])==cmd]
        print(cmd,np.mean([x['mean_speed_m_s'] for x in rows]),np.mean([x['mean_yaw_rate_rad_s'] for x in rows]),[x['status'] for x in rows],flush=True)
if __name__=='__main__':main()
