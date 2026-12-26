# SPDX-License-Identifier: Apache-2.0
"""Audited replay of original oscillator heldout arms, same seeds/weights."""
import argparse,fcntl,json,lzma,gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,gymnasium as gym
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_direct_gait_v20 as v
from training_public.terrain_direct_distill_v20 import AuditProbe
class PhaseAuditProbe(AuditProbe):
    kp=32.;kd=.8
class Env(v.Env):
    def __init__(self,cache,path):
        gym.Env.__init__(self);self.rank=0;self.workers=1;self.stage=0;self.prefix_failures=[]
        with (Path(cache)/'.v13_gap_build.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);self.e=PhaseAuditProbe(cache,'fixed',path)
        self.action_space=spaces.Box(-1,1,(v.ACT,),np.float32);self.observation_space=spaces.Box(-10,10,(v.DIM,),np.float32)
def one(item):
    cache,path,split,stage,arm,seed,expected=item
    import torch
    torch.set_num_threads(1);env=Env(cache,path);o=env.begin(seed,stage);e=env.e
    if o is None:st=env.onset;progress=0.;pairs=0
    else:
        actor=v.load_actor(ROOT/'models/terrain_direct_gait_v20.npz') if arm=='learned' else lambda o:np.zeros(12,np.float32)
        while True:
            o,r,t,u,i=env.step(actor(o))
            if t or u:break
        st=i['status'];progress=i['progress_m'];pairs=i['step_pairs']
    r=dict(split=split,stage=stage,arm=arm,seed=seed,status=st,progress_m=progress,pairs=pairs,expected_status=expected['status'],expected_progress_m=expected['progress_m'],expected_pairs=expected['step_pairs'],native_substeps=e.substeps,audited_native_substeps=e.audited_substeps,max_normal_force_N=e.max_normal,warning_count=e.warning_count,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,matched=st==expected['status'] and progress==expected['progress_m'] and pairs==expected['step_pairs'])
    return r
def run(cache,path,out,workers):
    source=json.loads(lzma.decompress((ROOT/'evidence/terrain_direct_gait_v20.json.xz').read_bytes()))
    items=[(cache,path,sp,int(st),arm,r['seed'],r) for sp in ('validation','test') for st,q in source[sp].items() for arm in ('analytic','learned') for r in q[arm]['trials']]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(one,items))
    rep=dict(scope='same locked original v20 oscillator eval replay, additional 2ms aggregate normal-force and warning/nonfinite guard; not audit of training',n=len(rows),matched=sum(r['matched'] for r in rows),max_normal_force_N=max(r['max_normal_force_N'] for r in rows),warnings=sum(r['warning_count'] for r in rows),audited_native_substeps=sum(r['audited_native_substeps'] for r in rows),cases=rows)
    with gzip.open(out,'wt') as f:json.dump(rep,f)
    print({k:x for k,x in rep.items() if k!='cases'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output,a.workers)
