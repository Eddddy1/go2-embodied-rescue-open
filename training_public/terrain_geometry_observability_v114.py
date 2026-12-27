# SPDX-License-Identifier: Apache-2.0
"""Reset-only group visibility audit; no controller inputs changed.
All-group rays diagnose why a collision box is not visible to the frozen
height-scan channel. Not a new perception algorithm or motion experiment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,mujoco,torch
from training_public import terrain_geometry_factorial_v112 as t

def worker(task):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);e,setup=t.v27.make_course(cache,ref,seed,domain);setup=t.geometry(e,setup,arm)
    f=setup['factorial'];m,d=e.model,e.data;rows=[]
    for gid in f['box_ids']:
        xy=m.geom_pos[gid,:2];r={}
        for name,mask in [('reference',t.RAY_GROUP),('all_groups',np.ones(6,np.uint8))]:
            hit=np.array([-1],np.int32);dist=mujoco.mj_ray(m,d,np.r_[xy,2.],t.RAY_DOWN,mask,True,-1,hit)
            r[name]={'hit':int(hit[0]),'top_m':None if dist<0 else float(2.-dist)}
        rows.append(dict(box_id=gid,geom_group=int(m.geom_group[gid]),enabled=gid not in f['disabled_ids'],xy=xy.tolist(),**r))
    return dict(seed=seed,domain=domain,arm=arm,rows=rows,explicit_box_center_rays=4,physical_steps=0)
def summarize(rr):
    z=[r for q in rr for r in q['rows']];enabled=[r for r in z if r['enabled']];disabled=[r for r in z if not r['enabled']]
    def count(a):return dict(box_centers=len(a),reference_box_hit=sum(r['reference']['hit']==r['box_id'] for r in a),all_group_box_hit=sum(r['all_groups']['hit']==r['box_id'] for r in a))
    return dict(fixtures=len(rr),explicit_box_center_rays=sum(q['explicit_box_center_rays'] for q in rr),physical_steps=0,enabled=count(enabled),disabled=count(disabled),box_groups=sorted({r['geom_group'] for r in z}),reference_mask=t.RAY_GROUP.tolist())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=t.t.ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=3);a=p.parse_args();cache=t.t.ensure_assets(a.cache);ref=t.t.fetch_reference(cache/'rough_reference_v04')
    # Independent from motion seeds; diagnostics only.
    tasks=[(cache,ref,114800+20*i+j,d,arm) for i,d in enumerate(t.t.DOMAINS) for j in range(2) for arm in t.ARMS]
    with ProcessPoolExecutor(max_workers=a.workers) as p:rr=list(p.map(worker,tasks))
    t.c.o.write(a.out/'v114_visibility.json',dict(summary=summarize(rr),rows=rr))
