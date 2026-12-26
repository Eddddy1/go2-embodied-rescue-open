# SPDX-License-Identifier: Apache-2.0
"""Aggregate archived native route outcomes and controller decision counts."""
import argparse,gzip,json
from collections import Counter
from pathlib import Path
import numpy as np
from training_public.nav_motion_v67 import MODES,GROUPS
def audit(root):
    out={}
    for g in GROUPS:
        rows=json.loads(gzip.decompress((root/(g+'.json.gz')).read_bytes()));out[g]={}
        for mode in MODES:
            cohort=[r for r in rows if r['mode']==mode]
            failed=[r for r in cohort if r['status']=='TIMEOUT'];counts=Counter()
            for r in failed:counts.update(r.get('planner',{}).get('counts',{}))
            denominator=sum(counts.values());out[g][mode]=dict(
                goals_by_family={str(i):sum(r['success'] for r in cohort if r['family']==i) for i in range(4)},
                unsafe_by_family={str(i):sum(r['status'] in ('FALL','OBSTACLE_CONTACT','OUT_OF_BOUNDS') for r in cohort if r['family']==i) for i in range(4)},
                timeout_n=len(failed),timeout_counts=dict(counts),timeout_blocked_fraction=counts['blocked']/denominator if denominator else None,
                mean_odom_xy_error_m=float(np.mean([r['odometry_xy_error_m'] for r in cohort])),
                mean_goal_error_m=float(np.mean([r['goal_error_m'] for r in cohort])))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    (a.root/'audit.json').write_text(json.dumps(audit(a.root),indent=2)+'\n')
if __name__=='__main__':main()
