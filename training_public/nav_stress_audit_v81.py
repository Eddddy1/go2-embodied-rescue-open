# SPDX-License-Identifier: Apache-2.0
"""Paired layout-level shift and method comparisons from native receipts."""
import argparse,gzip,json
from pathlib import Path
from training_public import nav_stress_v79 as v
def risk(x):return x['status'] in ('FALL','OUT_OF_BOUNDS','OBSTACLE_CONTACT')
def compare(a,b):
    keys=sorted(a)
    if set(a)!=set(b):raise ValueError('unmatched')
    return dict(n=len(keys),goal_win=[k for k in keys if b[k]['success'] and not a[k]['success']],goal_loss=[k for k in keys if a[k]['success'] and not b[k]['success']],risk_new=[k for k in keys if risk(b[k]) and not risk(a[k])],risk_removed=[k for k in keys if risk(a[k]) and not risk(b[k])])
def audit(root):
    rows={d:json.loads(gzip.decompress((root/(d+'.json.gz')).read_bytes())) for d in v.DOMAINS}
    indexed={d:{m:{x['layout_seed']:x for x in rr if x['mode']==m} for m in v.MODES} for d,rr in rows.items()}
    return dict(shift={m:{d:compare(indexed['nominal'][m],indexed[d][m]) for d in ('stress','extreme')} for m in v.MODES},method={d:{m:compare(indexed[d]['memory_cost'],indexed[d][m]) for m in ('align','align_speed')} for d in v.DOMAINS},geometry=[dict(seed=x['layout_seed'],family=x['family'],old_path=x['oracle_grid_path_m'],clearance55_path=x['offline_clearance_path_m']) for x in rows['nominal'] if x['mode']=='heuristic'])
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();(a.root/'audit.json').write_text(json.dumps(audit(a.root),indent=2)+'\n')
if __name__=='__main__':main()
