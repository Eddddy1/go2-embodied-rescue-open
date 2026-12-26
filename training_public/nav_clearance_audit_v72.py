# SPDX-License-Identifier: Apache-2.0
"""Offline geometric feasibility and guard-reason audit (not runtime input)."""
import argparse,gzip,json
from pathlib import Path
from training_public import nav_clearance_v70 as v
RADII=(.43,.48,.50,.55,.60)
def audit(root):
    out={}
    for group,seeds in v.GROUPS.items():
        rows=json.loads(gzip.decompress((root/(group+'.json.gz')).read_bytes()))
        geometry=[]
        for seed in seeds:
            box,goal=v.v64.family(seed);start=v.v64.start_pose(seed+1200)
            geometry.append(dict(seed=seed,family=seed%4,radii={str(radius):v.offline_path(box,goal,start,radius) for radius in RADII}))
        out[group]={'geometry':geometry,'counts':{str(radius):sum(row['radii'][str(radius)] is not None for row in geometry) for radius in RADII},'results':v.summarize(rows)}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();(a.root/'audit.json').write_text(json.dumps(audit(a.root),indent=2)+'\n')
if __name__=='__main__':main()
