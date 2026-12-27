# SPDX-License-Identifier: Apache-2.0
"""Read-only external solver terrain API smoke, no native motion or solves."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from training_public.terrain_ssqp_flat_v115 import load_example,UPSTREAM

def audit(root):
    g=load_example(root);ssqpy=g["ssqpy"];terrain=ssqpy.model.terrain
    vals=[]
    for h in (0.,.05,.09,.13):
        plane=terrain.FlatTerrain(base_height=h);p=plane.at(1.,0.)
        assert abs(p.height-h)<1e-12
        assert np.allclose(p.normal,[0.,0.,1.])
        vals.append(dict(height=h,query_height=float(p.height),normal=np.asarray(p.normal).tolist(),t1=np.asarray(p.t1).tolist(),t2=np.asarray(p.t2).tolist()))
    # On the already-finalized upstream setup, test a per-contact plane
    # setter and restoration. This is an API acceptance check only;
    # not evidence of constraint values or solved contact feasibility.
    foot=g["foot_funcs"]["FL_foot"][0][1]
    foot.set_terrain(terrain.FlatTerrain(base_height=.05))
    foot.set_terrain(None)
    # Construct an independent bound, not add it to the finalized model.
    region=ssqpy.model.constraints.FrameTranslationBound(g["model"],"FL_foot",np.array([.80,-.25,-.05]),np.array([1.20,.25,.15]))
    region.set_lower_bound(np.array([.81,-.24,-.04]));region.set_upper_bound(np.array([1.19,.24,.14]));region.set_enabled(False);region.set_enabled(True)
    return dict(upstream=UPSTREAM,terrain_queries=vals,contact_setter_and_restore_accepted=True,unattached_translation_bound_constructed_and_updated=True,native_steps=0,mpc_solves=0,
        source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in ("python/model/terrain/Terrain.cpp","python/model/constraints/Constraints.cpp","python/model/Model.cpp")})

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=audit(a.upstream.resolve());a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(json.dumps(r,indent=2))
if __name__=="__main__":main()
