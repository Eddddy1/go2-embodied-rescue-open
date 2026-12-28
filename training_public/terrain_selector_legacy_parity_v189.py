# SPDX-License-Identifier: Apache-2.0
"""Check opt-in selector leaves the original no-options entrypoint intact.
The caller extracts the parent commit's pinned original source. No copied
third-party controller and no default policy change.
"""
import argparse,hashlib,json
from pathlib import Path
import training_public.terrain_ssqp_strip_v127 as current

LEGACY_SOURCE_SHA="4816cf8e9c3457a527205b191407f04bd2bd8365dc737ee5777b2fc3c015c313" # Filled below from the frozen parent checkout.
SEED=18990

def stable(r):
    # Wall time is inherently noisy; all physical and numerical state remains.
    rows=[]
    for s in r["solves"]:rows.append({k:v for k,v in s.items() if k!="seconds"})
    return r|{"solves":rows}

def main():
    p=argparse.ArgumentParser()
    for n in ("legacy_source","upstream","cache","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();source=a.legacy_source.read_bytes()
    sha=hashlib.sha256(source).hexdigest()
    if sha!=LEGACY_SOURCE_SHA:raise RuntimeError("not the frozen original source")
    ns={"__name__":"frozen_strip_v127"};exec(compile(source,str(a.legacy_source),"exec"),ns)
    args=(a.upstream.resolve(),a.cache.resolve(),"legacy-parity","nominal",SEED,"mpc_nominal","oracle_region")
    old=ns["run_one"](args);new=current.run_one(args)
    canonical=lambda r:json.dumps(stable(r),sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    old_sha=hashlib.sha256(canonical(old)).hexdigest();new_sha=hashlib.sha256(canonical(new)).hexdigest()
    assert old_sha==new_sha,(old_sha,new_sha)
    assert "local_selector_v188" not in new and "options" not in new
    data=dict(label="separate legacy no-options diagnostic",seed=SEED,legacy_source_sha256=sha,old_stable_sha256=old_sha,new_stable_sha256=new_sha,
       actual_attempts=2,native_steps=old["steps"]+new["steps"],numerical_valid=int(old["numeric_valid"])+int(new["numeric_valid"]),
       old=old,new=new,excluding_only="solves[*].seconds")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in data.items() if k not in ("old","new")})
if __name__=="__main__":main()
