# SPDX-License-Identifier: Apache-2.0
"""Compare actual integrated contact receipts with cloned same-state geometry."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_ssqp_common_v118 import packhash

def read(p):
    return [json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob("*.json.xz"))]

def top_contacts(a):
    return [c for c in a if c["surface"]=="strip" and abs(c["normal"][2])>.8]

def audit(p):
    out=[]
    for r in read(p):
        if r["split"] not in ("sync","reference"):continue
        rows=r["contact_sync"];neg=[];all_err=[];post_error=[]
        for x in rows:
            assert packhash(x["pre_integration"])==x["pre"]["state_sha"]
            assert packhash(x["post_integration"])==x["post"]["state_sha"]
            actual=top_contacts(x["actual_evaluation_contacts"]);pre=top_contacts(x["pre"]["contacts"]);post=top_contacts(x["post"]["contacts"])
            if actual and pre:
                all_err.append(abs(actual[0]["dist"]-pre[0]["dist"]))
            if actual and post:post_error.append(abs(actual[0]["dist"]-post[0]["dist"]))
            load=sum(max(0.,c["force"][0]) for c in actual)
            if x["post"]["exact"]<0 and load<=0:
                neg.append(dict(step=x["step"],pre_exact=x["pre"]["exact"],post_exact=x["post"]["exact"],
                    actual_top=len(actual),pre_top=len(pre),post_top=len(post),
                    actual_contact_dist=[c["dist"] for c in actual],pre_contact_dist=[c["dist"] for c in pre],post_contact_dist=[c["dist"] for c in post],
                    real_load=load,clone_pre_load=sum(max(0.,c["force"][0]) for c in pre),clone_post_load=sum(max(0.,c["force"][0]) for c in post),
                    pre_velocity=x["pre"]["velocity"],post_velocity=x["post"]["velocity"],pre_center=x["pre"]["center"],post_center=x["post"]["center"]))
        out.append(dict(split=r["split"],domain=r["domain"],seed=r["seed"],pose=r["pose"],variant=r["variant"],status=r["status"],
            strict=r["qualified"],steps=r["steps"],n=len(rows),negative_with_zero_load=neg,
            actual_pre_contact_distance_max_error=max(all_err,default=None),actual_post_contact_distance_max_error=max(post_error,default=None),
            actual_pre_contact_pairs=len(all_err),actual_post_contact_pairs=len(post_error)))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);a=ap.parse_args()
    q=audit(a.evidence);(a.evidence/"sync_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for r in q:
        neg=r["negative_with_zero_load"]
        print(r["split"],r["domain"],r["pose"],r["variant"],r["strict"],r["n"],"negative zero",len(neg),
             "all post manifold",sum(n["post_top"]>0 for n in neg),"pre",sum(n["pre_top"]>0 for n in neg),
             "actual",sum(n["actual_top"]>0 for n in neg),"dist errors",r["actual_pre_contact_distance_max_error"],r["actual_post_contact_distance_max_error"])
        if neg:print("first/last",neg[0],neg[-1])
if __name__=="__main__":main()
