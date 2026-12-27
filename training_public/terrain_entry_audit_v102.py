# SPDX-License-Identifier: Apache-2.0
"""Posthoc stage attribution on locked v102 receipts; no additional simulation."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
from training_public.terrain_first_gap_v30 import FACE_X,FACE_REAR

def summarize(rows):
    base=[r for r in rows if r['arm']=='frozen'];other=[r for r in rows if r['arm']!='frozen'];assert [r['seed'] for r in base]==[r['seed'] for r in other]
    fail=[r for r in base if r['first_status']!='SUCCESS'];valid=[r for r in fail if r['numeric_valid']]
    def counts(z):return dict(Counter(str(r['first_measure']['phase_at_stop']) for r in z))
    def physical(r):
        z=r["first_measure"]["last"]
        return "before" if z["hi_x"]<FACE_X else "after" if z["lo_x"]>FACE_REAR else "overlap"
    def reduced(r):return dict(seed=r['seed'],domain=r['domain'],status=r['status'],numeric_valid=r['numeric_valid'],phase=r['first_measure']['phase_at_stop'],admitted=r['first_feedback']['entry_accepted'],physical_stage=physical(r),last=r['first_measure']['last'])
    return dict(scope='posthoc descriptive stage audit, no new native steps; v33 phase retained separately; physical stage from actual final body x envelope and original first-box faces',baseline_n=len(base),first_fail_raw=len(fail),first_fail_valid=len(valid),phase_counts_raw=counts(fail),phase_counts_valid=counts(valid),physical_counts_raw=dict(Counter(physical(r) for r in fail)),physical_counts_valid=dict(Counter(physical(r) for r in valid)),first_trace_exact_pairs=sum(a['first_trace_sha256']==b['first_trace_sha256'] for a,b in zip(base,other)),active_routes=[dict(seed=r['seed'],domain=r['domain'],status=r['status'],active_controls=r['entry']['active']) for r in other if r['entry']['active']],failures=[reduced(r) for r in fail])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=[x for p in sorted(a.out.glob('v102_*.json.xz')) for x in json.loads(lzma.decompress(p.read_bytes()))];(a.out/'v102_stage_audit.json').write_text(json.dumps(summarize(r),indent=2)+'\n')
