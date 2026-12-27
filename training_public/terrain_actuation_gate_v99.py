# SPDX-License-Identifier: Apache-2.0
"""Independent capability-retention decision for v99. Fixed before v99 starts."""
import argparse,json,lzma
from pathlib import Path
from training_public.terrain_actuation_v97 import summarize

def gate(summary):
    table=summary['table'];conditions={};gains={}
    for key,q in table.items():
        b,c=q['frozen'],q['measured_lead'];g=float(key.rsplit('/',1)[1]);conditions[key]={'domain_success_nonregression':c['success']>=b['success'],'risk_nonregression':all(c[m]<=b[m] for m in ('falls','exits','contacts')),'numeric_nonregression':c['valid']>=b['valid'],'nominal_pair_retention':g!=1. or c['success_lost']==0}
        if g!=1.:gains[g]=gains.get(g,0)+c['success']-b['success']
    qualified=bool(all(all(z.values()) for z in conditions.values()) and all(gains.get(g,0)>=1 for g in (.7,.85)))
    return dict(scope='No truth-gain oracle eligible. Require >=1 additional full goal at both degraded gains, per-domain success/risk/numeric nonregression, and every nominal matched success retained.',conditions=conditions,degraded_net_goals={str(g):n for g,n in gains.items()},qualified=qualified,promoted=False)

def run(out):
    rows=[r for p in sorted(out.glob('v99_*.json.xz')) for r in json.loads(lzma.decompress(p.read_bytes()))];d=gate(summarize(rows,'v99'));(out/'v99_decision.json').write_text(json.dumps(d,indent=2)+'\n');return d
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(run(a.out))
