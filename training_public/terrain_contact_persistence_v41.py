# SPDX-License-Identifier: Apache-2.0
"""Supplementary persistence forecast diagnostic; no selection or training."""
import argparse,json
from pathlib import Path
import numpy as np
from training_public import terrain_contact_ranker_v41 as v
def run(root):
    out={}
    for split in v.SEEDS:
        groups=v.b.unpack(root/split);counts=np.zeros(3);tp=np.zeros(3);fp=np.zeros(3);fn=np.zeros(3);mae=np.zeros(5);den=np.zeros(5)
        for g in groups:
            init=g["branches"][0]["state"][0];load=init[v.LOAD]>np.log1p(5)
            _,_,c,cm,r,rm=v.targets(g)
            for k in range(3):
                sl=slice(4*k,4*k+4);mask=cm[:,sl]>0;t=c[:,sl]>0;p=np.broadcast_to(load,t.shape)
                counts[k]+=mask.sum();tp[k]+=np.sum(mask&t&p);fp[k]+=np.sum(mask&~t&p);fn[k]+=np.sum(mask&t&~p)
            pred=np.array([init[19]*v.H*.02/.10,float(np.mean((g["previous"][-1]-init[7:19])**2)**.5)/.20,np.max(np.abs(init[39:41]))/.8,init[41],np.max(init[v.SLIP])/.5])
            mae+=(np.abs(r-pred)*rm).sum(0);den+=rm.sum(0)
        out[split]={"contact_f1":[float(2*a/(2*a+b+c)) if (a+b+c)>0 else None for a,b,c in zip(tp,fp,fn)],"contact_counts":counts.astype(int).tolist(),"regression_mae_SI":[float(a/b*s) if b else None for a,b,s in zip(mae,den,(.10,.20,.8,1.,.5))]}
    (root/"persistence.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);a=p.parse_args();run(a.archive)
