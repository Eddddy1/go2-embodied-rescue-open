# SPDX-License-Identifier: Apache-2.0
"""Secondary pooled-empirical diagnostic of frozen primary, not a safety replacement."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from training_public.support_v03 import GATES,load_group,load_weights,predict,gated_probs,metrics,with_ci

def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["select","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);model,mean,std=load_weights(a.output/"support_v03_weights.npz")
    if a.mode=="select":
        cal=[load_group(a.data,n) for n in ("cal_nominal","cal_stress")];pp=[predict(model,c[0],mean,std) for c in cal]
        grid=np.r_[np.arange(.5,1.,.005),.999,.9999,1.01];best=None
        for g in GATES:
            for t in grid:
                rr=[metrics(c[1],gated_probs(p,c[3],g),float(t)) for c,p in zip(cal,pp)]
                if max(max(q["unsafe_false_supported_rate"],q["unknown_false_supported_rate"]) for q in rr)>.025:continue
                score=(min(q["supported_recall"] for q in rr),np.mean([q["supported_recall"] for q in rr]),-t)
                if best is None or score>best[0]:best=(score,g,float(t),rr)
        r={"scope":"secondary diagnostic, fixed v03 checkpoint; select gate and threshold ONLY on original nominal and stress calibration; empirical pooled constraint <=2.5% per class/regime (no Wilson or per-scene constraints)","gate":best[1],"threshold":best[2],"calibration":best[3]}
        (a.output/"secondary_calibration_only.json").write_text(json.dumps(r,indent=2)+"\n")
    else:
        r=json.loads((a.output/"secondary_calibration_only.json").read_text());r["tests"]={}
        for name in ("test_nominal","test_stress"):
            c=load_group(a.data,name);p=predict(model,c[0],mean,std)
            r["tests"][name]=with_ci(c[1],gated_probs(p,c[3],r["gate"]),r["threshold"],c[2])
            print(name,r["tests"][name]["supported_recall"],r["tests"][name]["unsafe_false_supported_rate"],r["tests"][name]["unknown_false_supported_rate"],flush=True)
        (a.output/"support_v03_secondary_results.json").write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":main()
