# SPDX-License-Identifier: Apache-2.0
"""Rebuild publication evidence curves from numeric receipts."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,required=True);p.add_argument("--stress",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=json.loads(a.results.read_text());s=json.loads(a.stress.read_text())
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for name,m in r["models"].items():
        axs[0].semilogy(range(1,len(m["curve"])+1),m["curve"],label=name)
        # Calibration data only; the frozen test and stress are not used to choose threshold.
        g=m["calibration_grid"];axs[1].plot([100*v["unsafe_false_supported_rate"] for v in g],[100*v["supported_recall"] for v in g],label=name)
        b=m["calibration"];axs[1].scatter(100*b["unsafe_false_supported_rate"],100*b["supported_recall"])
    axs[0].set(xlabel="Epoch",ylabel="Weighted train CE",title="Training loss");axs[0].legend()
    axs[1].axvline(2.5,color="gray",ls="--");axs[1].set(xlabel="Unsafe falsely supported (%)",ylabel="Supported recall (%)",title="Calibration tradeoff only");axs[1].legend()
    names=["LiDAR only","Depth + LiDAR","Depth stress"]
    tests=[r["models"]["lidar"]["test"],r["models"]["depth"]["test"],s["models"]["depth"]["test"]]
    import numpy as np
    x=np.arange(len(names));w=.24
    for j,(k,l) in enumerate([("supported_recall","Supported recall"),("unsafe_false_supported_rate","Unsafe false-support"),("unknown_false_supported_rate","Unknown false-support")]):
        axs[2].bar(x+(j-1)*w,[100*t[k] for t in tests],w,label=l)
    axs[2].axhline(2.5,color="gray",ls="--");axs[2].set_xticks(x,names,rotation=15,ha="right");axs[2].set(ylabel="Rate (%)",title="Independent test / stress");axs[2].legend(fontsize=7)
    fig.tight_layout();fig.savefig(a.output,dpi=165)
if __name__=="__main__":main()
